"""Resumable depression pilot runner. Default: `claude -p` Sonnet, low effort, no tools (subscription).

Steps:
  1. `is_symptom` filter (actual symptoms vs identity / diagnosis / life context)
  2. PHQ-9 coverage judging
  3. HiTOP-SR coverage judging (405 items, top-30 retrieve-then-judge)
  4. Theme clustering of experiences missed by BOTH questionnaires

Each model/effort writes to its own folder, work/runs/<backend>_<model>_<effort>/, so runs never mix.
Safe to Ctrl-C (once) and re-run: finished rows are skipped, queued calls are cancelled. Stops at the first batch that keeps failing
(e.g. usage limit) instead of skipping ahead. API keys are stripped so calls use the subscription.

    cd /home/charlie/repos/depression-questionnaire-gaps-pilot
    .venv/bin/python pipeline/run_pipeline.py                      # sonnet, low
    .venv/bin/python pipeline/run_pipeline.py --model opus --effort low
    .venv/bin/python pipeline/run_pipeline.py --backend agy --model gemini-4-carbon-medium
"""
import argparse
import json
import os
import subprocess
import tempfile
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
ITEMS = ROOT / "data/items"

sys.path.insert(0, str(ROOT / "pipeline"))
from mask import mask  # noqa: E402


SYMPTOM_FILTER_PROMPT = """Below are self-described experiences extracted from an online mental-health forum (a short label and a masked verbatim quote).
Decide for each item whether it describes an ACTUAL psychological, emotional, cognitive, behavioral, or somatic SYMPTOM / DIFFICULTY,
versus non-symptom lived-experience context.

- true (symptom): depressed mood, sadness, emptiness, anhedonia, hopelessness, guilt, worthlessness, crying, anger/irritability,
  anxiety/worry/panic, fatigue/low energy, sleep/appetite problems, concentration/memory/cognitive fog, restlessness/slowing,
  suicidal or self-harm thoughts, loneliness/social withdrawal, numbness/dissociation, somatic pain/distress, compulsive habits,
  or functional impairment in daily tasks.
- false (non_symptom): identity or self-labeling ("feeling defined by my condition"), diagnostic ambiguity/wondering if one has a disorder,
  retrospective life realization, attitudes or ambivalence about therapy/medication/doctors, personal strengths/hobbies/interests,
  interpersonal disclosure dilemmas or others' reactions, or general life events/circumstances.

Return ONLY a JSON array, same order: [{"n": <number>, "is_symptom": true|false}]

EXPERIENCES
"""

COVERAGE_PROMPT = """Below is a questionnaire, then a list of experiences people described in their own words (a short label and their words).
For each experience, decide which items would capture it: a person who has this experience would score HIGHER on that item because of it.
- An item captures an experience when it asks about the same kind of difficulty, even if the person describes a specific situation
  the item does not name. Example: "can't bring myself to eat lunch" -> poor appetite item.
- Do not stretch: an item that is only on the same broad theme (e.g. "feeling bad" or "social") but asks about a different difficulty does not capture it.
- Give "level": "full" if an item clearly captures the core of the experience, "part" if an item captures only part of it, "none" if no item does.
- "items": the item ids for "full" or "part"; [] for "none".

QUESTIONNAIRE:
{items}

Return ONLY a JSON array, same order: [{{"n": <number>, "level": "full|part|none", "items": [...]}}]

EXPERIENCES
"""


def make_clean_env() -> dict[str, str]:
    """Strip API keys and T3-specific harness overrides so `agy` uses subscription auth cleanly."""
    env = dict(os.environ)
    for k in (
        "GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_HOME",
        "ANTIGRAVITY_APP_DATA_DIR",
        "ANTIGRAVITY_LS_ADDRESS",
        "ANTIGRAVITY_AGENT",
        "AGY_ACP_FORCE_FILE_STORAGE",
    ):
        env.pop(k, None)
    return env


def call_agy(prompt: str, model: str | None, effort: str | None, timeout: int = 360) -> str:
    full_prompt = (
        "Do not use any tools. Return ONLY the exact JSON requested below.\n\n"
        + prompt
    )
    cmd = [
        "agy",
        "--disable-slash-commands",
        "--output-format",
        "text",
        "--print-timeout",
        f"{timeout}s",
        f"-p={full_prompt}",
    ]
    if model:
        cmd.extend(["--model", model])
        has_effort_suffix = any(model.endswith(s) for s in ("-low", "-medium", "-high", "-xhigh"))
        if effort and not has_effort_suffix:
            cmd.extend(["--effort", effort])
    elif effort:
        cmd.extend(["--effort", effort])

    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        env=make_clean_env(),
        timeout=timeout + 30,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"agy exit {proc.returncode}: {err[:240]}")
    return proc.stdout


CLAUDE_SYSTEM = "You are a careful research assistant. Answer with ONLY the JSON requested. Do not use tools."
CLEAN_DIR = tempfile.mkdtemp(prefix="claude-clean-")  # empty folder: no project files or notes get loaded
BACKEND = "claude"
STOP = threading.Event()  # set when a batch keeps failing; every step then stops
COST = [0.0]
TOKENS = {"calls": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
_cost_lock = threading.Lock()


def call_claude(prompt: str, model: str, effort: str, timeout: int = 600) -> tuple[str, dict]:
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    cmd = [
        "claude", "-p", "--model", model, "--effort", effort,
        "--tools", "", "--strict-mcp-config", "--setting-sources", "",
        "--system-prompt", CLAUDE_SYSTEM, "--no-session-persistence",
        "--output-format", "json",
    ]
    proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True, env=env, cwd=CLEAN_DIR, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"claude exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}")
    j = json.loads(proc.stdout)
    if isinstance(j, list):  # some CLI versions return the whole event list
        j = next(e for e in reversed(j) if e.get("type") == "result")
    if j.get("is_error"):
        raise RuntimeError(f"claude error: {str(j.get('result'))[:300]}")
    return j["result"], j


def call_llm(prompt: str, model: str | None, effort: str | None) -> str:
    if STOP.is_set():
        raise RuntimeError("stopped")
    try:
        if BACKEND == "claude":
            txt, meta = call_claude(prompt, model, effort)
            u = meta.get("usage") or {}
            with _cost_lock:
                COST[0] += meta.get("total_cost_usd") or 0
                TOKENS["calls"] += 1
                TOKENS["input"] += u.get("input_tokens") or 0
                TOKENS["cache_write"] += u.get("cache_creation_input_tokens") or 0
                TOKENS["cache_read"] += u.get("cache_read_input_tokens") or 0
                TOKENS["output"] += u.get("output_tokens") or 0
            return txt
        return call_agy(prompt, model=model, effort=effort)
    except Exception as e:
        msg = str(e).lower()
        if any(k in msg for k in ("quota", "usage limit", "usage_limit", "rate limit", "rate_limit", "limit reached", "hit your limit",
                                    "limit will reset", "resets at", "resource_exhausted", "429")):
            STOP.set()
            print(f"  USAGE LIMIT, stopping: {str(e)[:200]}", flush=True)
        raise


def extract_json_array(text: str) -> list:
    j0, j1 = text.find("["), text.rfind("]") + 1
    if j0 < 0 or j1 <= j0:
        raise ValueError(f"No JSON array found in output: {text[:200]!r}")
    return json.loads(text[j0:j1])


def read_jsonl(path: Path) -> list[dict]:
    """Read a results file, skipping blank or cut-off lines (e.g. from a killed run)."""
    rows = []
    if not path.exists():
        return rows
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"  skipping a broken line in {path.name}", flush=True)
    return rows


def append_lines(path: Path, rows: list[dict]):
    """Write a whole batch in one call, starting on a fresh line, so a crash can't split rows."""
    data = "".join(json.dumps(r) + "\n" for r in rows)
    with open(path, "a+") as f:
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) != "\n":
                data = "\n" + data
        f.write(data)


def run_pool(worker, batches, workers: int):
    """Run batches in parallel. On Ctrl-C: cancel everything queued and stop."""
    ex = ThreadPoolExecutor(workers)
    try:
        list(ex.map(worker, batches))
    except KeyboardInterrupt:
        STOP.set()
        print("\n  Ctrl-C: cancelling queued calls, waiting for running ones...", flush=True)
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)


def to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    raise ValueError(f"not a true/false value: {v!r}")


def coverage_row(n: int, o: dict, valid: set, tag: str, bad: list) -> dict:
    """Keep level and items consistent. Invalid item ids are dropped and recorded."""
    raw = o.get("items") or []
    its = [x for x in raw if x in valid]
    dropped = [x for x in raw if x not in valid]
    lvl = o.get("level", "none")
    if lvl not in ("full", "part", "none"):
        raise ValueError(f"bad level {lvl!r}")
    if lvl == "none":
        its, dropped = [], []
    elif not its:
        lvl = "none"
    row = {"n": int(n), "level": lvl, "items": its, "_set": tag}
    if dropped:
        row["_dropped_ids"] = dropped
        bad.append(int(n))
    return row


def preflight(model: str | None, effort: str):
    print(f"Preflight: one tiny call to {BACKEND} ({model}, {effort})...", flush=True)
    out = call_llm('Return ONLY the JSON array [{"ok": true}].', model=model, effort=effort)
    arr = extract_json_array(out)
    assert isinstance(arr, list) and arr and arr[0].get("ok") is True, f"Unexpected preflight: {arr}"
    print("Preflight OK!", flush=True)


def run_step1_symptom_filter(df: pd.DataFrame, out: Path, model: str | None, effort: str, workers: int, batch_size: int):
    done = {r["n"] for r in read_jsonl(out)}
    todo = df[~df["n"].isin(done)].sort_values("n")
    print(f"\n[Step 1/4: is_symptom filter] pending={len(todo)} (done={len(done)})", flush=True)
    if todo.empty:
        return

    batches = [todo.iloc[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    lock = threading.Lock()
    cnt = [0]
    t0 = time.time()

    def worker(b: pd.DataFrame):
        body = "\n".join(f'{r.n}. {mask(r.label)} | "{mask(r.quote)}"' for r in b.itertuples())
        for attempt in (1, 2, 3):
            try:
                txt = call_llm(SYMPTOM_FILTER_PROMPT + body, model=model, effort=effort)
                got = {int(o["n"]): to_bool(o["is_symptom"]) for o in extract_json_array(txt)}
                if set(got) != set(b["n"]):
                    raise ValueError(f"n mismatch {len(got)}/{len(b)}")
                with lock:
                    append_lines(out, [{"n": int(n), "is_symptom": got[int(n)]} for n in b["n"]])
                    cnt[0] += 1
                    print(f"  [symptom {cnt[0]}/{len(batches)}] {time.time()-t0:.0f}s", flush=True)
                return
            except Exception as e:
                if STOP.is_set():
                    return
                print(f"  symptom retry {attempt}: {str(e)[:160]}", flush=True)
                time.sleep(2 * attempt)
        STOP.set()
        print(f"  GAVE UP on batch starting n={b['n'].iloc[0]}; stopping the run", flush=True)

    run_pool(worker, batches, workers)


def run_step2_phq9(sym: pd.DataFrame, out: Path, model: str | None, effort: str, workers: int, batch_size: int):
    phq = pd.read_csv(ITEMS / "phq9.csv")
    valid = set(phq["item"])
    items_str = "\n".join(f"{r.item}: {r.question}" for r in phq.itertuples())
    prefix = COVERAGE_PROMPT.format(items=items_str)

    done = {r["n"] for r in read_jsonl(out)}
    todo = sym[~sym["n"].isin(done)].sort_values("n")
    print(f"\n[Step 2/4: PHQ-9 coverage] pending={len(todo)} (done={len(done)})", flush=True)
    if todo.empty:
        return

    batches = [todo.iloc[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    lock = threading.Lock()
    cnt = [0]
    bad: list[int] = []
    t0 = time.time()

    def worker(b: pd.DataFrame):
        body = "\n".join(f'{r.n}. {mask(r.label)} | "{mask(r.quote)}"' for r in b.itertuples())
        for attempt in (1, 2, 3):
            try:
                txt = call_llm(prefix + body, model=model, effort=effort)
                got = {int(o["n"]): o for o in extract_json_array(txt)}
                if set(got) != set(b["n"]):
                    raise ValueError(f"n mismatch {len(got)}/{len(b)}")
                rows = [coverage_row(n, got[int(n)], valid, "phq9", bad) for n in b["n"]]
                with lock:
                    append_lines(out, rows)
                    cnt[0] += 1
                    print(f"  [phq9 {cnt[0]}/{len(batches)}] {time.time()-t0:.0f}s", flush=True)
                return
            except Exception as e:
                if STOP.is_set():
                    return
                print(f"  phq9 retry {attempt}: {str(e)[:160]}", flush=True)
                time.sleep(2 * attempt)
        STOP.set()
        print(f"  GAVE UP on batch starting n={b['n'].iloc[0]}; stopping the run", flush=True)

    run_pool(worker, batches, workers)
    if bad:
        print(f"  NOTE: {len(bad)} rows had item ids not in the list (kept in _dropped_ids)", flush=True)


def run_step3_hitop(sym: pd.DataFrame, out: Path, model: str | None, effort: str, workers: int, batch_size: int):
    hitop = pd.read_csv(ITEMS / "hitop_sr.csv")
    item_ids = [f"HSR_{int(x):03d}" for x in hitop["HSR"]]
    item_texts = hitop["Text"].tolist()

    z = np.load(WORK / "depression_hitop_top30.npz")
    n_to_top30 = {int(n): z["top30"][i] for i, n in enumerate(z["n"])}

    done = {r["n"] for r in read_jsonl(out)}
    todo = sym[~sym["n"].isin(done)].copy()
    print(f"\n[Step 3/4: HiTOP-SR Top-30 coverage] pending={len(todo)} (done={len(done)})", flush=True)
    if todo.empty:
        return

    # Sort by top-1 item so similar experiences sit in the same batch and share a tight candidate pool
    todo["_top1"] = [int(n_to_top30[int(n)][0]) for n in todo["n"]]
    todo = todo.sort_values(["_top1", "n"]).drop(columns=["_top1"])

    batches = [todo.iloc[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    lock = threading.Lock()
    cnt = [0]
    bad: list[int] = []
    t0 = time.time()

    def worker(b: pd.DataFrame):
        pool_idx = np.sort(np.unique(np.concatenate([n_to_top30[int(n)] for n in b["n"]])))
        valid = {item_ids[j] for j in pool_idx}
        items_str = "\n".join(f"{item_ids[j]}: {item_texts[j]}" for j in pool_idx)
        prefix = COVERAGE_PROMPT.format(items=items_str)
        body = "\n".join(f'{r.n}. {mask(r.label)} | "{mask(r.quote)}"' for r in b.itertuples())
        for attempt in (1, 2, 3):
            try:
                txt = call_llm(prefix + body, model=model, effort=effort)
                got = {int(o["n"]): o for o in extract_json_array(txt)}
                if set(got) != set(b["n"]):
                    raise ValueError(f"n mismatch {len(got)}/{len(b)}")
                rows = [coverage_row(n, got[int(n)], valid, "hitop_sr_rtj30", bad) for n in b["n"]]
                with lock:
                    append_lines(out, rows)
                    cnt[0] += 1
                    if cnt[0] % 10 == 0 or cnt[0] == len(batches):
                        rate = cnt[0] / max(time.time() - t0, 1)
                        eta = (len(batches) - cnt[0]) / max(rate, 1e-6)
                        print(f"  [hitop {cnt[0]}/{len(batches)}] {time.time()-t0:.0f}s (ETA {eta:.0f}s, pool={len(pool_idx)})", flush=True)
                return
            except Exception as e:
                if STOP.is_set():
                    return
                print(f"  hitop retry {attempt}: {str(e)[:160]}", flush=True)
                time.sleep(2 * attempt)
        STOP.set()
        print(f"  GAVE UP on batch starting n={b['n'].iloc[0]}; stopping the run", flush=True)

    run_pool(worker, batches, workers)
    if bad:
        print(f"  NOTE: {len(bad)} rows had item ids not in the list (kept in _dropped_ids)", flush=True)


def run_step4_cluster_neither(sym: pd.DataFrame, phq_out: Path, hit_out: Path, themes_out: Path, assign_out: Path, model: str | None, effort: str, workers: int,
                              covered: str = "any"):
    """covered="any": theme experiences with no full or partial match in either questionnaire.
    covered="full": theme experiences with no FULL match in either questionnaire."""
    phq = pd.DataFrame(read_jsonl(phq_out)).drop_duplicates("n").set_index("n")["level"]
    hit = pd.DataFrame(read_jsonl(hit_out)).drop_duplicates("n").set_index("n")["level"]
    if covered == "full":
        uncov = sym[(sym["n"].map(phq) != "full") & (sym["n"].map(hit) != "full")].copy()
    else:
        uncov = sym[(sym["n"].map(phq) == "none") & (sym["n"].map(hit) == "none")].copy()
    not_cov = "NOT fully covered" if covered == "full" else "NOT covered"
    print(f"\n[Step 4/4: Cluster uncovered 'neither' bucket] n={len(uncov)}", flush=True)
    if uncov.empty:
        return

    if themes_out.exists():
        themes = json.load(open(themes_out))
    else:
        samp = uncov.sample(min(300, len(uncov)), random_state=42)
        body = "\n".join(f'- {mask(r.label)} | "{mask(r.quote)}"' for r in samp.itertuples())
        prompt = (
            f"Below are {len(samp)} self-described experiences from an online mental-health forum (a short label and a masked quote) "
            f"that were {not_cov} by either of two existing questionnaires.\n"
            "Group them into 12 to 18 clear, non-overlapping themes so a researcher can see what experiences both questionnaires miss.\n"
            "- Each theme must represent ONE concrete type of experience.\n"
            "- Keep any residual non-symptom themes (identity, care-seeking, life context) separate from symptom themes.\n"
            "- Do not force rare outliers into a theme; they will go to 'other' during assignment.\n"
            'Return ONLY a JSON array: [{"id": "<snake_case_id>", "name": "<short plain name>", "definition": "<one sentence: what belongs and what does not>"}]\n\n'
            f"EXPERIENCES\n{body}"
        )
        themes = None
        for attempt in (1, 2, 3):
            try:
                themes = extract_json_array(call_llm(prompt, model=model, effort=effort))
                if not themes or not all(isinstance(t, dict) and {"id", "name", "definition"} <= set(t) for t in themes):
                    raise ValueError("themes missing id/name/definition")
                break
            except Exception as e:
                themes = None
                if STOP.is_set():
                    return
                print(f"  themes retry {attempt}: {str(e)[:160]}", flush=True)
                time.sleep(2 * attempt)
        if themes is None:
            STOP.set()
            print("  GAVE UP proposing themes; stopping the run", flush=True)
            return
        with open(themes_out, "w") as f:
            json.dump(themes, f, indent=2)
        print(f"  Proposed {len(themes)} themes -> {themes_out}", flush=True)

    valid_ids = {t["id"] for t in themes} | {"other"}
    tlist = "\n".join(f"- {t['id']} ({t['name']}): {t['definition']}" for t in themes)
    done = {r["n"] for r in read_jsonl(assign_out)}
    todo = uncov[~uncov["n"].isin(done)]
    if todo.empty:
        return

    batches = [todo.iloc[i : i + 40] for i in range(0, len(todo), 40)]
    lock = threading.Lock()
    cnt = [0]

    def worker(b: pd.DataFrame):
        body = "\n".join(f'{r.n}. {mask(r.label)} | "{mask(r.quote)}"' for r in b.itertuples())
        prompt = (
            "Assign each self-described experience below to exactly ONE theme id from the list (or 'other' if none clearly fits).\n"
            f"THEMES\n{tlist}\n- other: none of the above clearly fits.\n\n"
            'Return ONLY a JSON array: [{"n": <number>, "theme": "<theme_id>"}]\n\n'
            f"EXPERIENCES\n{body}"
        )
        for attempt in (1, 2, 3):
            try:
                txt = call_llm(prompt, model=model, effort=effort)
                got = {int(o["n"]): o["theme"] for o in extract_json_array(txt)}
                if set(got) != set(b["n"]):
                    raise ValueError(f"n mismatch {len(got)}/{len(b)}")
                rows = [{"n": int(n), "theme": got[int(n)] if got[int(n)] in valid_ids else "other"} for n in b["n"]]
                with lock:
                    append_lines(assign_out, rows)
                    cnt[0] += 1
                    print(f"  [cluster {cnt[0]}/{len(batches)}]", flush=True)
                return
            except Exception as e:
                if STOP.is_set():
                    return
                print(f"  cluster retry {attempt}: {str(e)[:160]}", flush=True)
                time.sleep(2 * attempt)
        STOP.set()
        print(f"  GAVE UP on batch starting n={b['n'].iloc[0]}; stopping the run", flush=True)

    run_pool(worker, batches, workers)


RUN_DIR: list[Path] = []


def save_usage(status: str):
    """Append this invocation's token use to usage.jsonl (a resumed run adds a new line)."""
    if not RUN_DIR or not TOKENS["calls"]:
        return
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "status": status, **TOKENS, "cost_usd_api_prices": round(COST[0], 4)}
    append_lines(RUN_DIR[0] / "usage.jsonl", [rec])
    print(f"Tokens this invocation: {TOKENS['calls']} calls, input {TOKENS['input'] + TOKENS['cache_write'] + TOKENS['cache_read']:,} "
          f"(of which cached reads {TOKENS['cache_read']:,}), output {TOKENS['output']:,}", flush=True)


def check_stop(step: str):
    if STOP.is_set():
        save_usage(f"stopped in {step}")
        print(f"\nSTOPPED during {step}. Fix the cause (or wait for the usage limit to reset) and re-run the same command; "
              f"finished rows are kept. Spend so far (pay-per-use equivalent): ${COST[0]:.2f}", flush=True)
        sys.exit(1)


def main():
    global BACKEND
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="claude", choices=["claude", "agy"])
    ap.add_argument("--model", default=None, help="claude: sonnet|opus|haiku (default sonnet); agy: model id")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"], help="Reasoning effort (default: low)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel calls (default: 4)")
    ap.add_argument("--batch-size", type=int, default=20, help="Rows per PHQ-9 / HiTOP-SR call (default: 20)")
    ap.add_argument("--smoke", action="store_true", help="Run 10 rows through steps 1-3 first")
    ap.add_argument("--keep-causes", default="", help="Comma-separated stated causes to keep in addition to the default ones (e.g. life)")
    ap.add_argument("--covered", default="any", choices=["any", "full"],
                    help="Step 4 themes experiences with no match (any) or no full match (full) in either questionnaire")
    ap.add_argument("--run-name", default=None, help="Folder name under work/runs/ (default: <backend>_<model>_<effort>)")
    args = ap.parse_args()
    BACKEND = args.backend
    model = args.model or ("sonnet" if BACKEND == "claude" else None)

    # agy ignores --effort when the model name already ends in an effort level; label the run with the real one
    eff_label = args.effort
    if BACKEND == "agy" and model:
        for suf in ("xhigh", "high", "medium", "low"):
            if model.endswith("-" + suf):
                eff_label = suf
                break
    run_dir = WORK / "runs" / (args.run_name or f"{BACKEND}_{model or 'default'}_{eff_label}")
    RUN_DIR.append(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run_meta.json", "w") as f:
        json.dump({"backend": BACKEND, "model": model or "default", "effort": eff_label, "batch_size": args.batch_size,
                   "keep_causes": [c for c in args.keep_causes.split(",") if c]}, f, indent=2)
    print(f"Writing to {run_dir}", flush=True)
    preflight(model, args.effort)

    dep = pd.read_csv(WORK / "depression_experiences.csv")
    extra = [c for c in args.keep_causes.split(",") if c]
    cause_ok = dep[dep["cause_symptom_like"] | dep["cause"].isin(extra)].copy()
    print(f"Rows after stated-cause filter: {len(cause_ok)} (extra causes kept: {extra or 'none'})", flush=True)
    if args.smoke:
        cause_ok = cause_ok.head(10).copy()
        suffix = "_smoke"
        print("SMOKE MODE: running 10 rows only", flush=True)
    else:
        suffix = ""

    f_sym = run_dir / f"is_symptom{suffix}.jsonl"
    f_phq = run_dir / f"cov_phq9{suffix}.jsonl"
    f_hit = run_dir / f"cov_hitop{suffix}.jsonl"
    tag = "_full" if args.covered == "full" else ""
    f_thm = run_dir / f"neither_themes{tag}{suffix}.json"
    f_asg = run_dir / f"neither_assign{tag}{suffix}.jsonl"

    run_step1_symptom_filter(cause_ok, f_sym, model, args.effort, args.workers, batch_size=40)
    check_stop("step 1")

    sym_map = pd.DataFrame(read_jsonl(f_sym)).drop_duplicates("n").set_index("n")["is_symptom"]
    sym = cause_ok[cause_ok["n"].map(sym_map) == True].copy()  # noqa: E712
    print(f"\nKept {len(sym)}/{len(cause_ok)} rows as true symptoms ({100*len(sym)/max(len(cause_ok),1):.1f}%)", flush=True)

    run_step2_phq9(sym, f_phq, model, args.effort, args.workers, batch_size=args.batch_size)
    check_stop("step 2")
    run_step3_hitop(sym, f_hit, model, args.effort, args.workers, batch_size=args.batch_size)
    check_stop("step 3")
    if not args.smoke:
        run_step4_cluster_neither(sym, f_phq, f_hit, f_thm, f_asg, model, args.effort, args.workers, covered=args.covered)
        check_stop("step 4")

    print(f"\nALL DONE -> {run_dir}  (pay-per-use equivalent ${COST[0]:.2f})", flush=True)
    save_usage("done")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        save_usage("ctrl-c")
        print(f"\nSTOPPED by Ctrl-C. Re-run the same command to continue; finished rows are kept. "
              f"Spend so far (pay-per-use equivalent): ${COST[0]:.2f}", flush=True)
        sys.exit(130)
