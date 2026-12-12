"""Run the pilot: judge each forum experience against the PHQ-9 and the HiTOP-SR with `claude -p`.

Steps:
  1. Symptom filter (symptoms vs identity / diagnosis / life context)
  2. PHQ-9 coverage
  3. HiTOP-SR coverage (each batch sees the 30 nearest items of every experience in it; see make_top30.py)
  4. Themes of the experiences neither questionnaire covers

Results go to work/runs/<run-name>/ as one JSON line per experience. Safe to stop and re-run: finished rows
are skipped. The run stops at the first batch that keeps failing (e.g. a usage limit). API keys are removed
from the environment so the calls use the Claude subscription.

    python pipeline/run_pipeline.py                          # sonnet, low effort -> work/runs/sonnet_low
    python pipeline/run_pipeline.py --run-name sonnet_low_run2
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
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

# Stated causes kept. Excluded: medication, wear_off (medication wearing off), physical (physical illness), coping.
KEPT_CAUSES = ["unclear", "life", "trait", "condition"]


def candidates(dep: pd.DataFrame) -> pd.DataFrame:
    """Experiences that go into step 1."""
    return dep[dep["cause"].isin(KEPT_CAUSES)].copy()


def symptoms(run: Path, dep: pd.DataFrame) -> pd.DataFrame:
    """Experiences kept by step 1 in a run folder."""
    sym = load(run / "is_symptom.jsonl", "is_symptom")
    cand = candidates(dep)
    return cand[cand["n"].map(sym) == True].copy()  # noqa: E712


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

THEMES_PROMPT = """Below are {k} self-described experiences from an online mental-health forum (a short label and a masked quote) that were NOT covered by either of two existing questionnaires.
Group them into 12 to 18 clear, non-overlapping themes so a researcher can see what experiences both questionnaires miss.
- Each theme must represent ONE concrete type of experience.
- Keep any residual non-symptom themes (identity, care-seeking, life context) separate from symptom themes.
- Do not force rare outliers into a theme; they will go to 'other' during assignment.
Return ONLY a JSON array: [{{"id": "<snake_case_id>", "name": "<short plain name>", "definition": "<one sentence: what belongs and what does not>"}}]

EXPERIENCES
"""

ASSIGN_PROMPT = """Assign each self-described experience below to exactly ONE theme id from the list (or 'other' if none clearly fits).
THEMES
{themes}
- other: none of the above clearly fits.

Return ONLY a JSON array: [{{"n": <number>, "theme": "<theme_id>"}}]

EXPERIENCES
"""

SYSTEM = "You are a careful research assistant. Answer with ONLY the JSON requested. Do not use tools."
CLEAN_DIR = tempfile.mkdtemp(prefix="claude-clean-")  # empty folder: no project files or notes get loaded
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "hit your limit", "limit will reset", "resets at", "429")
MODEL, EFFORT = "sonnet", "low"
STOP = threading.Event()  # set when a batch keeps failing; every step then stops
USAGE = {"calls": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
LOCK = threading.Lock()


# ---------- model calls ----------

def call_claude(prompt: str) -> str:
    if STOP.is_set():
        raise RuntimeError("stopped")
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    cmd = ["claude", "-p", "--model", MODEL, "--effort", EFFORT,
           "--tools", "", "--strict-mcp-config", "--setting-sources", "",
           "--system-prompt", SYSTEM, "--no-session-persistence", "--output-format", "json"]
    proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True, env=env, cwd=CLEAN_DIR, timeout=600)
    out = proc.stdout if proc.returncode == 0 else (proc.stderr or proc.stdout)
    if proc.returncode == 0:
        j = json.loads(out)
        if isinstance(j, list):  # some CLI versions return the whole event list
            j = next(e for e in reversed(j) if e.get("type") == "result")
        if not j.get("is_error"):
            u = j.get("usage") or {}
            with LOCK:
                USAGE["calls"] += 1
                USAGE["input"] += u.get("input_tokens") or 0
                USAGE["cache_write"] += u.get("cache_creation_input_tokens") or 0
                USAGE["cache_read"] += u.get("cache_read_input_tokens") or 0
                USAGE["output"] += u.get("output_tokens") or 0
            return j["result"]
        out = str(j.get("result"))
    if any(w in out.lower() for w in LIMIT_WORDS):
        STOP.set()
        print(f"  USAGE LIMIT, stopping: {out.strip()[:200]}", flush=True)
    raise RuntimeError(f"claude failed: {out.strip()[:300]}")


def extract_json_array(text: str) -> list:
    j0, j1 = text.find("["), text.rfind("]") + 1
    if j0 < 0 or j1 <= j0:
        raise ValueError(f"No JSON array found in output: {text[:200]!r}")
    return json.loads(text[j0:j1])


def ask(prompt: str, parse, what: str):
    """Call the model and parse its answer, trying up to 3 times. Returns None (and stops the run) if all fail."""
    for attempt in (1, 2, 3):
        try:
            return parse(extract_json_array(call_claude(prompt)))
        except Exception as e:
            if STOP.is_set():
                return None
            print(f"  {what} retry {attempt}: {str(e)[:160]}", flush=True)
            time.sleep(2 * attempt)
    STOP.set()
    print(f"  GAVE UP on {what}; stopping the run", flush=True)
    return None


# ---------- reading and saving results ----------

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


def load(path: Path, col: str) -> pd.Series:
    """One column of a results file, indexed by experience number."""
    rows = read_jsonl(path)
    if not rows:
        return pd.Series(dtype=object)
    return pd.DataFrame(rows).drop_duplicates("n").set_index("n")[col]


def append_lines(path: Path, rows: list[dict]):
    """Write a whole batch in one call, starting on a fresh line, so a crash can't split rows."""
    data = "".join(json.dumps(r) + "\n" for r in rows)
    with open(path, "a+") as f:
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) != "\n":
                data = "\n" + data
        f.write(data)


def to_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    raise ValueError(f"not a true/false value: {v!r}")


def coverage_row(n: int, o: dict, valid: set) -> dict:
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
    row = {"n": int(n), "level": lvl, "items": its}
    if dropped:
        row["_dropped_ids"] = dropped
    return row


def experiences_text(b: pd.DataFrame) -> str:
    return "\n".join(f'{r.n}. {mask(r.label)} | "{mask(r.quote)}"' for r in b.itertuples())


def by_n(answers: list, b: pd.DataFrame) -> dict:
    """Model answers keyed by experience number; every experience in the batch must be answered."""
    got = {int(o["n"]): o for o in answers}
    if set(got) != set(b["n"]):
        raise ValueError(f"n mismatch {len(got)}/{len(b)}")
    return got


# ---------- batch runner ----------

def run_batches(name: str, todo: pd.DataFrame, size: int, out: Path, make_prompt, make_rows, workers: int):
    """Judge `todo` in batches, skipping rows already in `out`. make_rows(answers_by_n, batch) -> rows to save."""
    done = {r["n"] for r in read_jsonl(out)}
    todo = todo[~todo["n"].isin(done)]
    print(f"\n[{name}] pending={len(todo)} (done={len(done)})", flush=True)
    batches = [todo.iloc[i: i + size] for i in range(0, len(todo), size)]
    count, t0 = [0], time.time()

    def worker(b):
        rows = ask(make_prompt(b), lambda a: make_rows(by_n(a, b), b), f"{name} batch from n={b['n'].iloc[0]}")
        if rows is None:
            return
        with LOCK:
            append_lines(out, rows)
            count[0] += 1
            print(f"  [{name} {count[0]}/{len(batches)}] {time.time() - t0:.0f}s", flush=True)

    ex = ThreadPoolExecutor(workers)
    try:
        list(ex.map(worker, batches))
    except KeyboardInterrupt:
        STOP.set()
        print("\n  Ctrl-C: cancelling queued calls, waiting for running ones...", flush=True)
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)


# ---------- steps ----------

def step1_symptom_filter(cand, out, workers):
    run_batches("symptom filter", cand.sort_values("n"), 40, out,
                lambda b: SYMPTOM_FILTER_PROMPT + experiences_text(b),
                lambda got, b: [{"n": int(n), "is_symptom": to_bool(got[int(n)]["is_symptom"])} for n in b["n"]],
                workers)


def step2_phq9(sym, out, workers, size):
    phq = pd.read_csv(ITEMS / "phq9.csv")
    valid = set(phq["item"])
    prefix = COVERAGE_PROMPT.format(items="\n".join(f"{r.item}: {r.question}" for r in phq.itertuples()))
    run_batches("PHQ-9", sym.sort_values("n"), size, out,
                lambda b: prefix + experiences_text(b),
                lambda got, b: [coverage_row(n, got[int(n)], valid) for n in b["n"]],
                workers)


def step3_hitop(sym, out, workers, size):
    hitop = pd.read_csv(ITEMS / "hitop_sr.csv")
    ids = [f"HSR_{int(x):03d}" for x in hitop["HSR"]]
    texts = hitop["Text"].tolist()
    z = np.load(WORK / "depression_hitop_top30.npz")
    top30 = {int(n): z["top30"][i] for i, n in enumerate(z["n"])}

    def pool(b):  # all items in the top 30 of any experience in the batch
        return np.unique(np.concatenate([top30[int(n)] for n in b["n"]]))

    # Sort by nearest item so similar experiences share a batch and a smaller item list
    todo = sym.assign(_top1=[int(top30[int(n)][0]) for n in sym["n"]]).sort_values(["_top1", "n"])
    run_batches("HiTOP-SR", todo, size, out,
                lambda b: COVERAGE_PROMPT.format(items="\n".join(f"{ids[j]}: {texts[j]}" for j in pool(b))) + experiences_text(b),
                lambda got, b: [coverage_row(n, got[int(n)], {ids[j] for j in pool(b)}) for n in b["n"]],
                workers)


def step4_themes(sym, run_dir, workers):
    phq = load(run_dir / "cov_phq9.jsonl", "level")
    hit = load(run_dir / "cov_hitop.jsonl", "level")
    neither = sym[(sym["n"].map(phq) == "none") & (sym["n"].map(hit) == "none")]
    print(f"\n[themes] {len(neither)} experiences covered by neither", flush=True)
    if neither.empty:
        return
    f_themes = run_dir / "neither_themes.json"
    if f_themes.exists():
        themes = json.load(open(f_themes))
    else:
        samp = neither.sample(min(300, len(neither)), random_state=42)
        body = "\n".join(f'- {mask(r.label)} | "{mask(r.quote)}"' for r in samp.itertuples())

        def check(t):
            if not t or not all(isinstance(x, dict) and {"id", "name", "definition"} <= set(x) for x in t):
                raise ValueError("themes missing id/name/definition")
            return t

        themes = ask(THEMES_PROMPT.format(k=len(samp)) + body, check, "proposing themes")
        if themes is None:
            return
        json.dump(themes, open(f_themes, "w"), indent=2)
        print(f"  Proposed {len(themes)} themes", flush=True)

    ok = {t["id"] for t in themes} | {"other"}
    prefix = ASSIGN_PROMPT.format(themes="\n".join(f"- {t['id']} ({t['name']}): {t['definition']}" for t in themes))
    run_batches("theme assignment", neither, 40, run_dir / "neither_assign.jsonl",
                lambda b: prefix + experiences_text(b),
                lambda got, b: [{"n": int(n), "theme": got[int(n)]["theme"] if got[int(n)]["theme"] in ok else "other"}
                                for n in b["n"]],
                workers)


# ---------- main ----------

def finish(run_dir: Path, status: str, code: int):
    if USAGE["calls"]:
        append_lines(run_dir / "usage.jsonl", [{"time": time.strftime("%Y-%m-%d %H:%M:%S"), "status": status, **USAGE}])
    if code:
        print(f"\nSTOPPED ({status}). Re-run the same command to continue; finished rows are kept.", flush=True)
    else:
        print(f"\nALL DONE -> {run_dir}", flush=True)
    sys.exit(code)


def main():
    global MODEL, EFFORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--workers", type=int, default=4, help="Parallel calls")
    ap.add_argument("--batch-size", type=int, default=20, help="Experiences per PHQ-9 / HiTOP-SR call")
    ap.add_argument("--run-name", default=None, help="Folder under work/runs/ (default: <model>_<effort>)")
    args = ap.parse_args()
    MODEL, EFFORT = args.model, args.effort
    run_dir = WORK / "runs" / (args.run_name or f"{MODEL}_{EFFORT}")
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"model": MODEL, "effort": EFFORT, "batch_size": args.batch_size}, open(run_dir / "run_meta.json", "w"), indent=2)
    print(f"Writing to {run_dir}", flush=True)

    dep = pd.read_csv(WORK / "depression_experiences.csv")
    cand = candidates(dep)
    print(f"Experiences after stated-cause filter: {len(cand)}", flush=True)
    try:
        step1_symptom_filter(cand, run_dir / "is_symptom.jsonl", args.workers)
        if STOP.is_set():
            finish(run_dir, "stopped in step 1", 1)
        sym = symptoms(run_dir, dep)
        print(f"\nKept {len(sym)} of {len(cand)} as symptoms", flush=True)
        for step in (lambda: step2_phq9(sym, run_dir / "cov_phq9.jsonl", args.workers, args.batch_size),
                     lambda: step3_hitop(sym, run_dir / "cov_hitop.jsonl", args.workers, args.batch_size),
                     lambda: step4_themes(sym, run_dir, args.workers)):
            step()
            if STOP.is_set():
                finish(run_dir, "stopped", 1)
    except KeyboardInterrupt:
        finish(run_dir, "ctrl-c", 130)
    finish(run_dir, "done", 0)


if __name__ == "__main__":
    main()
