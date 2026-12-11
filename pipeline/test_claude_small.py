"""Small check: run `claude -p` (no tools, subscription) on 40 rows already judged by Gemini,
for PHQ-9 and HiTOP-SR coverage, and compare answers + usage.

    .venv/bin/python pipeline/test_claude_small.py --model sonnet --effort low
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from run_pipeline import COVERAGE_PROMPT, ITEMS, WORK, extract_json_array, mask, read_jsonl

GEMINI_RUN = WORK / "runs" / "agy_gemini-4-carbon-medium_medium"  # the Gemini answers we compare against

SYSTEM = "You are a careful research assistant. Answer with ONLY the JSON requested. No tools."
EMPTY_DIR = tempfile.mkdtemp(prefix="claude-clean-")


def call_claude(prompt: str, model: str, effort: str) -> tuple[str, dict]:
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    cmd = [
        "claude", "-p", "--model", model, "--effort", effort,
        "--tools", "", "--strict-mcp-config", "--setting-sources", "",
        "--system-prompt", SYSTEM, "--no-session-persistence",
        "--output-format", "json",
    ]
    t0 = time.time()
    p = subprocess.run(cmd, input=prompt, text=True, capture_output=True, env=env, cwd=EMPTY_DIR, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"claude exit {p.returncode}: {(p.stderr or p.stdout)[:400]}")
    j = json.loads(p.stdout)
    if isinstance(j, list):  # some CLI versions return the event list; take the final result event
        j = next(e for e in reversed(j) if e.get("type") == "result")
    j["_secs"] = time.time() - t0
    return j["result"], j


def load(path):
    return pd.DataFrame(read_jsonl(path)).drop_duplicates("n").set_index("n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--rows", type=int, default=40)
    a = ap.parse_args()

    dep = pd.read_csv(WORK / "depression_experiences.csv").set_index("n", drop=False)
    g_phq, g_hit = load(GEMINI_RUN / "cov_phq9.jsonl"), load(GEMINI_RUN / "cov_hitop.jsonl")
    both = sorted(set(g_phq.index) & set(g_hit.index))
    ns = pd.Series(both).sample(a.rows, random_state=7).sort_values().tolist()
    rows = dep.loc[ns]
    body_of = lambda b: "\n".join(f'{r.n}. {mask(r.label)} | "{mask(r.quote)}"' for r in b.itertuples())
    halves = [rows.iloc[: a.rows // 2], rows.iloc[a.rows // 2 :]]

    phq = pd.read_csv(ITEMS / "phq9.csv")
    phq_prefix = COVERAGE_PROMPT.format(items="\n".join(f"{r.item}: {r.question}" for r in phq.itertuples()))

    hitop = pd.read_csv(ITEMS / "hitop_sr.csv")
    ids = [f"HSR_{int(x):03d}" for x in hitop["HSR"]]
    texts = hitop["Text"].tolist()
    z = np.load(WORK / "depression_hitop_top30.npz")
    top30 = {int(n): z["top30"][i] for i, n in enumerate(z["n"])}

    def hit_prompt(b):
        pool = np.sort(np.unique(np.concatenate([top30[int(n)] for n in b["n"]])))
        return COVERAGE_PROMPT.format(items="\n".join(f"{ids[j]}: {texts[j]}" for j in pool)) + body_of(b)

    jobs = [("phq9", phq_prefix + body_of(b)) for b in halves] + [("hitop", hit_prompt(b)) for b in halves]
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda j: (j[0], *call_claude(j[1], a.model, a.effort)), jobs))

    out = {"phq9": {}, "hitop": {}}
    tot_cost, usage_rows = 0.0, []
    for step, txt, meta in res:
        for o in extract_json_array(txt):
            out[step][int(o["n"])] = o
        u = meta.get("usage", {})
        tot_cost += meta.get("total_cost_usd", 0) or 0
        usage_rows.append({"step": step, "secs": round(meta["_secs"]), "in": u.get("input_tokens"),
                           "cache_write": u.get("cache_creation_input_tokens"), "cache_read": u.get("cache_read_input_tokens"),
                           "out": u.get("output_tokens"), "cost_usd": meta.get("total_cost_usd")})

    print(pd.DataFrame(usage_rows).to_string(index=False))
    print(f"\nTotal pay-per-use equivalent for 4 calls ({a.rows} rows x 2 steps): ${tot_cost:.3f}")

    report = {"model": a.model, "effort": a.effort, "rows": ns, "usage": usage_rows, "cost_usd": tot_cost, "answers": out}
    for step, g in (("phq9", g_phq), ("hitop", g_hit)):
        c = pd.DataFrame(out[step]).T
        c.index = c.index.astype(int)
        m = pd.DataFrame({"gemini": g.loc[ns, "level"], "claude": c.loc[ns, "level"]})
        cov_agree = ((m.gemini != "none") == (m.claude != "none")).mean()
        lvl_agree = (m.gemini == m.claude).mean()
        item_overlap = np.mean([
            bool(set(g.loc[n, "items"]) & set(c.loc[n].get("items") or [])) for n in ns
            if g.loc[n, "level"] != "none" and c.loc[n, "level"] != "none"
        ] or [np.nan])
        print(f"\n{step}: covered yes/no agree {cov_agree:.0%} | exact level agree {lvl_agree:.0%} | "
              f"share-an-item when both covered {item_overlap:.0%}")
        print("  covered rate  gemini", f"{(m.gemini!='none').mean():.0%}", " claude", f"{(m.claude!='none').mean():.0%}")
        print(pd.crosstab(m.gemini, m.claude, rownames=["gemini"], colnames=["claude"]).to_string())
        dis = m[(m.gemini != "none") != (m.claude != "none")]
        for n in dis.index[:6]:
            print(f"  DISAGREE n={n} gemini={m.gemini[n]} claude={m.claude[n]} | {dep.loc[n,'label']} | \"{str(dep.loc[n,'quote'])[:110]}\"")

    out_dir = WORK / "runs" / f"claude_{a.model}_{a.effort}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"test_claude_{a.model}_{a.effort}.json"
    json.dump(report, open(path, "w"), indent=2, default=str)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
