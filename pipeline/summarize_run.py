"""Summarise one run folder: symptom count, PHQ-9 / HiTOP-SR coverage, and the 'neither' themes.

Usage:
    .venv/bin/python pipeline/summarize_run.py work/runs/claude_sonnet_low
    .venv/bin/python pipeline/summarize_run.py work/runs/claude_sonnet_low --smoke
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import read_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="?", default="work/runs/claude_sonnet_low")
ap.add_argument("--smoke", action="store_true", help="Read the _smoke files")
a = ap.parse_args()
run = Path(a.run) if Path(a.run).is_absolute() else ROOT / a.run
sfx = "_smoke" if a.smoke else ""


def load(name, col):
    rows = read_jsonl(run / f"{name}{sfx}.jsonl")
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("n").set_index("n")[col]


def pct(k, total):
    return f"{100 * k / total:.0f}%" if total else "-"


dep = pd.read_csv(ROOT / "work/depression_experiences.csv")
meta = run / "run_meta.json"
extra = json.load(open(meta)).get("keep_causes", []) if meta.exists() else []
cand = dep[dep["cause_symptom_like"] | dep["cause"].isin(extra)]
sym_map = load("is_symptom", "is_symptom")
if sym_map is None:
    sys.exit(f"No is_symptom{sfx}.jsonl in {run}")
sym = cand[cand["n"].map(sym_map) == True].copy()  # noqa: E712
print(f"Symptom rows kept: {len(sym)} of {sym_map.size} judged")
if sym.empty:
    sys.exit()

for col, fname, name in [("phq", "cov_phq9", "PHQ-9"), ("hit", "cov_hitop", "HiTOP-SR")]:
    lv = load(fname, "level")
    sym[col] = sym["n"].map(lv) if lv is not None else None
    vc = sym[col].value_counts()
    miss = sym[col].isna().sum()
    print(f"{name}: " + ", ".join(f"{k} {vc.get(k, 0)} ({pct(vc.get(k, 0), len(sym))})" for k in ["full", "part", "none"])
          + (f", not judged yet {miss}" if miss else ""))

neither = sym[(sym.phq == "none") & (sym.hit == "none")]
print(f"Covered by neither: {len(neither)} ({pct(len(neither), len(sym))})")
print(f"PHQ-9 none but HiTOP-SR covers: {((sym.phq == 'none') & sym.hit.isin(['full', 'part'])).sum()}")

f_thm, f_asg = run / f"neither_themes{sfx}.json", run / f"neither_assign{sfx}.jsonl"
if not (f_thm.exists() and f_asg.exists()):
    print("\n(No themes yet: step 4 has not run for this folder.)")
    sys.exit()
themes = {t["id"]: t["name"] for t in json.load(open(f_thm))}
asg = pd.DataFrame(read_jsonl(f_asg)).drop_duplicates("n").merge(dep[["n", "quote"]], on="n", how="left")
print("\nThemes among 'neither':")
for tid, grp in sorted(asg.groupby("theme"), key=lambda x: -len(x[1])):
    print(f"\n{len(grp):3d}  {themes.get(tid, tid)}")
    for q in grp["quote"].head(3):
        print(f"       - {str(q)[:110]}")
