"""Summarize hand ratings of 'part' judgements (from make_rating_sheet.py) and project them onto coverage.

    .venv/bin/python pipeline/summarize_rating.py work/runs/claude_sonnet_low_life \
        work/rating/partial_check_ratings.csv work/rating/partial_check_ratings_life.csv
"""
import json
import sys
from math import sqrt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import read_jsonl  # noqa: E402

run = ROOT / sys.argv[1]
d = pd.concat([pd.read_csv(ROOT / f).assign(file=Path(f).name) for f in sys.argv[2:]], ignore_index=True)
names = {1: "basically full", 2: "one piece only", 3: "loose", 4: "no match"}


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


for label, x in [*d.groupby("file"), ("ALL", d)]:
    print(f"\n{label}: n={len(x)}")
    for k, name in names.items():
        c = int((x.rating == k).sum())
        lo, hi = wilson(c, len(x))
        print(f"  {name:15s} {c:2d} = {c/len(x):4.0%}  (95% CI {lo:.0%}-{hi:.0%})")
    print("  by questionnaire, basically full:", x[x.rating == 1].questionnaire.value_counts().to_dict(),
          "of", x.questionnaire.value_counts().to_dict())

# projection onto the run's symptom rows
meta = json.load(open(run / "run_meta.json"))
dep = pd.read_csv(ROOT / "work/depression_experiences.csv")
cand = dep[dep.cause_symptom_like | dep.cause.isin(meta.get("keep_causes", []))]
sym = pd.DataFrame(read_jsonl(run / "is_symptom.jsonl")).drop_duplicates("n").set_index("n").is_symptom
cand = cand[cand.n.map(sym) == True]  # noqa: E712
k = int(d.rating.isin([1, 2]).sum())
rate, (lo, hi) = k / len(d), wilson(k, len(d))
print(f"\nPooled near-full rate {rate:.0%} ({lo:.0%}-{hi:.0%}), n={len(d)}; symptom rows {len(cand)}")
for q, f in (("PHQ-9", "cov_phq9.jsonl"), ("HiTOP-SR", "cov_hitop.jsonl")):
    lv = cand.n.map(pd.DataFrame(read_jsonl(run / f)).drop_duplicates("n").set_index("n").level)
    full, part = (lv == "full").mean(), (lv == "part").mean()
    print(f"{q}: covered ~ {full + part*rate:.0%} (range {full + part*lo:.0%}-{full + part*hi:.0%}); "
          f"not covered ~ {1 - full - part*rate:.0%}")
