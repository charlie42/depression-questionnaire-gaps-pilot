"""Agreement between two runs on the same experiences: symptom filter, then PHQ-9 and HiTOP-SR coverage.

    python pipeline/compare_runs.py work/runs/sonnet_low work/runs/sonnet_low_run2
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import load, symptoms  # noqa: E402

a, b = [ROOT / p for p in sys.argv[1:3]]
dep = pd.read_csv(ROOT / "work/depression_experiences.csv")
for run in (a, b):
    print(f"{run.name}: {len(symptoms(run, dep))} symptoms, {(load(run / 'neither_assign.jsonl', 'theme')).size} covered by neither")


def agree(x, y, what):
    both = x.index.intersection(y.index)
    x, y = x[both], y[both]
    print(f"\n{what} ({len(both)} shared): agreement {(x == y).mean():.0%}, Cohen's kappa {cohen_kappa_score(x, y):.2f}")


agree(load(a / "is_symptom.jsonl", "is_symptom"), load(b / "is_symptom.jsonl", "is_symptom"), "Symptom filter")
order = {"none": 0, "part": 1, "full": 2}
for f in ("cov_phq9.jsonl", "cov_hitop.jsonl"):
    x, y = load(a / f, "level"), load(b / f, "level")
    agree(x != "none", y != "none", f"{f}, covered or not")
    both = x.index.intersection(y.index)
    xs, ys = x[both], y[both]
    print(f"  only {a.name} covers: {((xs != 'none') & (ys == 'none')).sum()}, only {b.name} covers: {((ys != 'none') & (xs == 'none')).sum()}")
    print(f"  full/part/none, quadratic-weighted kappa: {cohen_kappa_score(xs.map(order), ys.map(order), weights='quadratic'):.2f}")
