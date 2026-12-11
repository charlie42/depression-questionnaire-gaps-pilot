"""Why does the HiTOP-SR not cover much more than the PHQ-9? Look at experiences covered by PHQ-9 but not HiTOP-SR,
and at how broad each PHQ-9 item is.

    .venv/bin/python pipeline/check_phq_only.py work/runs/claude_sonnet_low
"""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import read_jsonl  # noqa: E402

run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "work/runs/claude_sonnet_low")
dep = pd.read_csv(ROOT / "work/depression_experiences.csv").set_index("n")
S = {r["n"]: r["is_symptom"] for r in read_jsonl(run / "is_symptom.jsonl")}
P = {r["n"]: r for r in read_jsonl(run / "cov_phq9.jsonl")}
H = {r["n"]: r for r in read_jsonl(run / "cov_hitop.jsonl")}
phq = dict(pd.read_csv(ROOT / "data/items/phq9.csv").values)
hit = pd.read_csv(ROOT / "data/items/hitop_sr.csv")
scale = {f"HSR_{int(h):03d}": s for h, s in zip(hit.HSR, hit.Scale)}
sym = [n for n in P if S.get(n) and n in H and n in dep.index]

print("PHQ-9 item use across all covered experiences:")
c = Counter(i for n in sym for i in P[n]["items"])
for i, k in c.most_common():
    print(f"  {k:4d}  {i}: {phq[i]}")

print("\nHiTOP-SR scales used (experiences, top 12) and how many of 76 scales are ever used:")
hs = Counter(s for n in sym for s in {scale[i] for i in H[n]["items"]})
for s, k in hs.most_common(12):
    print(f"  {k:4d}  {s}")
print(f"  scales used at least once: {len(hs)} of {hit.Scale.nunique()}")

only = [n for n in sym if P[n]["level"] != "none" and H[n]["level"] == "none"]
print(f"\nPHQ-9 covers, HiTOP-SR does not: {len(only)}")
for i, k in Counter(i for n in only for i in P[n]["items"]).most_common():
    print(f"  {k:4d}  {i}: {phq[i]}")
print("  examples:")
for n in only[:25]:
    print(f"    {dep.label[n]}  ->  {', '.join(P[n]['items'])} ({P[n]['level']})")
