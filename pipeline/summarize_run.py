"""All README numbers for one run: coverage, overlap, items and scales used, and the themes of 'neither'.

    python pipeline/summarize_run.py work/runs/sonnet_low
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import load, symptoms  # noqa: E402

run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "work/runs/sonnet_low")
dep = pd.read_csv(ROOT / "work/depression_experiences.csv")
sym = symptoms(run, dep).set_index("n")
N = len(sym)
phq_items = dict(pd.read_csv(ROOT / "data/items/phq9.csv").values)
h = pd.read_csv(ROOT / "data/items/hitop_sr.csv")
scale = {f"HSR_{x:03d}": s for x, s in zip(h.HSR, h.Scale)}
item_text = {f"HSR_{x:03d}": t for x, t in zip(h.HSR, h.Text)} | phq_items


def pct(k):
    return f"{k} ({k / N:.0%})"


print(f"Symptom experiences: {N}")
cov = {}
for q, f in (("PHQ-9", "cov_phq9.jsonl"), ("HiTOP-SR", "cov_hitop.jsonl")):
    sym[q] = load(run / f, "level")
    cov[q] = load(run / f, "items").reindex(sym.index)
    print(f"{q}: " + ", ".join(f"{lv} {pct((sym[q] == lv).sum())}" for lv in ("full", "part", "none")))

phq_none, hit_none = sym["PHQ-9"] == "none", sym["HiTOP-SR"] == "none"
print(f"\nPHQ-9 only: {(~phq_none & hit_none).sum()}, HiTOP-SR only: {(phq_none & ~hit_none).sum()}, "
      f"neither: {pct((phq_none & hit_none).sum())}")
print(f"No full match in either: {pct(((sym['PHQ-9'] != 'full') & (sym['HiTOP-SR'] != 'full')).sum())}")

print("\nItems used in full matches:")
for q in ("PHQ-9", "HiTOP-SR"):
    print(f"  {q}: {cov[q][sym[q] == 'full'].explode().nunique()}")
full_hit = cov["HiTOP-SR"][sym["HiTOP-SR"] == "full"]
two = {"Distress-Dysphoria", "Suicidality"}
print(f"HiTOP-SR full matches with an item from Distress-Dysphoria or Suicidality: "
      f"{full_hit.map(lambda its: any(scale[i] in two for i in its)).mean():.0%}")
used = set(cov["HiTOP-SR"][sym["HiTOP-SR"] != "none"].explode().dropna().map(scale))
print(f"HiTOP-SR scales with no full or partial match: {len(set(scale.values()) - used)} of {len(set(scale.values()))}")
down = cov["PHQ-9"][sym["PHQ-9"] != "none"].map(lambda its: "PHQ9_2" in its).sum()
print(f"Experiences matched fully or partly by PHQ9_2 ({phq_items['PHQ9_2']}): {down}")

hit_only = sym[phq_none & ~hit_none].copy()
hit_only["scale"] = cov["HiTOP-SR"][hit_only.index].str[0].map(scale)
print(f"\nHiTOP-SR only ({len(hit_only)}), by scale of the first matched item:")
for s, g in sorted(hit_only.groupby("scale"), key=lambda x: -len(x[1]))[:8]:
    ex = g.iloc[0]
    print(f"  {len(g):3d}  {s}  e.g. {ex.label} -> {item_text[cov['HiTOP-SR'][g.index[0]][0]]}")

f_thm, f_asg = run / "neither_themes.json", run / "neither_assign.jsonl"
if f_thm.exists() and f_asg.exists():
    names = {t["id"]: t["name"] for t in json.load(open(f_thm))} | {"other": "Other"}
    asg = load(f_asg, "theme")
    print(f"\nThemes of the {len(asg)} experiences covered by neither:")
    for tid, k in asg.value_counts().items():
        ex = "; ".join(sym.loc[asg[asg == tid].index[:2], "label"])
        print(f"  {k:3d}  {names.get(tid, tid)}  e.g. {ex}")
