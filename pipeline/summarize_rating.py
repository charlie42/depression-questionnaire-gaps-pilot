"""Summarize the hand ratings of 'part' judgements (from make_rating_sheet.py) and project them onto coverage.

    .venv/bin/python pipeline/summarize_rating.py work/rating/partial_check_ratings.csv
"""
import sys
from math import sqrt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
d = pd.read_csv(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "work/rating/partial_check_ratings.csv"))
names = {1: "basically full", 2: "one piece only", 3: "loose", 4: "no match"}


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


n = len(d)
for k, name in names.items():
    x = int((d.rating == k).sum())
    lo, hi = wilson(x, n)
    print(f"{name:15s} {x:2d}/{n} = {x/n:4.0%}  (95% CI {lo:.0%}-{hi:.0%})")

full_share = (d.rating.isin([1, 2])).mean()  # 'one piece only' kept as covered
lo, hi = wilson(int(d.rating.isin([1, 2]).sum()), n)
# Sonnet run: full / part / none shares
for q, f, p, none in (("PHQ-9", .39, .43, .18), ("HiTOP-SR", .40, .45, .15)):
    print(f"{q}: covered if 'part' reassigned by hand ratings ~ {f + p*full_share:.0%} "
          f"(range {f + p*lo:.0%}-{f + p*hi:.0%}); not covered ~ {none + p*(1-full_share):.0%}")
