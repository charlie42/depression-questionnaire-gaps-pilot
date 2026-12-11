"""For the themes of experiences with no FULL match (step 4 --covered full), how many in each
theme have a partial match somewhere vs no match at all.

    .venv/bin/python pipeline/check_full_themes_split.py work/runs/claude_sonnet_low
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import read_jsonl  # noqa: E402

run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "work/runs/claude_sonnet_low")
P = pd.DataFrame(read_jsonl(run / "cov_phq9.jsonl")).drop_duplicates("n").set_index("n")["level"]
H = pd.DataFrame(read_jsonl(run / "cov_hitop.jsonl")).drop_duplicates("n").set_index("n")["level"]
name = {t["id"]: t["name"] for t in json.load(open(run / "neither_themes_full.json"))}
a = pd.DataFrame(read_jsonl(run / "neither_assign_full.jsonl")).drop_duplicates("n")
a["theme"] = a.theme.map(lambda t: name.get(t, "other"))
a["match"] = ["no match" if P[n] == "none" and H[n] == "none" else "partial" for n in a.n]
t = pd.crosstab(a.theme, a.match)
t["total"] = t.sum(axis=1)
print(t.sort_values("total", ascending=False))
