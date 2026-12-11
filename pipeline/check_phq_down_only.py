"""List experiences covered only by PHQ-9 item 2 ("Feeling down, depressed, or hopeless")
and not by the HiTOP-SR, with the HiTOP-SR items the model looked at closest.

    .venv/bin/python pipeline/check_phq_down_only.py work/runs/claude_sonnet_low
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import read_jsonl  # noqa: E402

run = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "work/runs/claude_sonnet_low")
dep = pd.read_csv(ROOT / "work/depression_experiences.csv")
cand = dep[dep["cause_symptom_like"]]
S = pd.DataFrame(read_jsonl(run / "is_symptom.jsonl")).drop_duplicates("n").set_index("n")["is_symptom"]
sym = cand[cand["n"].map(S) == True].copy()  # noqa: E712
P = pd.DataFrame(read_jsonl(run / "cov_phq9.jsonl")).drop_duplicates("n").set_index("n")
H = pd.DataFrame(read_jsonl(run / "cov_hitop.jsonl")).drop_duplicates("n").set_index("n")
sel = sym[sym.n.map(lambda n: P.at[n, "level"] != "none" and P.at[n, "items"][0] == "PHQ9_2"
                    and H.at[n, "level"] == "none")]
print(len(sel), "experiences\n")
print(sel.columns.tolist())
lab = "label" if "label" in sel else sel.columns[1]
for _, r in sel.iterrows():
    print(f"- [{P.at[r.n, 'level']}] {r[lab]}")
