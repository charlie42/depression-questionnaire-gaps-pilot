"""Compare two runs' HiTOP-SR and PHQ-9 judgements on shared rows, and print example disagreements.

    .venv/bin/python pipeline/compare_judges.py work/runs/agy_gemini-4-carbon-medium_medium work/runs/claude_sonnet_low
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, multivariate_normal, norm, spearmanr
from sklearn.metrics import cohen_kappa_score

ORD = {"none": 0, "part": 1, "full": 2}


def polychoric(x, y):
    """Correlation of the latent judgements, allowing each rater its own cut-offs (two-step ML)."""
    k = 3
    tab = np.array([[np.sum((x == i) & (y == j)) for j in range(k)] for i in range(k)], float)
    def cuts(m):
        c = np.cumsum(m) / m.sum()
        return np.concatenate([[-8], norm.ppf(np.clip(c[:-1], 1e-6, 1 - 1e-6)), [8]])
    tx, ty = cuts(tab.sum(1)), cuts(tab.sum(0))
    def nll(r):
        mv = multivariate_normal([0, 0], [[1, r], [r, 1]])
        F = lambda a, b: mv.cdf([a, b])
        ll = 0
        for i in range(k):
            for j in range(k):
                if tab[i, j]:
                    p = F(tx[i+1], ty[j+1]) - F(tx[i], ty[j+1]) - F(tx[i+1], ty[j]) + F(tx[i], ty[j])
                    ll += tab[i, j] * np.log(max(p, 1e-12))
        return -ll
    return minimize_scalar(nll, bounds=(-0.999, 0.999), method="bounded").x

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from run_pipeline import read_jsonl  # noqa: E402

a, b = [ROOT / p for p in sys.argv[1:3]]
dep = pd.read_csv(ROOT / "work/depression_experiences.csv").set_index("n")
hit = pd.read_csv(ROOT / "data/items/hitop_sr.csv")
text = {f"HSR_{int(h):03d}": t for h, t in zip(hit.HSR, hit.Text)}
text |= dict(pd.read_csv(ROOT / "data/items/phq9.csv").values)


def load(run, f):
    return pd.DataFrame(read_jsonl(run / f)).drop_duplicates("n").set_index("n")


for f in ("cov_phq9.jsonl", "cov_hitop.jsonl"):
    A, B = load(a, f), load(b, f)
    both = A.index.intersection(B.index)
    A, B = A.loc[both], B.loc[both]
    print(f"\n=== {f}: {len(both)} shared rows")
    print(f"none: {a.name} {100*(A.level=='none').mean():.0f}%  vs  {b.name} {100*(B.level=='none').mean():.0f}%")
    ya, yb = (A.level != "none"), (B.level != "none")
    po = (ya == yb).mean()
    pe = ya.mean() * yb.mean() + (1 - ya.mean()) * (1 - yb.mean())
    print(f"covered yes/no agreement: {100*po:.0f}%, Cohen's kappa {(po - pe) / (1 - pe):.2f}")
    lv = ["full", "part", "none"]
    p3 = (A.level == B.level).mean()
    pe3 = sum((A.level == l).mean() * (B.level == l).mean() for l in lv)
    print(f"3-level agreement: {100*p3:.0f}%, Cohen's kappa {(p3 - pe3) / (1 - pe3):.2f}")
    only_a, only_b = (ya & ~yb).sum(), (yb & ~ya).sum()
    print(f"disagreements: only {a.name} covered {only_a}, only {b.name} covered {only_b}")
    bc = both[ya & yb]
    share = sum(bool(set(A["items"][n]) & set(B["items"][n])) for n in bc) / max(len(bc), 1)
    print(f"both covered: {len(bc)}; share where they name at least one same item: {100*share:.0f}%")
    # Is the disagreement a consistent threshold shift rather than noise?
    n_ = len(both)
    print(f"Gemini-covered also Sonnet-covered (nestedness): {100*(ya & yb).sum()/max(ya.sum(),1):.0f}% of {ya.sum()}")
    print(f"McNemar exact p: {binomtest(int(only_a), int(only_a + only_b)).pvalue:.1e}; "
          f"bias index (Byrt 1993) {(only_b - only_a)/n_:.2f}; PABAK {2*po - 1:.2f}")
    oa = A.level.map(ORD).to_numpy(); ob = B.level.map(ORD).to_numpy()
    print(f"full/part/none: quadratic-weighted kappa {cohen_kappa_score(oa, ob, weights='quadratic'):.2f}, "
          f"Spearman {spearmanr(oa, ob)[0]:.2f}, polychoric {polychoric(oa, ob):.2f}")
    dis = both[(A.level == "none") & (B.level == "full")]
    print(f"{a.name} none but {b.name} full: {len(dis)}")
    for n in dis[:15]:
        its = "; ".join(text.get(i, i) for i in B["items"][n])
        print(f"  [{n}] \"{dep.quote[n]}\"\n       -> {its}")
