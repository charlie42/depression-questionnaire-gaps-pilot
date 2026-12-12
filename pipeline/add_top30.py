"""Add HiTOP-SR top-30 retrieval rows (all-mpnet-base-v2 on masked 'label: quote') for experiences
missing from work/depression_hitop_top30.npz, e.g. after keeping more stated causes.

    uv run --with sentence-transformers --with pandas python pipeline/add_top30.py life
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from mask import mask  # noqa: E402

causes = sys.argv[1].split(",")
f = ROOT / "work/depression_hitop_top30.npz"
z = np.load(f)
have = set(int(n) for n in z["n"])
dep = pd.read_csv(ROOT / "work/depression_experiences.csv")
new = dep[dep.cause.isin(causes) & ~dep.n.isin(have)]
print(f"adding {len(new)} rows")
items = pd.read_csv(ROOT / "data/items/hitop_sr.csv")["Text"].tolist()
m = SentenceTransformer("all-mpnet-base-v2", device="cpu")
e = m.encode([mask(f"{r.label}: {r.quote}") for r in new.itertuples()], normalize_embeddings=True, batch_size=64)
ie = m.encode(items, normalize_embeddings=True)
top = np.argsort(-(e @ ie.T), axis=1)[:, :30]
np.savez(f, n=np.concatenate([z["n"], new.n.to_numpy()]), top30=np.concatenate([z["top30"], top]))
print(f"saved {f}")
