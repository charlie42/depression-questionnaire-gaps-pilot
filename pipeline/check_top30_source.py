"""Check that work/depression_hitop_top30.npz matches all-mpnet-base-v2 retrieval on masked 'label: quote'.

    .venv/bin/python pipeline/check_top30_source.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from mask import mask  # noqa: E402

z = np.load(ROOT / "work/depression_hitop_top30.npz")
dep = pd.read_csv(ROOT / "work/depression_experiences.csv").set_index("n")
items = pd.read_csv(ROOT / "data/items/hitop_sr.csv")["Text"].tolist()
ns = [int(n) for n in z["n"][:50]]
m = SentenceTransformer("all-mpnet-base-v2", device="cpu")
e = m.encode([mask(f"{dep.label[n]}: {dep.quote[n]}") for n in ns], normalize_embeddings=True)
ie = m.encode(items, normalize_embeddings=True)
mine = np.argsort(-(e @ ie.T), axis=1)[:, :30]
overlap = [len(set(a) & set(b)) / 30 for a, b in zip(mine, z["top30"][:50])]
print(f"mean overlap of top-30 sets on 50 rows: {np.mean(overlap):.3f}; top-1 match {np.mean(mine[:, 0] == z['top30'][:50, 0]):.2f}")
