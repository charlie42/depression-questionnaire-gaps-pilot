"""For each experience, the 30 most similar HiTOP-SR items (all-mpnet-base-v2 on the masked 'label: quote').
Adds rows for experiences not yet in work/depression_hitop_top30.npz; creates the file if it is missing.

    pip install sentence-transformers
    python pipeline/make_top30.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from mask import mask  # noqa: E402
from run_pipeline import candidates  # noqa: E402

f = ROOT / "work/depression_hitop_top30.npz"
z = np.load(f) if f.exists() else {"n": np.array([], int), "top30": np.empty((0, 30), int)}
new = candidates(pd.read_csv(ROOT / "work/depression_experiences.csv"))
new = new[~new.n.isin(z["n"])]
print(f"adding {len(new)} experiences")
if len(new):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("all-mpnet-base-v2", device="cpu")
    e = m.encode([mask(f"{r.label}: {r.quote}") for r in new.itertuples()], normalize_embeddings=True, batch_size=64)
    ie = m.encode(pd.read_csv(ROOT / "data/items/hitop_sr.csv")["Text"].tolist(), normalize_embeddings=True)
    top = np.argsort(-(e @ ie.T), axis=1)[:, :30]
    np.savez(f, n=np.concatenate([z["n"], new.n.to_numpy()]), top30=np.concatenate([z["top30"], top]))
    print(f"saved {f}")
