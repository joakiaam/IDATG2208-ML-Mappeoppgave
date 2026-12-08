"""Download California housing and Covertype, split 80/20, write LightGBM CLI files.
Format: CSV, no header, label in the first column (LightGBM's CLI default)."""
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_california_housing, fetch_covtype
from sklearn.model_selection import train_test_split

SEED = 42
OUT = Path("../data")
OUT.mkdir(exist_ok=True)

def save(name, X, y, stratify=None):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=stratify)
    for split, Xs, ys in [("train", Xtr, ytr), ("test", Xte, yte)]:
        np.savetxt(OUT / f"{name}.{split}", np.column_stack([ys, Xs]),
                   delimiter=",", fmt="%.10g")
    print(f"{name}: {len(ytr)} train / {len(yte)} test, {X.shape[1]} features")

# Dataset 1: regression
X, y = fetch_california_housing(return_X_y=True)
save("california_housing", X, y)

# Dataset 2: classification, classes 1..7 -> 0..6 for LightGBM multiclass
X, y = fetch_covtype(return_X_y=True)
save("covtype", X, y - 1, stratify=y)
