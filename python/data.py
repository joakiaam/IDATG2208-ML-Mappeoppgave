"""The two datasets, each with a seeded 80/20 train/test split.

Dataset 1: California housing (regression, 20,640 rows, 8 features), exactly as
           sklearn.datasets.fetch_california_housing returns it.
Dataset 2: Covertype as the paper uses it: libsvm's covtype.binary (class 2 vs the
           rest, 581,012 rows, 54 features), the file the authors' get_dataset.py downloads.

Seed 42 gives exactly the authors' split: train_test_split(test_size=0.2,
random_state=42) in their experiments/python/get_dataset.py.

Usage:  uv run python python/data.py     # download both into data/raw/ once
"""
import os
import subprocess
from functools import cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing, fetch_openml, load_svmlight_file
from sklearn.datasets._base import _pkl_filepath
from sklearn.model_selection import train_test_split

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
DATASETS = ("california_housing", "covtype")
COVTYPE_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/covtype.libsvm.binary.bz2"


def _seed_california_cache():
    """sklearn downloads cal_housing.tgz from figshare, which answers 403 (Dec 2026).
    OpenML 537 ("houses") is the same StatLib file, already in the column order sklearn
    stores, so we write sklearn's cache file from it and sklearn does the rest
    (feature derivation, target in 100k USD) as usual."""
    path = Path(_pkl_filepath(str(RAW), "cal_housing.pkz"))
    if path.exists():
        return
    frame = fetch_openml(data_id=537, data_home=RAW, as_frame=True, parser="liac-arff").frame
    order = ["median_house_value", "median_income", "housing_median_age", "total_rooms",
             "total_bedrooms", "population", "households", "latitude", "longitude"]
    data = frame[order].to_numpy(dtype=np.float64)
    assert data.shape == (20640, 9) and np.allclose(data[0], [452600, 8.3252, 41, 880, 129, 322, 126, 37.88, -122.23])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, path, compress=6)


@cache
def _raw(name: str):
    if name == "california_housing":
        _seed_california_cache()
        return fetch_california_housing(data_home=RAW, return_X_y=True)
    if name == "covtype":
        bz = RAW / "covtype.libsvm.binary.bz2"
        if not bz.exists():
            RAW.mkdir(parents=True, exist_ok=True)
            # Download to a private temp file, then rename atomically: parallel workers may
            # all get here, and none may read a half-written file just because it exists.
            tmp = bz.with_name(f"{bz.name}.{os.getpid()}.part")
            # curl, not urllib: Python 3.14 rejects this server's certificate (no Subject Key Identifier)
            subprocess.run(["curl", "-sSfL", "-o", str(tmp), COVTYPE_URL], check=True)
            os.replace(tmp, bz)
        X, y = load_svmlight_file(str(bz))
        return X, (y == 2).astype(np.float64)  # labels 1/2 -> 0/1, as in get_dataset.py
    raise ValueError(f"unknown dataset {name!r}, expected one of {DATASETS}")


def load(name: str, seed: int):
    """Return X_train, X_test, y_train, y_test for one seed."""
    X, y = _raw(name)
    return train_test_split(X, y, test_size=0.2, random_state=seed)


if __name__ == "__main__":
    for name in DATASETS:
        Xtr, Xte, ytr, yte = load(name, 42)
        print(f"{name}: {len(ytr)} train / {len(yte)} test, {Xtr.shape[1]} features")
    print(f"Cached in {RAW}")
