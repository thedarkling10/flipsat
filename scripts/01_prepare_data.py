"""Download EuroSAT RGB, cache it, freeze the 70/15/15 stratified split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import config
from src.data import download_and_cache, load_arrays, make_split, save_split

if __name__ == "__main__":
    if config.ARRAYS_FILE.exists():
        X, y, classes = load_arrays()
        print(f"using cached arrays {config.ARRAYS_FILE}")
    else:
        X, y, classes = download_and_cache()
    print(f"{len(y)} images, classes: {classes}")
    print("per class:", dict(zip(classes, np.bincount(y).tolist())))
    split = make_split(y, classes)
    print({k: len(split[k]) for k in ("train", "val", "test")})
    norm = save_split(split, X)
    print("norm:", norm)
    missing = [c for c in config.KEEP_CLASSES if c not in classes]
    if missing:
        raise SystemExit(f"KEEP_CLASSES not in dataset: {missing}")
