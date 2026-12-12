import json

import numpy as np
import torch

import config


def download_and_cache():
    import torchvision

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        ds = torchvision.datasets.EuroSAT(root=str(config.DATA_DIR), download=True)
    except Exception as e:
        raise SystemExit(
            f"EuroSAT download failed: {e}\n"
            "Manual fix: download EuroSAT.zip (RGB) from "
            "https://github.com/phelber/EuroSAT, unzip so that the class folders are in\n"
            f"  {config.DATA_DIR / 'eurosat' / '2750'}\n"
            "and run this script again."
        )
    print(f"loading {len(ds)} images ...")
    X = np.empty((len(ds), 64, 64, 3), dtype=np.uint8)
    y = np.empty(len(ds), dtype=np.int64)
    for i in range(len(ds)):
        img, label = ds[i]
        X[i] = np.asarray(img.convert("RGB"), dtype=np.uint8)
        y[i] = label
    np.savez_compressed(config.ARRAYS_FILE, X=X, y=y, classes=np.array(ds.classes))
    print(f"cached -> {config.ARRAYS_FILE}")
    return X, y, list(ds.classes)


def load_arrays():
    d = np.load(config.ARRAYS_FILE, allow_pickle=False)
    return d["X"], d["y"], [str(c) for c in d["classes"]]


def make_split(y: np.ndarray, classes, seed=config.SEED, fractions=config.SPLIT):
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for c in range(len(classes)):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_tr = int(round(fractions[0] * idx.size))
        n_va = int(round(fractions[1] * idx.size))
        parts["train"] += idx[:n_tr].tolist()
        parts["val"] += idx[n_tr:n_tr + n_va].tolist()
        parts["test"] += idx[n_tr + n_va:].tolist()
    split = {k: sorted(v) for k, v in parts.items()}
    split["classes"] = list(classes)
    split["seed"] = seed
    return split


def save_split(split, X):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if config.SPLIT_FILE.exists():
        old = json.loads(config.SPLIT_FILE.read_text())
        if any(old[k] != split[k] for k in ("train", "val", "test")):
            raise SystemExit("split.json exists and differs; refusing to overwrite a frozen split")
        print("split.json already frozen and identical")
    else:
        config.SPLIT_FILE.write_text(json.dumps(split))
        print(f"split frozen -> {config.SPLIT_FILE}")
    tr = X[split["train"]].astype(np.float64) / 255.0
    norm = {"mean": tr.mean(axis=(0, 1, 2)).tolist(), "std": tr.std(axis=(0, 1, 2)).tolist()}
    config.NORM_FILE.write_text(json.dumps(norm))
    return norm


def load_split():
    return json.loads(config.SPLIT_FILE.read_text())


def load_norm():
    return json.loads(config.NORM_FILE.read_text())


def to_tensor_u8(X: np.ndarray) -> torch.Tensor:
    """NHWC uint8 -> NCHW uint8 tensor."""
    return torch.from_numpy(np.ascontiguousarray(X.transpose(0, 3, 1, 2)))


def normalize(xb_u8: torch.Tensor, norm) -> torch.Tensor:
    mean = torch.tensor(norm["mean"], device=xb_u8.device).view(1, 3, 1, 1)
    std = torch.tensor(norm["std"], device=xb_u8.device).view(1, 3, 1, 1)
    return (xb_u8.float() / 255.0 - mean) / std


def get_split_tensors(name: str, device="cpu"):
    X, y, _ = load_arrays()
    idx = load_split()[name]
    return to_tensor_u8(X[idx]).to(device), torch.from_numpy(y[idx]).to(device)
