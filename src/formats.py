from dataclasses import dataclass

import numpy as np

INT8_MAX = 127


@dataclass
class Stored:
    fmt: str
    data: np.ndarray
    scale: float = 1.0

    @property
    def n_bits(self) -> int:
        return self.data.size * self.data.dtype.itemsize * 8


def encode(w: np.ndarray, fmt: str) -> Stored:
    w = np.asarray(w, dtype=np.float32)
    if fmt == "fp32":
        return Stored(fmt, w.copy())
    if fmt == "fp16":
        return Stored(fmt, w.astype(np.float16))
    if fmt == "int8":
        largest = float(np.max(np.abs(w))) if w.size else 0.0
        scale = largest / INT8_MAX if largest > 0 else 1.0
        q = np.clip(np.rint(w / scale), -INT8_MAX, INT8_MAX).astype(np.int8)
        return Stored(fmt, q, scale)
    raise ValueError(f"unknown format {fmt!r}")


def decode(s: Stored, data: np.ndarray = None) -> np.ndarray:
    data = s.data if data is None else data
    with np.errstate(over="ignore", invalid="ignore"):
        if s.fmt == "int8":
            return data.astype(np.float32) * np.float32(s.scale)
        return data.astype(np.float32)


def range_bound(s: Stored) -> float:
    return float(np.max(np.abs(decode(s))))


def range_check(w: np.ndarray, bound: float) -> np.ndarray:
    out = np.array(w, dtype=np.float32, copy=True)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(out) | (np.abs(out) > np.float32(bound))
    out[bad] = 0.0
    return out
