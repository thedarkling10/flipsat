import numpy as np
import torch

import config


def run_in_batches(fn, x, batch=config.EVAL_BATCH):
    with torch.no_grad():
        return torch.cat([fn(x[i:i + batch]) for i in range(0, len(x), batch)])


def to_predictions(logits: torch.Tensor) -> np.ndarray:
    """Most likely class per image; -1 (invalid) if any logit is NaN or infinite."""
    pred = logits.argmax(1)
    pred[~torch.isfinite(logits).all(1)] = -1
    return pred.cpu().numpy()


def predict(model, X_norm) -> np.ndarray:
    model.eval()
    return to_predictions(run_in_batches(model, X_norm))


def macro_f1(pred, y, n_classes) -> float:
    scores = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(scores))


def metrics(pred, y, ref_pred, classes, keep_ids) -> dict:
    acc = float(np.mean(pred == y))
    keep_true = np.isin(y, keep_ids)
    keep_pred = np.isin(pred, keep_ids)
    m = {
        "acc": acc,
        "macro_f1": macro_f1(pred, y, len(classes)),
        "changed": float(np.mean(pred != ref_pred)),
        "invalid": float(np.mean(pred == -1)),
        "critical": int(acc < config.CRITICAL_ACC),
        "missed_keep": float(np.mean(~keep_pred[keep_true])),
        "false_keep": float(np.mean(keep_pred[~keep_true])),
    }
    for c, name in enumerate(classes):
        m[f"acc_{name}"] = float(np.mean(pred[y == c] == c))
    return m
