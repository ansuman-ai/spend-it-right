"""Evaluation metrics for lift predictions, ranges and rankings."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    rho = spearmanr(y, pred).statistic if np.std(pred) > 0 and len(y) > 2 else float("nan")
    return {"n": len(y), "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))), "bias": float(np.mean(err)),
            "spearman": float(rho)}


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    inside = (y >= lo) & (y <= hi)
    return {"coverage": float(inside.mean()), "width": float(np.mean(hi - lo)),
            "below": float((y < lo).mean()), "above": float((y > hi).mean())}


def top_precision(y: np.ndarray, score: np.ndarray, frac: float = 0.1) -> float:
    """Of the posts ranked in the top `frac` by score, the share that are truly top `frac`."""
    y, score = np.asarray(y, float), np.asarray(score, float)
    k = max(1, round(len(y) * frac))
    if np.std(score) == 0:
        return float(frac)  # a constant score is no better than random
    top_pred = np.argsort(-score, kind="stable")[:k]
    thresh = np.sort(y)[-k]
    return float((y[top_pred] >= thresh).mean())


def grouped_spearman(y, score, groups, min_size: int = 5) -> float:
    """Mean within-group rank correlation (e.g. posts of one niche in one week)."""
    d = pd.DataFrame({"y": y, "s": score, "g": groups})
    vals = []
    for _, g in d.groupby("g"):
        if len(g) >= min_size and g["s"].std() > 0 and g["y"].std() > 0:
            vals.append(spearmanr(g["y"], g["s"]).statistic)
    return float(np.mean(vals)) if vals else float("nan")


def score_model(y, p50, lo=None, hi=None, quantiles=(0.1, 0.5, 0.9)) -> dict:
    out = point_metrics(y, p50)
    out["top10_precision"] = top_precision(y, p50)
    if lo is not None and hi is not None:
        out.update(interval_metrics(y, lo, hi))
        out["pinball"] = float(np.mean([pinball(y, q, a)
                                        for q, a in zip((lo, p50, hi), quantiles, strict=True)]))
    return out
