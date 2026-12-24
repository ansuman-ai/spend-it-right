"""Conformalised quantile regression (CQR), optionally per group (Mondrian).

Given raw P10/P90 from quantile models, widen (or narrow) the range by the
finite-sample quantile of the conformity scores on a held-out calibration set,
so the range covers the true lift ~80% of the time on exchangeable data.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def conformity(y, lo, hi) -> np.ndarray:
    return np.maximum(np.asarray(lo) - np.asarray(y), np.asarray(y) - np.asarray(hi))


def cqr_offset(scores: np.ndarray, coverage: float) -> float:
    n = len(scores)
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1) * coverage) / n)
    return float(np.quantile(scores, level, method="higher"))


def fit_cqr(y, lo, hi, coverage: float, groups=None, min_group: int = 50) -> dict:
    scores = conformity(y, lo, hi)
    out = {"global": cqr_offset(scores, coverage), "groups": {}, "n": len(scores)}
    if groups is not None:
        g = pd.Series(np.asarray(groups)).astype(str)
        for name, idx in g.groupby(g).groups.items():
            if len(idx) >= min_group:
                out["groups"][name] = cqr_offset(scores[np.asarray(idx)], coverage)
    return out


def apply_cqr(lo, hi, offsets: dict, groups=None) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if groups is None:
        off = np.full(len(lo), offsets["global"])
    else:
        off = (pd.Series(np.asarray(groups)).astype(str)
               .map(offsets["groups"]).fillna(offsets["global"]).to_numpy(float))
    new_lo, new_hi = lo - off, hi + off
    # a negative offset must not flip the interval
    mid = (lo + hi) / 2
    return np.minimum(new_lo, mid), np.maximum(new_hi, mid)
