"""Simple baselines the trained model must beat.

B1 "creator's recent median" is the brief's first baseline: predict that the
post does exactly as well as the creator's usual post, i.e. lift = 0. Its range
is the spread of lifts seen in training (same for every post).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def recent_median(test: pd.DataFrame, train_y: pd.Series, quantiles) -> np.ndarray:
    lo_q, hi_q = train_y.quantile([quantiles[0], quantiles[-1]]).to_numpy()
    n = len(test)
    return np.column_stack([np.full(n, lo_q), np.zeros(n), np.full(n, hi_q)])


def recent_mean(test: pd.DataFrame, train_y: pd.Series, quantiles) -> np.ndarray:
    """Creator's recent mean instead of median (pulled up by past hits)."""
    p50 = (test["hist_mean"] - test["baseline"]).fillna(0).to_numpy()
    resid = train_y  # spread around zero, shifted by the mean offset
    lo_q, hi_q = resid.quantile([quantiles[0], quantiles[-1]]).to_numpy()
    return np.column_stack([p50 + lo_q, p50, p50 + hi_q])


def creator_spread(test: pd.DataFrame, train_y: pd.Series, quantiles) -> np.ndarray:
    """Median plus the creator's own point-in-time p25-p75 spread, scaled to an 80% range."""
    iqr = (test["hist_p75"] - test["hist_p25"]).to_numpy()
    fallback = float(train_y.quantile(0.75) - train_y.quantile(0.25))
    iqr = np.where(np.isfinite(iqr) & (iqr > 0), iqr, fallback)
    half = 1.9 * iqr / 2  # normal: P90-P10 = 2*1.28 sd, IQR = 1.35 sd
    return np.column_stack([-half, np.zeros(len(test)), half])


BASELINES = {"B1_recent_median": recent_median, "B1b_recent_mean": recent_mean,
             "B1c_creator_spread": creator_spread}
