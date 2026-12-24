"""Point-in-time creator history features.

For a post published at time t, the "history" is the creator's posts published
before t - gap_days. Only those posts' views are used: they were read at
collection time, but by t they were already gap_days old, so their views had
mostly levelled off. Posting cadence uses every earlier post, because publish
times are public the moment a video goes live.

Everything here is computed per creator with sorted arrays and searchsorted,
so each row only ever looks at strictly earlier rows.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from sir.features.io import to_seconds

DAY = 86400.0

HISTORY_COLUMNS = [
    "hist_n", "hist_median", "hist_mean", "hist_std", "hist_p25", "hist_p75", "hist_max",
    "hist_trend", "hist_like_rate", "hist_comment_rate",
    "fmt_hist_n", "fmt_hist_median", "fmt_advantage",
    "type_hist_n", "type_hist_median", "type_advantage",
    "spons_hist_n", "spons_hist_share", "spons_hist_lift",
    "days_since_hist_last",
]
CADENCE_COLUMNS = ["days_since_prev", "posts_7d", "posts_30d", "posts_90d"]


def _median(a: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    return float(np.median(a)) if a.size else np.nan


def _last(positions: np.ndarray, k: int, window: int) -> tuple[int, np.ndarray]:
    """Positions (from a sorted index array) that are < k: count and the last `window`."""
    j = int(np.searchsorted(positions, k, side="left"))
    return j, positions[max(0, j - window) : j]


def creator_history(
    g: pd.DataFrame,
    *,
    gap_days: float,
    window: int,
    trend_window: int,
    sponsor_window: int,
) -> pd.DataFrame:
    """History + cadence features for one creator's posts (any order in, same index out)."""
    g = g.sort_values("published_at", kind="mergesort")
    t = to_seconds(g["published_at"]).to_numpy()
    lv = g["log_views"].to_numpy(dtype=float)
    like_rate = g["like_rate"].to_numpy(dtype=float)
    comment_rate = g["comment_rate"].to_numpy(dtype=float)
    spons = g["sponsored"].to_numpy(dtype=bool)
    fmt = g["format_group"].to_numpy()
    ctype = g["content_type"].to_numpy()
    n = len(g)

    cut = np.searchsorted(t, t - gap_days * DAY, side="left")  # history = rows [0, cut)
    fmt_pos = {f: np.flatnonzero(fmt == f) for f in np.unique(fmt)}
    type_pos = {c: np.flatnonzero(ctype == c) for c in np.unique(ctype)}

    out = {c: np.full(n, np.nan) for c in HISTORY_COLUMNS}
    for i in range(n):
        k = int(cut[i])
        out["hist_n"][i] = k
        out["fmt_hist_n"][i] = np.searchsorted(fmt_pos[fmt[i]], k)
        out["type_hist_n"][i] = np.searchsorted(type_pos[ctype[i]], k)
        if k == 0:
            out["spons_hist_n"][i] = 0
            continue
        h = lv[max(0, k - window) : k]
        hv = h[~np.isnan(h)]
        if hv.size:
            med = float(np.median(hv))
            out["hist_median"][i] = med
            out["hist_mean"][i] = float(hv.mean())
            out["hist_std"][i] = float(hv.std(ddof=1)) if hv.size > 1 else np.nan
            out["hist_p25"][i], out["hist_p75"][i] = np.percentile(hv, [25, 75])
            out["hist_max"][i] = float(hv.max())
            recent = lv[max(0, k - trend_window) : k]
            out["hist_trend"][i] = _median(recent) - med
        out["hist_like_rate"][i] = _median(like_rate[max(0, k - window) : k])
        out["hist_comment_rate"][i] = _median(comment_rate[max(0, k - window) : k])
        out["days_since_hist_last"][i] = (t[i] - t[k - 1]) / DAY

        _, sel = _last(fmt_pos[fmt[i]], k, window)
        out["fmt_hist_median"][i] = _median(lv[sel])
        _, sel = _last(type_pos[ctype[i]], k, window)
        out["type_hist_median"][i] = _median(lv[sel])

        s_lo = max(0, k - sponsor_window)
        s_lv, s_sp = lv[s_lo:k], spons[s_lo:k]
        out["spons_hist_n"][i] = int(s_sp.sum())
        out["spons_hist_share"][i] = float(s_sp.mean())
        if s_sp.sum() >= 2 and (~s_sp).sum() >= 2:
            out["spons_hist_lift"][i] = _median(s_lv[s_sp]) - _median(s_lv[~s_sp])

    res = pd.DataFrame(out, index=g.index)
    res["fmt_advantage"] = res["fmt_hist_median"] - res["hist_median"]
    res["type_advantage"] = res["type_hist_median"] - res["hist_median"]

    # cadence: all earlier posts (publish times are public)
    res["days_since_prev"] = np.r_[np.nan, np.diff(t)] / DAY
    idx = np.arange(n)
    for days, col in ((7, "posts_7d"), (30, "posts_30d"), (90, "posts_90d")):
        res[col] = idx - np.searchsorted(t, t - days * DAY, side="left")
    return res


def _history_chunk(groups: list[pd.DataFrame], cfg: dict) -> pd.DataFrame:
    return pd.concat(
        [
            creator_history(
                g,
                gap_days=cfg["gap_days"],
                window=cfg["window"],
                trend_window=cfg["trend_window"],
                sponsor_window=cfg["sponsor_window"],
            )
            for g in groups
        ]
    )


HISTORY_INPUTS = ["channel_id", "published_at", "log_views", "like_rate", "comment_rate",
                  "sponsored", "format_group", "content_type"]


def history_features(v: pd.DataFrame, cfg: dict, n_jobs: int | None = None) -> pd.DataFrame:
    """Apply creator_history to every creator, in parallel across processes.

    Returns a frame aligned to v.index. Results do not depend on n_jobs.
    """
    groups = [g for _, g in v[HISTORY_INPUTS].groupby("channel_id", sort=False)]
    n_jobs = n_jobs if n_jobs is not None else min(os.cpu_count() or 1, 16)
    if n_jobs <= 1 or len(groups) < 50:
        return _history_chunk(groups, cfg).reindex(v.index)
    chunks = [groups[i::n_jobs] for i in range(n_jobs)]
    # spawn, not fork: the parent holds pandas/arrow threads and fork can deadlock
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as pool:
        parts = list(pool.map(_history_chunk, chunks, [cfg] * len(chunks)))
    return pd.concat(parts).reindex(v.index)
