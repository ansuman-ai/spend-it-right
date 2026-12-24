"""Training labels.

Primary label: log1p(views at collection) for videos aged min..max days at
collection, where views have mostly levelled off. The model predicts *lift*:
that label minus the creator's point-in-time baseline (median log views of
history posts), i.e. "how will this post do compared with this creator's
usual posts". Age at collection is kept as a measurement control.

Exact-age labels: views at 1/3/7 days interpolated from repeated snapshots
(log-linear between the two snapshots around that age). They exist only for
videos published while snapshots were running, and are the cleanest check
of short-horizon predictions and growth curves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86400.0


def primary_labels(v: pd.DataFrame, baseline: pd.Series, cfg: dict, curve=None) -> pd.DataFrame:
    """Labels; with a growth curve, every label is put on a "views at 30 days" footing."""
    age = (v["stats_fetched_at"] - v["published_at"]).dt.total_seconds() / DAY
    lv = np.log1p(v["view_count"].astype(float))
    matured = (age >= cfg["min_age_days"]) & (age <= cfg["max_age_days"]) & lv.notna()
    out = pd.DataFrame(index=v.index)
    out["age_at_fetch_days"] = age
    out["log_age_at_fetch"] = np.log(age.clip(lower=1 / 24))
    out["y_log_views_fetch"] = lv.where(matured)
    if curve is None:
        out["y_log_views"] = lv.where(matured)
        out["label_source"] = np.where(matured, "matured", None)
        out["label_weight"] = matured.astype(float)
    else:
        lo = cfg["min_adjust_age_days"]
        # only scale ages the curve actually covers up to 30 days (per format)
        start = v["format_group"].map(lambda f: max(lo, curve.valid_from(f))).astype(float)
        adj = (age >= start) & (age <= cfg["max_age_days"]) & lv.notna()
        out["y_log_views"] = (lv - curve.offset(age, v["format_group"])).where(adj)
        adj = adj | matured
        out["y_log_views"] = (lv - curve.offset(age, v["format_group"])).where(adj)
        out["label_source"] = np.select([matured, adj], ["matured", "adjusted"], None)
        ramp = 0.5 + 0.5 * ((age - lo) / (cfg["min_age_days"] - lo)).clip(0, 1)
        out["label_weight"] = np.where(matured, 1.0, np.where(adj, ramp, 0.0))
    out["baseline"] = baseline
    out["y_lift"] = out["y_log_views"] - baseline
    return out


def views_at_age(snaps: pd.DataFrame, published: pd.Series, age_days: float) -> pd.Series:
    """log1p(views) at an exact age, interpolated between bracketing snapshots.

    snaps: video_id, captured_at, view_count. published: published_at indexed by video_id.
    Returns a Series indexed by video_id (NaN when no snapshot pair brackets the age).
    """
    if snaps.empty:
        return pd.Series(dtype=float)
    s = snaps.merge(published.rename("published_at"), left_on="video_id", right_index=True)
    s["age"] = (s["captured_at"] - s["published_at"]).dt.total_seconds() / DAY
    s["lv"] = np.log1p(s["view_count"].astype(float))
    s = s.sort_values(["video_id", "age"])

    before = s[s["age"] <= age_days].groupby("video_id").tail(1).set_index("video_id")
    after = s[s["age"] >= age_days].groupby("video_id").head(1).set_index("video_id")
    both = before[["age", "lv"]].merge(after[["age", "lv"]], left_index=True, right_index=True,
                                       suffixes=("_b", "_a"), how="inner")
    # require the bracket to be reasonably tight relative to the target age
    tight = (both["age_a"] - both["age_b"]) <= max(2.0, float(age_days))
    both = both[tight]
    span = (both["age_a"] - both["age_b"]).replace(0, np.nan)
    frac = ((age_days - both["age_b"]) / span).fillna(0.0)
    return both["lv_b"] + frac * (both["lv_a"] - both["lv_b"])
