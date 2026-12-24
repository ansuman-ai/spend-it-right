"""Why the model predicts what it does: exact per-feature contributions (TreeSHAP).

LightGBM's pred_contrib gives SHAP values for tree models: the P50 lift of a
post equals the sum of its feature contributions plus a bias term. That is
what answers "why this creator?" and "why not that one?" with numbers that
come from the trained model, never from the LLM.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

LABELS = {
    "hist_median": "creator's typical views",
    "hist_trend": "creator's recent momentum",
    "hist_std": "how consistent the creator is",
    "hist_like_rate": "creator's like rate",
    "hist_comment_rate": "creator's comment rate",
    "fmt_advantage": "how this format does for the creator",
    "type_advantage": "how this content type does for the creator",
    "type_hist_n": "how often the creator makes this content type",
    "spons_hist_lift": "how the creator's sponsored posts do",
    "spons_hist_share": "how often the creator posts sponsored content",
    "sponsored": "post is sponsored",
    "is_short": "post is a Short",
    "duration_log": "video length",
    "content_type": "content type",
    "topic": "topic",
    "niche": "niche",
    "trend_short": "topic interest this week",
    "trend_long": "topic interest this month",
    "days_since_prev": "days since the creator's last post",
    "posts_30d": "posts in the last 30 days",
    "days_since_hist_last": "age of the creator's history",
    "hour_ist": "posting hour",
    "weekday": "posting day",
    "channel_age_days": "channel age",
    "log_age_at_fetch": "measurement age",
}


def contributions(model: lgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    raw = model.predict(X, num_iteration=model.best_iteration or None, pred_contrib=True)
    return pd.DataFrame(raw, columns=[*model.feature_name(), "bias"], index=X.index)


def _fmt(v) -> str:
    if isinstance(v, float | np.floating):
        return "missing" if not np.isfinite(v) else f"{v:.3g}"
    return str(v)


def top_drivers(contrib: pd.Series, x: pd.Series, k: int = 5) -> list[dict]:
    c = contrib.drop("bias")
    c = c[c.abs() > 1e-9]
    order = c.abs().sort_values(ascending=False).index[:k]
    return [{"feature": f, "label": LABELS.get(f, f.replace("_", " ")),
             "value": _fmt(x.get(f)), "effect_log": round(float(c[f]), 4),
             "effect_pct_views": round(float(np.expm1(c[f]) * 100), 1)} for f in order]


def why_not(contrib_a: pd.Series, contrib_b: pd.Series, x_a: pd.Series, x_b: pd.Series,
            k: int = 5) -> dict:
    """Where A beats B (or not): the features whose contributions differ most."""
    diff = (contrib_a - contrib_b).drop("bias")
    order = diff.abs().sort_values(ascending=False).index[:k]
    return {
        "gap_log": round(float(diff.sum()), 4),
        "gap_pct_views": round(float(np.expm1(diff.sum()) * 100), 1),
        "reasons": [{"feature": f, "label": LABELS.get(f, f.replace("_", " ")),
                     "a": _fmt(x_a.get(f)), "b": _fmt(x_b.get(f)),
                     "favours": "a" if diff[f] > 0 else "b",
                     "gap_log": round(float(diff[f]), 4)} for f in order],
    }
