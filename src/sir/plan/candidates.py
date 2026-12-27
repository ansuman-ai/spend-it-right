"""Planning candidates: one row per creator with a 30-day forecast, a price and the
other agents' views (audit notes, niche trend), ready for arbitration and the optimizer.

Prices: real creator quotes are not public, so the default price per post is a rate
card (configs/plan.yaml): a cost per 1,000 of the creator's usual views (recent
typical views, as the market sees them) by format, with a minimum fee. Every plan states this assumption; real quotes can replace it (`quotes`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z90 = 1.2815515655446004


def latest_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The newest post of each creator: its point-in-time features describe the creator
    as of planning."""
    d = df[df["baseline"].notna()].sort_values("published_at")
    last = d.groupby("channel_id").tail(1).copy()
    share = df.groupby("channel_id")["format_group"].apply(lambda s: float((s == "short").mean()))
    last["shorts_share"] = last["channel_id"].map(share)
    last["main_format"] = np.where(last["shorts_share"] >= 0.5, "short", "long")
    # the creator model's recent profile, as of "today" (the newest collected post):
    # same definition as in training, where T is the start of the forecast window
    from sir.intel.creator import PROFILE_COLUMNS, profile_at

    prof = profile_at(df[df["channel_id"].isin(last["channel_id"])], df["published_at"].max())
    for c in PROFILE_COLUMNS:
        last[c] = last["channel_id"].map(prof[c]) if c in prof else np.nan
    return last.reset_index(drop=True)


def rate_card(views_p50: np.ndarray, main_format: np.ndarray, cfg: dict) -> np.ndarray:
    cpm = np.where(np.asarray(main_format) == "short", cfg["cpm_inr"]["short"],
                   cfg["cpm_inr"]["long"])
    return np.maximum(cfg["min_fee_inr"], cpm * np.asarray(views_p50, float) / 1000).round(-2)


def build_candidates(df: pd.DataFrame, creator_model, cfg: dict,
                     audit: pd.DataFrame | None = None, outlook: pd.DataFrame | None = None,
                     subscribers: pd.DataFrame | None = None,
                     quotes: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = latest_rows(df)
    pred = creator_model.predict(rows)
    c = pd.DataFrame({
        "creator": rows["anon_id"].to_numpy(), "channel_id": rows["channel_id"].to_numpy(),
        "niche": rows["niche"].astype(str).to_numpy(), "main_format": rows["main_format"],
        "shorts_share": rows["shorts_share"], "baseline": rows["baseline"].to_numpy(),
        "hist_n": rows["hist_n"].to_numpy(), "last_post": rows["published_at"].to_numpy(),
    })
    for q in ("p10", "p50", "p90"):
        c[f"log_views_{q}"] = c["baseline"] + pred[f"lift_{q}"].to_numpy()
        c[f"views_{q}"] = np.expm1(c[f"log_views_{q}"]).round()
    c["forecast_source"] = pred["source"].to_numpy()
    # the market prices a creator on their usual views (recent typical views), not on
    # our forecast; the planner's edge is creators expected to beat their usual level
    c["usual_views"] = np.expm1(c["baseline"]).round()
    c["cost"] = rate_card(c["usual_views"], c["main_format"], cfg["rate_card"])
    c["price_source"] = "rate card (assumed)"
    if quotes is not None and len(quotes):
        q = quotes.set_index("creator")["cost"]
        has = c["creator"].isin(q.index)
        c.loc[has, "cost"] = c.loc[has, "creator"].map(q).astype(float)
        c.loc[has, "price_source"] = "quote"
    if audit is not None and len(audit):
        a = audit.set_index("anon_id")
        c["audit_review"] = c["creator"].map(a["review"]).fillna("not audited")
        c["audit_notes"] = c["creator"].map(a["notes"]).fillna("[]")
        c["kids_share"] = c["creator"].map(a["kids_share"])
        c["sponsored_share"] = c["creator"].map(a["sponsored_share"])
    else:
        c["audit_review"], c["audit_notes"] = "not audited", "[]"
    if outlook is not None and len(outlook):
        o = outlook[outlook["h"] == outlook["h"].max()].set_index("niche")
        c["trend_vs_niches_pct"] = c["niche"].map(o["vs_all_niches_pct"]) \
            if "vs_all_niches_pct" in o else np.nan
        c["trend_direction"] = c["niche"].map(o["direction"]).fillna("unknown")
    else:
        c["trend_vs_niches_pct"], c["trend_direction"] = np.nan, "unknown"
    if subscribers is not None and len(subscribers):
        c["subscribers"] = c["channel_id"].map(
            subscribers.set_index("channel_id")["subscriber_count"])
    c["tau"] = np.maximum((c["log_views_p90"] - c["log_views_p10"]) / (2 * Z90), 1e-3)
    return c
