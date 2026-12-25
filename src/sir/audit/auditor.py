"""Campaign Auditor: per-creator review signals and content profiles.

Every signal compares a creator with similar channels (same niche, similar size) or
with their own past, using robust z-scores (median / MAD). Unusual numbers have many
innocent causes (a viral video, a giveaway, a change of format, a platform clean-up),
so the output is a ranked list of "worth a closer look before booking" notes, never a
claim of fraud. Creators are identified by pseudonym only.

Signals (each optional, from public counts only):
  low_engagement      likes per view well below similar channels
  high_engagement     likes per view far above similar channels
  comment_like_ratio  comments per like far from similar channels
  views_per_sub       typical views far below what the subscriber count suggests
  hit_dependence      a few videos carry most of the views
  late_view_jumps     old videos gaining views much faster than the growth curve allows
                      (needs repeated snapshots)
  subscriber_jumps    day-to-day subscriber change far outside the creator's own pattern
                      (needs channel snapshots)
An Isolation Forest over the same numbers gives a combined unusualness score.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sir.features.io import to_utc
from sir.features.text import video_text_features

log = logging.getLogger(__name__)

AUDIT_VERSION = "audit_v1"
SIGNALS = ["low_engagement", "high_engagement", "comment_like_ratio", "views_per_sub",
           "hit_dependence", "late_view_jumps", "subscriber_jumps"]
NOTES = {
    "low_engagement": "likes per view are well below similar channels",
    "high_engagement": "likes per view are far above similar channels",
    "comment_like_ratio": "comments per like differ strongly from similar channels",
    "views_per_sub": "typical views are low for the subscriber count",
    "hit_dependence": "a few videos carry most of the views",
    "late_view_jumps": "some older videos gained views much faster than usual for their age",
    "subscriber_jumps": "subscriber count changed unusually fast on some days",
}
SIZE_EDGES = [0, 1e4, 1e5, 1e6, np.inf]
SIZE_NAMES = ["<10k", "10k-100k", "100k-1M", ">1M"]


def robust_z(x: pd.Series, groups: pd.Series | None = None, min_n: int = 8,
             min_scale: float = 0.0) -> pd.Series:
    """(x - median) / max(1.4826 * MAD, min_scale) within groups; falls back to all rows
    for small groups. min_scale stops tiny differences from looking extreme when similar
    channels happen to be nearly identical. NaN stays NaN."""
    def z(s: pd.Series) -> pd.Series:
        med = s.median()
        mad = 1.4826 * (s - med).abs().median()
        if not np.isfinite(mad):
            mad = 0.0
        mad = max(mad, min_scale)
        if mad == 0:
            mad = s.std() if s.std() > 0 else 1.0
        return (s - med) / mad

    overall = z(x)
    if groups is None:
        return overall
    sizes = x.groupby(groups).transform("count")
    by_group = x.groupby(groups, group_keys=False).apply(z)
    return by_group.where(sizes >= min_n, overall)


def load_audit_tables(con: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    q = pd.read_sql_query
    channels = q("SELECT channel_id, anon_id, niche, subscriber_count, hidden_subscriber_count "
                 "FROM channels WHERE selected = 1", con)
    videos = q("""SELECT v.video_id, v.channel_id, v.published_at, v.title, v.description,
                         v.tags_json, v.duration_s, v.has_paid_placement, v.made_for_kids,
                         v.caption, v.definition, v.was_live,
                         v.category_id, v.view_count, v.like_count, v.comment_count,
                         v.stats_fetched_at
                  FROM videos v JOIN channels c ON c.channel_id = v.channel_id
                  WHERE c.selected = 1""", con)
    snaps = q("""SELECT s.video_id, s.captured_at, s.view_count FROM video_snapshots s
                 JOIN videos v ON v.video_id = s.video_id
                 JOIN channels c ON c.channel_id = v.channel_id
                 WHERE c.selected = 1 AND s.view_count IS NOT NULL""", con)
    chsnaps = q("""SELECT s.channel_id, s.captured_date, s.subscriber_count
                   FROM channel_snapshots s JOIN channels c ON c.channel_id = s.channel_id
                   WHERE c.selected = 1""", con)
    for col in ("published_at", "stats_fetched_at"):
        videos[col] = to_utc(videos[col])
    snaps["captured_at"] = to_utc(snaps["captured_at"])
    return {"channels": channels, "videos": videos, "snapshots": snaps,
            "channel_snapshots": chsnaps}


def _late_jumps(snaps: pd.DataFrame, videos: pd.DataFrame, min_age_days: float,
                max_daily_growth: float) -> pd.DataFrame:
    """Per creator: share of snapshot intervals on videos older than min_age_days where
    log views grew faster than max_daily_growth per day."""
    if snaps.empty:
        return pd.DataFrame(columns=["channel_id", "late_jump_share", "late_intervals"])
    s = snaps.merge(videos[["video_id", "channel_id", "published_at"]], on="video_id")
    s = s.sort_values(["video_id", "captured_at"])
    s["lv"] = np.log1p(s["view_count"].astype(float))
    s["age"] = (s["captured_at"] - s["published_at"]).dt.total_seconds() / 86400
    g = s.groupby("video_id")
    s["dlv"] = g["lv"].diff()
    s["dt"] = g["age"].diff()
    iv = s[(s["dt"] > 0.1) & (s["age"] - s["dt"] >= min_age_days)].copy()
    iv["jump"] = (iv["dlv"] / iv["dt"]) > max_daily_growth
    out = iv.groupby("channel_id").agg(late_jump_share=("jump", "mean"),
                                       late_intervals=("jump", "size")).reset_index()
    return out


def _sub_jumps(chsnaps: pd.DataFrame, min_days: int) -> pd.DataFrame:
    if chsnaps.empty:
        return pd.DataFrame(columns=["channel_id", "sub_jump_z", "sub_days"])
    c = chsnaps.dropna(subset=["subscriber_count"]).copy()
    c["date"] = pd.to_datetime(c["captured_date"])
    c = c.sort_values(["channel_id", "date"])
    c["lsub"] = np.log1p(c["subscriber_count"].astype(float))
    g = c.groupby("channel_id")
    c["rate"] = g["lsub"].diff() / g["date"].diff().dt.days
    rows = []
    for cid, x in c.dropna(subset=["rate"]).groupby("channel_id"):
        r = x["rate"]
        if len(r) < min_days:
            continue
        med = r.median()
        mad = 1.4826 * (r - med).abs().median()
        scale = max(mad, 1e-4)  # subscriber counts are rounded; avoid dividing by ~0
        rows.append({"channel_id": cid, "sub_jump_z": float(((r - med) / scale).max()),
                     "sub_days": len(r)})
    return pd.DataFrame(rows, columns=["channel_id", "sub_jump_z", "sub_days"])


def creator_signals(t: dict[str, pd.DataFrame], cfg: dict) -> pd.DataFrame:
    v = t["videos"].copy()
    fetched_age = (v["stats_fetched_at"] - v["published_at"]).dt.total_seconds() / 86400
    v = v[(fetched_age >= cfg["min_video_age_days"]) & (v["view_count"] > 0)]
    views = v["view_count"].astype(float)
    v["lv"] = np.log1p(views)
    v["like_rate"] = v["like_count"].astype(float) / views
    v["comment_like"] = (v["comment_count"].astype(float) + 1) / (v["like_count"].astype(float) + 1)

    g = v.groupby("channel_id")

    def top_share(s: pd.Series) -> float:
        s = np.sort(s.to_numpy(float))[::-1]
        k = max(1, int(np.ceil(0.1 * len(s))))
        return float(s[:k].sum() / s.sum()) if s.sum() > 0 else np.nan

    c = pd.DataFrame({
        "videos": g.size(),
        "median_log_views": g["lv"].median(),
        "log_like_rate": np.log(g["like_rate"].median().clip(lower=1e-5)),
        "log_comment_like": np.log(g["comment_like"].median()),
        "top10pct_view_share": g["view_count"].apply(top_share),
    }).reset_index()
    c = c[c["videos"] >= cfg["min_videos"]]
    c = c.merge(t["channels"], on="channel_id", how="left")
    subs = c["subscriber_count"].astype(float).where(c["hidden_subscriber_count"].fillna(0) == 0)
    c["log_views_per_sub"] = c["median_log_views"] - np.log1p(subs)
    c["size_band"] = pd.cut(np.expm1(c["median_log_views"]), SIZE_EDGES, labels=SIZE_NAMES,
                            right=False).astype(str)
    peers = c["niche"].astype(str) + "|" + c["size_band"]
    ms = cfg.get("min_scale_log", 0.15)  # log-ratio scale floor (~16%)
    c["z_like_rate"] = robust_z(c["log_like_rate"], peers, min_scale=ms)
    c["z_comment_like"] = robust_z(c["log_comment_like"], peers, min_scale=ms)
    c["z_views_per_sub"] = robust_z(c["log_views_per_sub"], c["niche"], min_scale=ms)
    c["z_hit_dependence"] = robust_z(c["top10pct_view_share"], c["niche"], min_scale=0.03)

    late = _late_jumps(t["snapshots"], v, cfg["late_min_age_days"], cfg["late_max_daily_growth"])
    subj = _sub_jumps(t["channel_snapshots"], cfg["min_sub_days"])
    c = c.merge(late, on="channel_id", how="left").merge(subj, on="channel_id", how="left")
    for col in ("late_jump_share", "late_intervals", "sub_jump_z", "sub_days"):
        c[col] = pd.to_numeric(c[col], errors="coerce")
    late_ok = c["late_intervals"].fillna(0) >= cfg["min_late_intervals"]

    zc = cfg["z_threshold"]
    c["low_engagement"] = c["z_like_rate"] <= -zc
    c["high_engagement"] = c["z_like_rate"] >= zc
    c["comment_like_ratio"] = c["z_comment_like"].abs() >= zc
    c["views_per_sub"] = c["z_views_per_sub"] <= -zc
    c["hit_dependence"] = c["z_hit_dependence"] >= zc
    c["late_view_jumps"] = late_ok & (c["late_jump_share"] >= cfg["late_share_threshold"])
    c["subscriber_jumps"] = c["sub_jump_z"].fillna(0) >= cfg["sub_jump_z"]
    return c


def isolation_score(c: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Percentile (0-1) of an Isolation Forest unusualness score over the z-scores."""
    from sklearn.ensemble import IsolationForest

    cols = ["z_like_rate", "z_comment_like", "z_views_per_sub", "z_hit_dependence"]
    X = c[cols].fillna(0).clip(-10, 10).to_numpy()
    if len(X) < 20:
        return pd.Series(np.nan, index=c.index)
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(X)
    raw = -iso.score_samples(X)
    return pd.Series(raw, index=c.index).rank(pct=True)


def content_profile(videos: pd.DataFrame, content: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per creator: format mix, content types, disclosed sponsorships, kids content.
    `content` (from the content classifier) replaces the title-keyword content type."""
    v = videos.copy()
    text = video_text_features(v)
    if content is not None:
        m = v[["video_id"]].merge(content[["video_id", "content_type"]], on="video_id",
                                  how="left")
        text["content_type"] = m["content_type"].fillna(text["content_type"]).to_numpy()
    v = pd.concat([v[["channel_id"]], text[["is_short", "content_type", "sponsored",
                                             "sponsored_api", "affiliate", "made_for_kids"]]],
                  axis=1)
    g = v.groupby("channel_id")
    prof = pd.DataFrame({
        "shorts_share": g["is_short"].mean(),
        "sponsored_share": g["sponsored"].mean(),
        "disclosed_via_youtube_share": g["sponsored_api"].mean(),
        "affiliate_share": g["affiliate"].mean(),
        "kids_share": g["made_for_kids"].mean(),
    })
    mix = pd.crosstab(v["channel_id"], v["content_type"], normalize="index")
    prof["top_content_types"] = mix.apply(
        lambda r: {k: round(float(x), 2) for k, x in r.nlargest(3).items() if x > 0}, axis=1)
    known = mix.drop(columns=["other"], errors="ignore")
    # main type ignores "other" unless the creator has nothing else
    prof["main_content_type"] = known.idxmax(axis=1).where(known.max(axis=1) > 0, "other") \
        if len(known.columns) else "other"
    prof["main_content_share"] = known.max(axis=1).round(2) if len(known.columns) else 0.0
    return prof.reset_index()


def run_audit(t: dict[str, pd.DataFrame], cfg: dict, out_dir: Path,
              content: pd.DataFrame | None = None) -> dict:
    c = creator_signals(t, cfg)
    c["unusualness_pct"] = isolation_score(c)
    c["n_signals"] = c[SIGNALS].sum(axis=1).astype(int)
    c["notes"] = c[SIGNALS].apply(lambda r: [NOTES[s] for s in SIGNALS if r[s]], axis=1)
    c["review"] = np.select(
        [c["n_signals"] >= 2, (c["n_signals"] == 1) | (c["unusualness_pct"] >= 0.97)],
        ["closer look advised", "minor note"], "no notes")
    prof = content_profile(t["videos"], content)
    c = c.merge(prof, on="channel_id", how="left")
    keep = ["anon_id", "niche", "size_band", "videos", "review", "n_signals", "notes",
            "unusualness_pct", "z_like_rate", "z_comment_like", "z_views_per_sub",
            "z_hit_dependence", "late_jump_share", "late_intervals", "sub_jump_z",
            *SIGNALS, "shorts_share", "sponsored_share", "disclosed_via_youtube_share",
            "affiliate_share", "kids_share", "main_content_type", "main_content_share", "top_content_types"]
    out = c[keep].sort_values(["n_signals", "unusualness_pct"], ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.assign(notes=out["notes"].map(json.dumps),
               top_content_types=out["top_content_types"].map(json.dumps)) \
        .to_parquet(out_dir / "creator_audit.parquet", index=False)
    report = {
        "model_version": AUDIT_VERSION, "run_at": datetime.now(UTC).isoformat(),
        "creators": len(out),
        "review": out["review"].value_counts().to_dict(),
        "content_source": "content classifier" if content is not None else "title keywords",
        "main_content_types": out["main_content_type"].value_counts().to_dict(),
        "signal_counts": {s: int(out[s].sum()) for s in SIGNALS},
        "signal_coverage": {
            "late_view_jumps": int((out["late_intervals"].fillna(0)
                                    >= cfg["min_late_intervals"]).sum()),
            "subscriber_jumps": int(out["sub_jump_z"].notna().sum())},
        "wording": "Signals are reasons to look closer, not evidence of wrongdoing.",
        "examples": out.head(5)[["anon_id", "niche", "review", "notes"]]
        .to_dict(orient="records"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    return report
