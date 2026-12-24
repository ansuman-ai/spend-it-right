"""Build the modelling dataset (v1) from the warehouse.

One row per video. Every feature is known when the video goes live (see
FEATURE_SPEC), labels are kept separately, and each row is assigned to a
time-based split. Output: data/features/dataset_v1.parquet + spec + report.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sir.features.growth import curve_coverage, fit_growth_curve
from sir.features.history import CADENCE_COLUMNS, HISTORY_COLUMNS, history_features
from sir.features.io import Tables
from sir.features.labels import primary_labels, views_at_age
from sir.features.splits import assign_split
from sir.features.text import SCRIPTS, video_text_features
from sir.features.trend import WINDOWS, trend_features

log = logging.getLogger(__name__)

DATASET_VERSION = "v1"

TEXT_NUMERIC = [
    "is_short", "sponsored", "sponsored_api", "sponsored_text", "affiliate", "duration_log",
    "title_len", "title_words", "title_has_digit", "title_question", "title_exclaim",
    "title_caps_ratio", "title_emoji", "title_hashtags", "desc_len_log", "desc_links", "tags_n",
    *[f"script_{s}" for s in SCRIPTS], "caption", "hd", "made_for_kids", "was_live",
]
TIME_NUMERIC = ["hour_ist", "weekday", "month", "channel_age_days"]

FEATURE_SPEC = {
    "numeric": [*HISTORY_COLUMNS, *CADENCE_COLUMNS, *TEXT_NUMERIC, *TIME_NUMERIC, *WINDOWS],
    "categorical": ["niche", "content_type", "format_group", "dominant_script", "category_id",
                    "language_hint"],
    # Not a property of the post: when its views were read. Set to the planning
    # horizon at prediction time.
    "measurement": ["log_age_at_fetch"],
    "target": "y_lift",
    "baseline": "baseline",
    "exact_age_targets": [],  # filled from config
}

KEY_COLUMNS = ["video_id", "channel_id", "anon_id", "niche", "published_at", "stats_fetched_at",
               "title", "tags_json", "view_count"]


def build_dataset(tables: Tables, cfg: dict) -> tuple[pd.DataFrame, dict]:
    v = tables.videos.copy()
    v = v[v["published_at"].notna()].reset_index(drop=True)
    views = v["view_count"].astype(float)
    v["log_views"] = np.log1p(views)
    pos_views = views.where(views > 0)
    v["like_rate"] = v["like_count"].astype(float) / pos_views
    v["comment_rate"] = v["comment_count"].astype(float) / pos_views

    log.info("text features for %d videos", len(v))
    text = video_text_features(v, cfg["shorts"]["max_duration_s"],
                               cfg["shorts"]["always_short_below_s"])
    v = pd.concat([v, text], axis=1)

    log.info("point-in-time history features for %d creators", v["channel_id"].nunique())
    hist = history_features(v, cfg["history"])

    local = v["published_at"].dt.tz_convert("Asia/Kolkata")
    timef = pd.DataFrame(index=v.index)
    timef["hour_ist"] = local.dt.hour
    timef["weekday"] = local.dt.day_of_week
    timef["month"] = local.dt.month
    timef["channel_age_days"] = (
        (v["published_at"] - v["channel_published_at"]).dt.total_seconds() / 86400
    )

    trend = trend_features(v, tables.wiki)
    tcfg = cfg["target"]
    curve, label_mode = None, "matured"
    if tcfg.get("mode") == "age_adjusted":
        enough = hist["hist_n"] >= cfg["history"]["min_history"]
        rel = (v["log_views"] - hist["hist_median"]).where(enough)
        fitted = fit_growth_curve(tables.snapshots, v, rel, tcfg.get("growth_min_n", 30))
        cov = curve_coverage(fitted, tcfg["max_age_days"])
        if cov >= tcfg.get("min_curve_coverage", 0.6):
            curve, label_mode = fitted, "age_adjusted"
        else:
            log.warning("growth curve covers only %.0f%% of ages; using matured labels",
                        cov * 100)
    labels = primary_labels(v, hist["hist_median"], tcfg, curve)

    df = pd.concat(
        [v[KEY_COLUMNS + ["content_type", "format_group", "dominant_script", "category_id",
                          "language_hint"]],
         text[TEXT_NUMERIC], hist, timef, trend, labels],
        axis=1,
    )

    # exact-age labels from snapshots
    published = v.set_index("video_id")["published_at"]
    exact_cols = []
    for age in cfg["target"]["exact_ages_days"]:
        col = f"y_log_views_d{age}"
        df[col] = df["video_id"].map(views_at_age(tables.snapshots, published, age))
        df[f"y_lift_d{age}"] = df[col] - df["baseline"]
        exact_cols.append(f"y_lift_d{age}")

    min_hist = cfg["history"]["min_history"]
    df["eligible"] = df["y_lift"].notna() & (df["hist_n"] >= min_hist)
    # boundaries from measured (matured) labels only, so the test split is judged on real
    # view counts; growth-curve labels in the test period are kept as 'test_recent'
    df["split"], bounds = assign_split(
        df["published_at"], df["eligible"], cfg["split"]["fractions"],
        cfg["split"]["embargo_days"], bound_on=df["label_source"] == "matured",
    )

    spec = {**FEATURE_SPEC, "exact_age_targets": exact_cols, "config": cfg,
            "label_mode": label_mode,
            "growth_curve": (curve or fitted).to_json() if tcfg.get("mode") == "age_adjusted"
            else None,
            "split_boundaries": bounds, "version": DATASET_VERSION}
    return df, spec


def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df[["video_id", "view_count"]], index=False).values)
    return h.hexdigest()[:16]


def dataset_report(df: pd.DataFrame, spec: dict) -> dict:
    el = df[df["eligible"]]

    def desc(s: pd.Series) -> dict:
        s = s.dropna()
        if s.empty:
            return {"n": 0}
        q = s.quantile([0.1, 0.5, 0.9]).round(3).tolist()
        return {"n": int(s.size), "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3), "p10": q[0], "p50": q[1], "p90": q[2]}

    return {
        "version": spec["version"],
        "rows": len(df),
        "creators": int(df["channel_id"].nunique()),
        "eligible_rows": len(el),
        "split_counts": df["split"].value_counts().to_dict(),
        "split_boundaries": spec["split_boundaries"],
        "published_range": [str(df["published_at"].min()), str(df["published_at"].max())],
        "target_y_lift": desc(el["y_lift"]),
        "baseline": desc(el["baseline"]),
        "exact_age_labels": {c: int(df[c].notna().sum()) for c in spec["exact_age_targets"]},
        "label_mode": spec.get("label_mode"),
        "label_source": el["label_source"].value_counts().to_dict(),
        "growth_curve_sources": (
            {f: pd.Series(s).value_counts().to_dict()
             for f, s in spec["growth_curve"]["sources"].items()}
            if spec.get("growth_curve") else None),
        "sponsored_share": round(float(df["sponsored"].mean()), 4),
        "sponsored_api_share": round(float(df["sponsored_api"].mean()), 4),
        "shorts_share": round(float(df["is_short"].mean()), 4),
        "content_types": df["content_type"].value_counts().head(15).to_dict(),
        "cold_start_rows": int((df["hist_n"] < spec["config"]["history"]["min_history"]).sum()),
        "trend_coverage": round(float(df["trend_short"].notna().mean()), 4),
        "by_niche": el.groupby("niche").size().to_dict(),
        "missing_share": {
            c: round(float(el[c].isna().mean()), 4)
            for c in spec["numeric"] if c in el and el[c].isna().any()
        },
    }


def save_dataset(df: pd.DataFrame, spec: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"dataset_{DATASET_VERSION}.parquet"
    df.to_parquet(path, index=False)
    report = dataset_report(df, spec)
    meta = {**spec, "fingerprint": fingerprint(df), "built_at": datetime.now(UTC).isoformat(),
            "path": str(path)}
    (out_dir / f"spec_{DATASET_VERSION}.json").write_text(json.dumps(meta, indent=2, default=str))
    (out_dir / f"report_{DATASET_VERSION}.json").write_text(json.dumps(report, indent=2,
                                                                       default=str))
    return report
