"""Creator-level forecast: how a creator's posts over the next 30 days will do.

One row per (creator, anchor date T), every `step_days`. Features describe the
creator as a planner sees them at T: the point-in-time features of their last
post published BEFORE T (history 28+ days old, cadence from earlier posts), plus
a recent profile of the posts in the 90 days before T (format mix, length,
text score, how long since the last post). This is exactly what planning uses
(the newest post as of "today"). An earlier version took the features of the
first post at or after T, i.e. of a post inside the window being forecast,
which planning can never know; that inflated test scores and was fixed.

Target: median label (log views at 30 days) of the creator's labelled posts
published in [T, T + horizon), minus the baseline of the anchor post. Windows
are clipped at the end of their split, so no window reaches into an embargo gap
or the next split.

Cold-start creators (fewer than min_history earlier posts) get a niche prior:
the training distribution of window lifts in their niche.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sir.intel import conformal, gbm
from sir.intel.data import FeatureSet, feature_set, fit_categories, matrix, size_band
from sir.intel.ensemble import QuantileEnsemble, fit_ensemble
from sir.intel.evaluate import markdown_table
from sir.intel.metrics import grouped_spearman, score_model

DAY = pd.Timedelta(days=1)
CREATOR_VERSION = "creator_v1"
PROFILE_DAYS = 90
PROFILE_COLUMNS = ["days_since_last_post", "recent_posts_90d", "recent_short_share_90d",
                   "recent_duration_med_90d", "recent_text_pred_90d"]
# when the anchor post's views were read says nothing about the coming window
CREATOR_DROP = ["log_age_at_fetch"]


def _profile(pub: np.ndarray, short: np.ndarray, dur: np.ndarray, tp: np.ndarray | None,
             j: int, t: np.datetime64, days: int = PROFILE_DAYS) -> dict:
    """Recent profile from the posts [lo, j) published in the `days` before t.
    Uses publish times, format, length and the title-based text score only: all public
    the moment a post goes live, so nothing here depends on later view counts."""
    lo = int(np.searchsorted(pub, t - np.timedelta64(days, "D"), side="left"))
    sl = slice(lo, j)
    n = j - lo
    return {
        "days_since_last_post": float((t - pub[j - 1]) / np.timedelta64(1, "D")),
        "recent_posts_90d": float(n),
        "recent_short_share_90d": float(short[sl].mean()) if n else np.nan,
        "recent_duration_med_90d": float(np.nanmedian(dur[sl])) if n and np.isfinite(dur[sl]).any()
        else np.nan,
        "recent_text_pred_90d": float(np.nanmean(tp[sl])) if tp is not None and n
        and np.isfinite(tp[sl]).any() else np.nan,
    }


def _arrays(g: pd.DataFrame):
    pub = g["published_at"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(
        dtype="datetime64[ns]")
    short = (g["format_group"].astype(str) == "short").to_numpy(dtype=float)
    dur = pd.to_numeric(g.get("duration_log"), errors="coerce").to_numpy(dtype=float) \
        if "duration_log" in g else np.full(len(g), np.nan)
    tp = pd.to_numeric(g["text_pred"], errors="coerce").to_numpy(dtype=float) \
        if "text_pred" in g else None
    return pub, short, dur, tp


def profile_at(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Recent profile of every creator as of `now` (planning): indexed by channel_id."""
    t = np.datetime64(pd.Timestamp(now).tz_convert("UTC").tz_localize(None), "ns") \
        + np.timedelta64(1, "s")
    rows = {}
    for cid, g in df.sort_values("published_at").groupby("channel_id", sort=False):
        pub, short, dur, tp = _arrays(g)
        j = int(np.searchsorted(pub, t, side="left"))
        if j:
            rows[cid] = _profile(pub, short, dur, tp, j, t)
    return pd.DataFrame.from_dict(rows, orient="index", columns=PROFILE_COLUMNS)


def _split_of(t: pd.Timestamp, b: dict) -> tuple[str | None, pd.Timestamp | None]:
    if t < b["train_end"]:
        return "train", b["train_end"]
    if b["val_start"] <= t < b["val_end"]:
        return "val", b["val_end"]
    if t >= b["test_start"]:
        return "test", b["test_end"] + DAY
    return None, None


def creator_windows(df: pd.DataFrame, bounds: dict, horizon_days: int = 30,
                    step_days: int = 14, min_posts: int = 2) -> pd.DataFrame:
    b = {k: pd.Timestamp(v) for k, v in bounds.items()}
    h, step = horizon_days * DAY, step_days * DAY
    rows = []
    for _, g in df.sort_values("published_at").groupby("channel_id", sort=False):
        pub = g["published_at"]
        arr = _arrays(g)
        t = pub.iloc[0] + step          # the first anchor needs at least one earlier post
        while t <= pub.iloc[-1]:
            split, split_end = _split_of(t, b)
            if split is not None:
                end = min(t + h, split_end)
                win = g[(pub >= t) & (pub < end)]
                # measured labels only: growth-curve labels exist only in the newest
                # weeks and would make the test windows judge estimates, not counts
                measured = (win["label_source"] == "matured") if "label_source" in win \
                    else pd.Series(True, index=win.index)
                lab = win.loc[measured, "y_log_views"].dropna()
                tn = np.datetime64(t.tz_convert("UTC").tz_localize(None), "ns")
                j = int(np.searchsorted(arr[0], tn, side="left"))   # posts before T: [0, j)
                if len(win) and len(lab) >= min_posts and j > 0:
                    anchor = g.iloc[j - 1]
                    row = anchor.to_dict()
                    row.update(_profile(*arr, j, tn))
                    row.update(anchor_time=t, anchor_post_time=anchor["published_at"],
                               split=split, window_posts=len(win), window_labelled=len(lab),
                               c_lift=float(lab.median() - anchor["baseline"]))
                    rows.append(row)
            t += step
    w = pd.DataFrame(rows)
    if not w.empty:
        w = w[w["baseline"].notna() & (w["hist_n"] > 0)].reset_index(drop=True)
    return w


def creator_feature_sets(w: pd.DataFrame, spec: dict, drop=()) -> dict[str, FeatureSet]:
    """'anchor post' = the last post's point-in-time features; '+ recent profile' adds the
    90-day profile. Model selection decides which one training uses."""
    base = feature_set(w, spec, [*drop, *[c for c in CREATOR_DROP if c in w]])
    prof = [c for c in PROFILE_COLUMNS if c in w]
    return {"anchor post": base,
            "recent profile": FeatureSet([*base.numeric, *prof], base.categorical)}


def niche_prior(train_w: pd.DataFrame, quantiles) -> dict:
    out = {"__all__": train_w["c_lift"].quantile(quantiles).tolist()}
    for niche, g in train_w.groupby("niche"):
        if len(g) >= 20:
            out[niche] = g["c_lift"].quantile(quantiles).tolist()
    return out


def residual_icc(resid: pd.Series, groups: pd.Series, min_size: int = 2) -> float:
    """One-way ANOVA intraclass correlation of residuals within groups (0 if too few)."""
    d = pd.DataFrame({"r": resid.to_numpy(), "g": groups.to_numpy()}).dropna()
    sizes = d.groupby("g")["r"].transform("size")
    d = d[sizes >= min_size]
    if d["g"].nunique() < 5:
        return 0.0
    k = d.groupby("g").size()
    n0 = (len(d) - (k**2).sum() / len(d)) / (len(k) - 1)
    msb = (k * (d.groupby("g")["r"].mean() - d["r"].mean()) ** 2).sum() / (len(k) - 1)
    msw = d.groupby("g")["r"].var(ddof=1).mul(k - 1).sum() / (len(d) - len(k))
    icc = (msb - msw) / (msb + (n0 - 1) * msw) if msb + (n0 - 1) * msw > 0 else 0.0
    return float(np.clip(icc, 0.0, 0.9))


class CreatorModel:
    """Load the creator forecast and predict 30-day lift ranges for planning rows
    (one row per creator: the features of their newest post)."""

    def __init__(self, model_dir: Path):
        meta = json.loads((model_dir / "conformal.json").read_text())
        self.meta = meta
        self.fs = FeatureSet.from_json(json.loads((model_dir / "features.json").read_text()))
        self.ens = QuantileEnsemble.load(model_dir, meta["quantiles"])
        self.models = self.ens.lgbm[0]   # first LightGBM member (explanations, old callers)

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        rows["log_age_at_fetch"] = np.log1p(self.meta["horizon_days"])
        raw = self.ens.predict(matrix(rows, self.fs))
        lo, hi = conformal.apply_cqr(raw[:, 0], raw[:, -1], self.meta["offsets"])
        out = pd.DataFrame({"lift_p10": lo, "lift_p50": raw[:, 1], "lift_p90": hi,
                            "source": "creator_model"}, index=rows.index)
        cold = (rows["hist_n"] < self.meta["min_history"]).to_numpy()
        if cold.any():
            prior = self.meta["niche_prior"]
            q = np.array([prior.get(str(n), prior["__all__"]) for n in rows.loc[cold, "niche"]])
            out.loc[cold, ["lift_p10", "lift_p50", "lift_p90"]] = q
            out.loc[cold, "source"] = "niche_prior"
        return out


def creator_splits(df: pd.DataFrame, spec: dict, cfg: dict):
    ccfg = cfg["creator"]
    w = creator_windows(df, spec["split_boundaries"], ccfg["horizon_days"],
                        ccfg["step_days"], ccfg["min_posts"])
    min_hist = spec["config"]["history"]["min_history"]
    warm = w[w["hist_n"] >= min_hist]
    train, val, test = (warm[warm["split"] == s].sort_values("anchor_time")
                        for s in ("train", "val", "test"))
    if min(len(train), len(val), len(test)) < 20:
        raise ValueError(f"too few creator windows (train {len(train)}, val {len(val)}, "
                         f"test {len(test)})")
    cut = len(val) // 2
    es, cal = val.iloc[:cut], val.iloc[cut:]
    return w, train, es, cal, test, min_hist


def niche_week_groups(part: pd.DataFrame) -> np.ndarray:
    week = part["anchor_time"].dt.strftime("%G-%V")
    return (part["niche"].astype(str) + "|" + week).to_numpy()


def run_creator_training(df: pd.DataFrame, spec: dict, cfg: dict, out_dir: Path,
                         selection: dict | None = None) -> dict:
    from sir.intel.select import apply_selection

    qs = sorted(cfg["quantiles"])
    ccfg = cfg["creator"]
    w, train, es, cal, test, min_hist = creator_splits(df, spec, cfg)
    lcfg, ecfg, fname = apply_selection(selection, cfg["lgbm"])

    drop = cfg["features"].get("drop") or []
    sets = creator_feature_sets(w, spec, drop)
    fs = fit_categories(sets.get(fname) or sets["anchor post"], train)
    X_tr, X_es, X_cal, X_te = (matrix(p, fs) for p in (train, es, cal, test))
    ens = fit_ensemble(X_tr, train["c_lift"], X_es, es["c_lift"], qs, lcfg, ecfg)
    models = ens.lgbm[0]
    cal_raw = ens.predict(X_cal)
    offsets = conformal.fit_cqr(cal["c_lift"].to_numpy(), cal_raw[:, 0], cal_raw[:, -1],
                                cfg["nominal_coverage"])
    te_raw = ens.predict(X_te)
    lo, hi = conformal.apply_cqr(te_raw[:, 0], te_raw[:, -1], offsets)

    y = test["c_lift"].to_numpy()
    groups = niche_week_groups(test)
    spread = train["c_lift"].quantile([qs[0], qs[-1]]).to_numpy()
    preds = {"C1_lgbm_cqr": (lo, te_raw[:, 1], hi),
             "C0_recent_median": (np.full(len(y), spread[0]), np.zeros(len(y)),
                                  np.full(len(y), spread[1]))}
    overall = {m: score_model(y, p50, a, b, qs) for m, (a, p50, b) in preds.items()}
    # how strongly creators in the same niche and week move together (residual ICC):
    # the optimizer's copula uses it so a plan cannot hide risk by stacking one niche
    resid = pd.Series(y - te_raw[:, 1])
    icc = residual_icc(resid, pd.Series(groups))
    report = {
        "residual_icc_niche_week": icc,
        "model_version": CREATOR_VERSION, "trained_at": datetime.now(UTC).isoformat(),
        "windows": {"all": len(w), "cold_start": int((w["hist_n"] < min_hist).sum()),
                    "train": len(train), "early_stop": len(es), "calibration": len(cal),
                    "test": len(test)},
        "trees": ens.trees(),
        "ensemble": ens.info | {"features": fname or "anchor post",
                                "n_features": len(fs.columns),
                                "selection": (selection or {}).get("chosen")},
        "overall": overall,
        "within_niche_week_spearman": {
            "C1_lgbm_cqr": grouped_spearman(y, te_raw[:, 1], groups, min_size=3)},
        "by_size": {
            band: {m: {k: round(v, 4) for k, v in score_model(
                y[mask], p[1][mask], p[0][mask], p[2][mask], qs).items()
                if k in ("n", "mae", "coverage", "width")} for m, p in preds.items()}
            for band in ("<10k views", "10k-100k", ">100k")
            if (mask := (size_band(test["baseline"]) == band).to_numpy()).sum() >= 20
        },
        "conformal": offsets,
        "niche_prior": niche_prior(train, qs),
        "importance_p50": gbm.importance(models[0.5]) if 0.5 in models else [],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("lgbm_s*_q*.txt"):     # members of an earlier, larger ensemble
        old.unlink()
    (out_dir / "catboost.cbm").unlink(missing_ok=True)
    ens.save(out_dir)
    (out_dir / "features.json").write_text(json.dumps(fs.to_json(), indent=1))
    (out_dir / "conformal.json").write_text(json.dumps(
        {"offsets": offsets, "quantiles": qs, "horizon_days": ccfg["horizon_days"],
         "niche_prior": report["niche_prior"], "min_history": min_hist,
         "residual_icc": icc}, indent=1))
    pd.DataFrame({
        "channel_id": test["channel_id"].to_numpy(), "anon_id": test["anon_id"].to_numpy(),
        "niche": test["niche"].astype(str).to_numpy(),
        "anchor_time": test["anchor_time"].to_numpy(), "baseline": test["baseline"].to_numpy(),
        "format_group": test["format_group"].astype(str).to_numpy(),
        "window_posts": test["window_posts"].to_numpy(), "c_lift": y,
        "lift_p10": lo, "lift_p50": te_raw[:, 1], "lift_p90": hi,
    }).to_parquet(out_dir / "test_predictions.parquet", index=False)
    # validation (calibration half) forecasts: plan-calibrate chooses its post-noise setting
    # on these, so the test split is only used to report
    c_lo, c_hi = conformal.apply_cqr(cal_raw[:, 0], cal_raw[:, -1], offsets)
    pd.DataFrame({
        "channel_id": cal["channel_id"].to_numpy(), "anon_id": cal["anon_id"].to_numpy(),
        "niche": cal["niche"].astype(str).to_numpy(),
        "anchor_time": cal["anchor_time"].to_numpy(), "baseline": cal["baseline"].to_numpy(),
        "c_lift": cal["c_lift"].to_numpy(),
        "lift_p10": c_lo, "lift_p50": cal_raw[:, 1], "lift_p90": c_hi,
    }).to_parquet(out_dir / "val_predictions.parquet", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "metrics.md").write_text(markdown_table(report) + "\n")
    return report
