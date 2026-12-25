"""Trend Scout: forecast how public interest in each niche moves over the next weeks.

Signal: weekly Wikipedia pageviews of each niche's articles (configs/trend_topics.yaml).
Target: change in the niche interest index from week t to week t+h (h = 1..4), where
the change is averaged over articles in log space, so big articles do not dominate and
per-article levels cancel out.

Model: one global LightGBM quantile model over niches and horizons, with recent
momentum, last year's change over the same weeks (seasonality) and week of year.
Ranges are calibrated with conformal offsets per horizon on held-out weeks.
Evaluated with a time split against a random walk (no change) and a seasonal naive
forecast (last year's change), and checked against how creators in the niche did.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from sir.intel import conformal, gbm
from sir.intel.metrics import interval_metrics, point_metrics

log = logging.getLogger(__name__)

TREND_VERSION = "trend_v1"
LAGS = (1, 2, 4, 8, 13, 26)
FEATURES = [*(f"mom_{k}" for k in LAGS), "yoy", "season_h", "season_next", "vol_8",
            "level_52", "woy_sin", "woy_cos", "h", "n_articles"]


def weekly_articles(wiki: pd.DataFrame, min_days: int = 5) -> pd.DataFrame:
    """Mean log pageviews per article and complete ISO week (Monday start).
    Returns a frame indexed by week with a column per (niche, article)."""
    w = wiki.assign(lv=np.log1p(wiki["views"].astype(float)),
                    date=pd.to_datetime(wiki["date"]))
    w["week"] = w["date"].dt.to_period("W-SUN").dt.start_time
    g = w.groupby(["niche", "article", "week"])["lv"].agg(["mean", "size"])
    g = g[g["size"] >= min_days]["mean"]
    piv = g.unstack(["niche", "article"]).sort_index()
    full = pd.date_range(piv.index.min(), piv.index.max(), freq="7D")
    return piv.reindex(full)


def _change(piv: pd.DataFrame, a: int, b: int) -> pd.DataFrame:
    """Per niche: mean over articles of lv[t+b] - lv[t+a] (shifts relative to week t)."""
    d = piv.shift(-b) - piv.shift(-a)
    return d.T.groupby(level="niche").mean().T


def trend_frame(piv: pd.DataFrame, horizons=(1, 2, 3, 4)) -> pd.DataFrame:
    """One row per (niche, week t, horizon h): features known at the end of week t and
    the target change from t to t+h (NaN where t+h is in the future)."""
    feats = {f"mom_{k}": _change(piv, -k, 0) for k in LAGS}
    feats["yoy"] = _change(piv, -52, 0)
    feats["vol_8"] = (piv - piv.shift(1)).T.groupby(level="niche").mean().T \
        .rolling(8, min_periods=4).std()
    feats["level_52"] = (piv - piv.rolling(52, min_periods=26).mean()) \
        .T.groupby(level="niche").mean().T
    feats["n_articles"] = piv.notna().T.groupby(level="niche").sum().T
    rows = []
    for h in horizons:
        parts = {k: v.stack() for k, v in feats.items()}
        parts["season_h"] = _change(piv, -52, -52 + h).stack()
        parts["season_next"] = _change(piv, -52 + h, -52 + h + 4).stack()
        parts["y"] = _change(piv, 0, h).stack(future_stack=True)
        f = pd.DataFrame(parts)
        f.index.names = ["week", "niche"]
        f["h"] = h
        rows.append(f.reset_index())
    df = pd.concat(rows, ignore_index=True)
    woy = df["week"].dt.isocalendar().week.astype(float)
    df["woy_sin"], df["woy_cos"] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)
    df = df[df["n_articles"] > 0].copy()
    df["niche"] = df["niche"].astype("category")
    return df.sort_values(["week", "niche", "h"]).reset_index(drop=True)


def time_split(df: pd.DataFrame, test_weeks: int, cal_weeks: int, max_h: int) -> pd.Series:
    """train | gap | calibration | gap | test by week t; the gap of max_h weeks keeps a
    target window (t..t+h) from overlapping the next part."""
    weeks = np.sort(df.loc[df["y"].notna(), "week"].unique())
    if len(weeks) < test_weeks + cal_weeks + 2 * max_h + 30:
        raise ValueError(f"only {len(weeks)} weeks of trend data")
    t_test = weeks[-test_weeks]
    t_cal = weeks[-test_weeks - max_h - cal_weeks]
    split = pd.Series("train", index=df.index)
    split[df["week"] >= weeks[-test_weeks - 2 * max_h - cal_weeks]] = "gap"
    split[(df["week"] >= t_cal) & (df["week"] < weeks[-test_weeks - max_h])] = "cal"
    split[(df["week"] >= weeks[-test_weeks - max_h]) & (df["week"] < t_test)] = "gap"
    split[df["week"] >= t_test] = "test"
    split[df["y"].isna()] = "future"
    return split


def _matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[["niche", *FEATURES]]


def niche_lift_check(dataset: pd.DataFrame, pred: pd.DataFrame, h: int = 4) -> dict:
    """Does forecast interest change line up with how creators in the niche did in the
    same weeks? Spearman of the forecast change (t -> t+h) against the change in the
    niche's median creator lift (posts in weeks t+1..t+h vs t-h+1..t)."""
    d = dataset[dataset["label_source"] == "matured"] if "label_source" in dataset \
        else dataset
    d = d[d["y_lift"].notna()]
    if d.empty:
        return {"n": 0}
    wk = d["published_at"].dt.tz_convert(None).dt.to_period("W-SUN").dt.start_time
    lift = d.groupby([d["niche"], wk])["y_lift"].median().unstack("niche").sort_index()
    lift = lift.reindex(pd.date_range(lift.index.min(), lift.index.max(), freq="7D"))
    after = lift.rolling(h, min_periods=1).mean().shift(-h)
    before = lift.rolling(h, min_periods=1).mean()
    delta = (after - before).stack().rename("lift_change")
    delta.index.names = ["week", "niche"]
    p = pred[pred["h"] == h].set_index(["week", "niche"])["p50"]
    p.index = p.index.set_levels(p.index.levels[1].astype(str), level=1)
    j = pd.concat([p, delta], axis=1, join="inner").dropna()
    if len(j) < 20:
        return {"n": len(j)}
    return {"n": len(j), "h": h,
            "spearman": round(float(j["p50"].rank().corr(j["lift_change"].rank())), 4)}


def run_trend_scout(wiki: pd.DataFrame, cfg: dict, lcfg: dict, out_dir: Path,
                    dataset: pd.DataFrame | None = None) -> dict:
    horizons = tuple(cfg["horizons"])
    piv = weekly_articles(wiki, cfg["min_days_per_week"])
    df = trend_frame(piv, horizons)
    df["split"] = time_split(df, cfg["test_weeks"], cfg["cal_weeks"], max(horizons))
    tr, cal, te = (df[df["split"] == s] for s in ("train", "cal", "test"))
    log.info("trend rows: train %d, calibration %d, test %d (%d niches, %d weeks)",
             len(tr), len(cal), len(te), df["niche"].nunique(), df["week"].nunique())
    # early stopping on the last 20% of training weeks
    cut = tr["week"].quantile(0.8)
    fit, es = tr[tr["week"] < cut], tr[tr["week"] >= cut]
    p = dict(lcfg) | {"min_data_in_leaf": cfg["min_data_in_leaf"],
                      "num_leaves": cfg["num_leaves"]}
    qs = (0.1, 0.5, 0.9)
    models = {a: gbm.train_quantile(_matrix(fit), fit["y"], _matrix(es), es["y"], a, p)
              for a in qs}
    offsets = {}
    for h in horizons:
        c = cal[cal["h"] == h]
        raw = gbm.predict_quantiles(models, _matrix(c))
        offsets[h] = conformal.fit_cqr(c["y"].to_numpy(), raw[:, 0], raw[:, 2],
                                       cfg["nominal_coverage"])

    def predict(part: pd.DataFrame) -> pd.DataFrame:
        raw = gbm.predict_quantiles(models, _matrix(part))
        out = part[["week", "niche", "h", "y", "season_h"]].copy()
        out["p10"], out["p50"], out["p90"] = raw[:, 0], raw[:, 1], raw[:, 2]
        for h in horizons:
            m = (out["h"] == h).to_numpy()
            if m.any():
                out.loc[m, "p10"], out.loc[m, "p90"] = conformal.apply_cqr(
                    raw[m, 0], raw[m, 2], offsets[h])
        return out

    pt = predict(te)
    metrics = {}
    for h in horizons:
        x = pt[pt["h"] == h]
        y = x["y"].to_numpy()
        seas = x["season_h"].fillna(0).to_numpy()
        metrics[str(h)] = {
            "n": len(x),
            "T1_lgbm_cqr": point_metrics(y, x["p50"].to_numpy())
            | interval_metrics(y, x["p10"].to_numpy(), x["p90"].to_numpy()),
            "T0_random_walk": point_metrics(y, np.zeros(len(y))),
            "T0b_seasonal_naive": point_metrics(y, seas),
            "direction_accuracy": float(np.mean(np.sign(x["p50"]) == np.sign(y))),
        }
    # outlook from the newest complete week
    last = df["week"].max()
    outlook = predict(df[df["week"] == last])
    outlook = outlook.assign(**{f"{q}_pct": np.round(100 * np.expm1(outlook[q]), 1)
                                for q in ("p10", "p50", "p90")})
    outlook["direction"] = np.select([outlook["p10"] > 0, outlook["p90"] < 0],
                                     ["rising", "falling"], "no clear change")
    # Wikipedia traffic as a whole moves with the calendar (holidays, exams); the part
    # that matters for choosing a niche is the change relative to all niches.
    common = outlook.groupby("h")["p50"].transform("median")
    outlook["vs_all_niches_pct"] = np.round(100 * np.expm1(outlook["p50"] - common), 1)
    report = {
        "model_version": TREND_VERSION, "trained_at": datetime.now(UTC).isoformat(),
        "weeks": [str(df["week"].min().date()), str(last.date())],
        "niches": int(df["niche"].nunique()),
        "rows": {"train": len(tr), "calibration": len(cal), "test": len(te)},
        "test_weeks_from": str(te["week"].min().date()) if len(te) else None,
        "trees": {str(a): m.best_iteration for a, m in models.items()},
        "by_horizon": metrics,
        "creator_lift_check": niche_lift_check(dataset, pt) if dataset is not None else None,
        "conformal": {str(h): o for h, o in offsets.items()},
        "note": ("Wikipedia interest is a public proxy for demand, not campaign results; "
                 "the creator_lift_check shows how far it relates to creator views."),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for a, m in models.items():
        m.save_model(str(out_dir / f"quantile_{a:.2f}.txt"), num_iteration=m.best_iteration)
    pt.to_parquet(out_dir / "test_predictions.parquet", index=False)
    cols = ["niche", "h", "p10_pct", "p50_pct", "p90_pct", "direction", "vs_all_niches_pct"]
    outlook[["week", *cols]].assign(niche=outlook["niche"].astype(str)) \
        .to_parquet(out_dir / "outlook.parquet", index=False)
    report["outlook_4w"] = (outlook[outlook["h"] == max(horizons)][cols]
                            .sort_values("vs_all_niches_pct", ascending=False)
                            .assign(niche=lambda x: x["niche"].astype(str))
                            .to_dict(orient="records"))
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    return report
