"""Train Influencer Intel v1 and evaluate it against the baselines on the test split."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from sir.intel import baselines, conformal, gbm
from sir.intel.data import (
    TARGET,
    FeatureSet,
    feature_set,
    fit_categories,
    matrix,
    model_rows,
    size_band,
)
from sir.intel.ensemble import QuantileEnsemble, fit_ensemble
from sir.intel.evaluate import evaluate_frame, markdown_table

log = logging.getLogger(__name__)

MODEL_VERSION = "intel_v1"


def _cal_group(part: pd.DataFrame, ccfg: dict) -> pd.Series:
    g = part[ccfg["group_by"]].astype(str) if ccfg.get("group_by") else pd.Series(
        "all", index=part.index)
    if ccfg.get("extra_group") == "size_band":
        g = g + "|" + size_band(part["baseline"])
    return g


def split_validation(val: pd.DataFrame, es_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    val = val.sort_values("published_at")
    cut = int(len(val) * es_fraction)
    if cut < 20 or len(val) - cut < 20:
        raise ValueError(f"validation split too small ({len(val)} rows) for early stopping "
                         "and calibration")
    return val.iloc[:cut], val.iloc[cut:]


def post_splits(df: pd.DataFrame, cfg: dict):
    train, val, test = (model_rows(df, s).copy() for s in ("train", "val", "test"))
    recent = model_rows(df, "test_recent").copy()
    es, cal = split_validation(val, cfg["calibration"]["es_fraction"])
    return train, es.copy(), cal.copy(), test, recent


def run_training(df: pd.DataFrame, spec: dict, cfg: dict, out_dir: Path,
                 fingerprint: str = "", selection: dict | None = None) -> dict:
    from sir.intel.select import apply_selection

    qs = sorted(cfg["quantiles"])
    ccfg = cfg["calibration"]
    lcfg, ecfg, _ = apply_selection(selection, cfg["lgbm"])
    train, es, cal, test, recent = post_splits(df, cfg)
    log.info("rows: train %d, early-stop %d, calibration %d, test %d",
             len(train), len(es), len(cal), len(test))

    drop = cfg["features"].get("drop") or []
    fs = fit_categories(feature_set(df, spec, drop), train)
    X_tr, X_es, X_cal = (matrix(p, fs) for p in (train, es, cal))
    y_tr, y_es = train[TARGET], es[TARGET]

    def weights(part):
        return part["label_weight"].to_numpy() if "label_weight" in part else None

    ens = fit_ensemble(X_tr, y_tr, X_es, y_es, qs, lcfg, ecfg, weights(train), weights(es))
    models = ens.lgbm[0]
    log.info("ensemble: %s", ens.info)

    gcol = ccfg.get("group_by")
    for part in (cal, test, recent):
        part["cal_group"] = _cal_group(part, ccfg)
    gcol = "cal_group" if gcol else None
    cal_raw = ens.predict(X_cal)
    offsets = conformal.fit_cqr(cal[TARGET].to_numpy(), cal_raw[:, 0], cal_raw[:, -1],
                                cfg["nominal_coverage"],
                                cal[gcol] if gcol else None, ccfg["min_group_size"])
    rcfg = cfg["ranker"]
    g_tr, g_es = (gbm.rank_groups(p, rcfg["group"]) for p in (train, es))
    ranker = gbm.train_ranker(X_tr, y_tr, g_tr, X_es, y_es, g_es, lcfg, rcfg)

    def predict_frame(part: pd.DataFrame) -> pd.DataFrame:
        X = matrix(part, fs)
        raw = ens.predict(X)
        lo, hi = conformal.apply_cqr(raw[:, 0], raw[:, -1], offsets,
                                     part[gcol] if gcol else None)
        f = pd.DataFrame({
            "video_id": part["video_id"].to_numpy(), "anon_id": part["anon_id"].to_numpy(),
            "niche": part["niche"].to_numpy(), "published_at": part["published_at"].to_numpy(),
            "format_group": part["format_group"].to_numpy(),
            "size_band": size_band(part["baseline"]).to_numpy(),
            "rank_group": gbm.rank_groups(part, rcfg["group"]).to_numpy(),
            "baseline": part["baseline"].to_numpy(), "y": part[TARGET].to_numpy(),
            "label_source": (part["label_source"] if "label_source" in part
                             else pd.Series("matured", index=part.index)).to_numpy(),
        })
        for name, arr in (("M1_lgbm_raw", raw),
                          ("M2_lgbm_cqr", np.column_stack([lo, raw[:, 1], hi]))):
            for i, q in enumerate(("p10", "p50", "p90")):
                f[f"{name}_{q}"] = arr[:, i]
        for name, fn in baselines.BASELINES.items():
            arr = fn(part, y_tr, qs)
            for i, q in enumerate(("p10", "p50", "p90")):
                f[f"{name}_{q}"] = arr[:, i]
        f["ranker_score"] = ranker.predict(X, num_iteration=ranker.best_iteration)
        return f

    pred = predict_frame(test)
    recent_report = None
    if len(recent) >= 30:
        recent_report = evaluate_frame(predict_frame(recent), tuple(qs))
        recent_report["note"] = ("posts newer than the test split whose labels were scaled "
                                 "with growth curves; less reliable than the main test")

    report = evaluate_frame(pred, tuple(qs))
    report.update({
        "model_version": MODEL_VERSION, "dataset_fingerprint": fingerprint,
        "trained_at": datetime.now(UTC).isoformat(),
        "rows": {"train": len(train), "early_stop": len(es), "calibration": len(cal),
                 "test": len(test), "test_recent": len(recent)},
        "test_recent": recent_report,
        "test_period": [str(test["published_at"].min()), str(test["published_at"].max())],
        "trees": ens.trees() | {"ranker": ranker.best_iteration},
        "ensemble": ens.info | {"selection": (selection or {}).get("chosen")},
        "conformal": offsets,
        "calibration_coverage_raw": float(np.mean(
            (cal[TARGET] >= cal_raw[:, 0]) & (cal[TARGET] <= cal_raw[:, -1]))),
        "importance_p50": gbm.importance(models[0.5]) if 0.5 in models else [],
        "features": {"numeric": len(fs.numeric), "categorical": fs.categorical,
                     "dropped": drop},
        "warnings": [f"quantile {a} stopped at {m.best_iteration} trees: barely moved from "
                     "a constant, likely overfitting from the first rounds"
                     for a, m in models.items() if m.best_iteration < 30],
    })
    save_model(out_dir, ens, ranker, fs, offsets, cfg, report, pred)
    return report


def save_model(out_dir, ens: QuantileEnsemble, ranker, fs: FeatureSet, offsets, cfg, report,
               pred) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("lgbm_s*_q*.txt"):     # members of an earlier, larger ensemble
        old.unlink()
    (out_dir / "catboost.cbm").unlink(missing_ok=True)
    ens.save(out_dir)
    models = ens.lgbm[0]
    ranker.save_model(str(out_dir / "ranker.txt"), num_iteration=ranker.best_iteration)
    (out_dir / "features.json").write_text(json.dumps(fs.to_json(), indent=1))
    (out_dir / "conformal.json").write_text(json.dumps(
        {"offsets": offsets, "calibration": cfg["calibration"],
         "quantiles": sorted(models), "horizon_days": cfg["features"]["measurement_horizon_days"]},
        indent=1))
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "metrics.md").write_text(markdown_table(report) + "\n")
    pred.to_parquet(out_dir / "test_predictions.parquet", index=False)
    with open(out_dir.parent / "runs.jsonl", "a") as f:
        f.write(json.dumps({
            "model_version": MODEL_VERSION, "trained_at": report["trained_at"],
            "dataset_fingerprint": report["dataset_fingerprint"], "rows": report["rows"],
            "overall": report["overall"]}, default=str) + "\n")


class IntelModel:
    """Load a trained model and predict calibrated lift ranges for new posts."""

    def __init__(self, model_dir: Path):
        meta = json.loads((model_dir / "conformal.json").read_text())
        self.fs = FeatureSet.from_json(json.loads((model_dir / "features.json").read_text()))
        self.offsets, self.ccfg = meta["offsets"], meta["calibration"]
        self.horizon = meta["horizon_days"]
        self.ens = QuantileEnsemble.load(model_dir, meta["quantiles"])
        self.models = self.ens.lgbm[0]   # first LightGBM member: exact SHAP explanations
        self.ranker = lgb.Booster(model_file=str(model_dir / "ranker.txt"))

    def predict(self, df: pd.DataFrame, planning: bool = True) -> pd.DataFrame:
        df = df.copy()
        if planning:  # views measured at the planning horizon, not at collection age
            df["log_age_at_fetch"] = np.log1p(self.horizon)
        X = matrix(df, self.fs)
        raw = self.ens.predict(X)
        groups = _cal_group(df, self.ccfg) if self.ccfg.get("group_by") else None
        lo, hi = conformal.apply_cqr(raw[:, 0], raw[:, -1], self.offsets, groups)
        out = pd.DataFrame({"lift_p10": lo, "lift_p50": raw[:, 1], "lift_p90": hi,
                            "rank_score": self.ranker.predict(X)}, index=df.index)
        if "baseline" in df:
            for q in ("p10", "p50", "p90"):
                out[f"views_{q}"] = np.expm1(df["baseline"] + out[f"lift_{q}"])
        return out

    def _planning_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["log_age_at_fetch"] = np.log1p(self.horizon)
        return matrix(df, self.fs)

    def explain(self, df: pd.DataFrame, k: int = 5) -> list[list[dict]]:
        """Top k drivers of each row's P50 lift (exact TreeSHAP contributions)."""
        from sir.intel.explain import contributions, top_drivers

        X = self._planning_matrix(df)
        c = contributions(self.models[0.5], X)
        return [top_drivers(c.loc[i], X.loc[i], k) for i in X.index]

    def compare(self, a: pd.Series, b: pd.Series, k: int = 5) -> dict:
        """"Why A and not B": features whose contributions differ most."""
        from sir.intel.explain import contributions, why_not

        X = self._planning_matrix(pd.DataFrame([a, b]).reset_index(drop=True))
        c = contributions(self.models[0.5], X)
        return why_not(c.iloc[0], c.iloc[1], X.iloc[0], X.iloc[1], k)
