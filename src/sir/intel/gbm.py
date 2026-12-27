"""LightGBM quantile regressors and a LambdaRank ranker."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

TRAIN_KEYS = {"num_boost_round", "early_stopping_rounds"}


def _params(cfg: dict, **extra) -> dict:
    p = {k: v for k, v in cfg.items() if k not in TRAIN_KEYS}
    p.update(verbosity=-1, seed=cfg.get("seed", 42), deterministic=True, force_col_wise=True,
             **extra)
    return p


def train_quantile(X_tr, y_tr, X_es, y_es, alpha: float, cfg: dict,
                   w_tr=None, w_es=None) -> lgb.Booster:
    params = _params(cfg, objective="quantile", alpha=alpha, metric="quantile")
    dtr = lgb.Dataset(X_tr, y_tr, weight=w_tr, free_raw_data=False)
    des = lgb.Dataset(X_es, y_es, weight=w_es, reference=dtr, free_raw_data=False)
    return lgb.train(
        params, dtr, num_boost_round=cfg["num_boost_round"], valid_sets=[des],
        callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)],
    )


def predict_quantiles(models: dict[float, lgb.Booster], X) -> np.ndarray:
    """(n, len(quantiles)) predictions, sorted per row so P10 <= P50 <= P90."""
    alphas = sorted(models)
    preds = np.column_stack([models[a].predict(X, num_iteration=models[a].best_iteration)
                             for a in alphas])
    return np.sort(preds, axis=1)


def rank_groups(df: pd.DataFrame, how: str = "niche_week") -> pd.Series:
    if how != "niche_week":
        raise ValueError(f"unknown ranker group {how!r}")
    week = df["published_at"].dt.tz_convert("Asia/Kolkata").dt.strftime("%G-%V")
    return df["niche"].astype(str) + "|" + week


def relevance(y: pd.Series, groups: pd.Series, levels: int) -> pd.Series:
    pct = y.groupby(groups).rank(pct=True, method="average")
    return np.minimum((pct * levels).astype(int), levels - 1)


def _ranker_data(X, y, groups, levels, reference=None):
    order = np.argsort(groups.to_numpy(), kind="stable")
    g = groups.iloc[order]
    sizes = g.groupby(g, sort=False).size()
    keep = g.map(sizes) >= 2
    order, g = order[keep.to_numpy()], g[keep]
    rel = relevance(y.iloc[order].reset_index(drop=True), g.reset_index(drop=True), levels)
    sizes = g.groupby(g, sort=False).size().to_numpy()
    ds = lgb.Dataset(X.iloc[order], rel.to_numpy(), group=sizes, reference=reference,
                     free_raw_data=False)
    return ds


def train_ranker(X_tr, y_tr, g_tr, X_es, y_es, g_es, cfg: dict, rcfg: dict) -> lgb.Booster:
    levels = rcfg["relevance_levels"]
    params = _params(cfg, objective="lambdarank", metric="ndcg", eval_at=rcfg["eval_at"],
                     label_gain=list(range(levels)))
    dtr = _ranker_data(X_tr, y_tr, g_tr, levels)
    des = _ranker_data(X_es, y_es, g_es, levels, reference=dtr)
    return lgb.train(
        params, dtr, num_boost_round=cfg["num_boost_round"], valid_sets=[des],
        callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False)],
    )


def importance(model: lgb.Booster, top: int = 25) -> list[dict]:
    gain = model.feature_importance("gain")
    total = gain.sum() or 1.0
    order = np.argsort(-gain)[:top]
    names = model.feature_name()
    return [{"feature": names[i], "gain_share": round(float(gain[i] / total), 4)} for i in order]
