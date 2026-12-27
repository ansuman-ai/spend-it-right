"""Model selection on validation only: tune LightGBM, then compare variants.

Protocol (fixed before looking at any result):
1. Tune LightGBM hyper-parameters with Optuna (TPE). Each trial fits the median
   model on train with early stopping on the early-stopping half of validation
   and is scored by its MAE there.
2. Fit each variant (config parameters, tuned parameters, several seeds, a
   CatBoost blend, and for the creator model an extra feature set) on train with
   the same early stopping, and score it on the calibration half of validation,
   which no fit has seen.
3. Choose the variant with the lowest calibration-half MAE; when two are within
   0.001 the simpler one wins. Training then uses the chosen variant.

The test split is never read here, so its scores stay an honest final check.
The calibration half is also used afterwards to fit the conformal ranges; that
reuse is disclosed in the report.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from sir.intel import ensemble, gbm
from sir.intel.data import FeatureSet, fit_categories, matrix

log = logging.getLogger(__name__)

SPACE_KEYS = ("learning_rate", "num_leaves", "min_data_in_leaf", "feature_fraction",
              "bagging_fraction", "lambda_l2", "cat_smooth", "cat_l2", "max_cat_threshold",
              "min_data_per_group")


def tune_lgbm(X_tr, y_tr, X_es, y_es, lcfg: dict, trials: int, seed: int = 0,
              w_tr=None, w_es=None) -> dict:
    """Optuna search for the median model; returns the best parameters and its ES MAE."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_es = np.asarray(y_es, float)
    base = dict(lcfg) | {"early_stopping_rounds": min(lcfg.get("early_stopping_rounds", 200), 100)}

    def objective(trial):
        p = base | {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 255, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 400, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
            "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 100.0, log=True),
            "cat_l2": trial.suggest_float("cat_l2", 1.0, 50.0, log=True),
            "max_cat_threshold": trial.suggest_int("max_cat_threshold", 8, 64),
            "min_data_per_group": trial.suggest_int("min_data_per_group", 10, 200, log=True),
        }
        m = gbm.train_quantile(X_tr, y_tr, X_es, y_es, 0.5, p, w_tr, w_es)
        pred = m.predict(X_es, num_iteration=m.best_iteration)
        return float(np.mean(np.abs(y_es - pred)))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    # the current configuration is always one of the candidates
    study.enqueue_trial({k: lcfg[k] for k in SPACE_KEYS if k in lcfg})
    study.optimize(objective, n_trials=max(1, trials), show_progress_bar=False)
    return {"params": study.best_params, "es_mae": round(study.best_value, 5),
            "trials": len(study.trials),
            "config_es_mae": round(study.trials[0].value, 5)}


def _score(ens, X, y, qs, groups=None) -> dict:
    from sir.intel.metrics import grouped_spearman

    p = ens.predict(X)
    y = np.asarray(y, float)
    mid = len(qs) // 2
    out = {"mae": round(float(np.mean(np.abs(y - p[:, mid]))), 5),
           "pinball": round(ensemble.pinball(y, p, qs), 5)}
    if groups is not None:
        out["spearman_within_group"] = round(float(grouped_spearman(y, p[:, mid], groups,
                                                                    min_size=3)), 4)
    return out


def select_model(train: pd.DataFrame, es: pd.DataFrame, cal: pd.DataFrame, target: str,
                 feature_sets: dict[str, FeatureSet], qs, lcfg: dict, scfg: dict,
                 weight_col: str | None = None, group_fn=None) -> dict:
    """feature_sets: name -> FeatureSet (categories not yet fitted); the first is the base."""
    qs = sorted(qs)

    def w(part):
        return part[weight_col].to_numpy() if weight_col and weight_col in part else None

    mats = {}
    for name, fs in feature_sets.items():
        fs = fit_categories(fs, train)
        mats[name] = (fs, matrix(train, fs), matrix(es, fs), matrix(cal, fs))
    base_name = next(iter(feature_sets))
    _, X_tr, X_es, _ = mats[base_name]
    y_tr, y_es, y_cal = train[target], es[target], cal[target].to_numpy()
    g_cal = group_fn(cal) if group_fn else None

    tuning = None
    tuned = dict(lcfg)
    if scfg.get("trials", 0) > 0:
        try:
            tuning = tune_lgbm(X_tr, y_tr, X_es, y_es, lcfg, scfg["trials"], scfg.get("seed", 0),
                               w(train), w(es))
            tuned = dict(lcfg) | tuning["params"]
        except ImportError:
            log.warning("optuna not installed: skipping tuning")
            tuning = {"skipped": "optuna not installed"}

    seeds = int(scfg.get("seeds", 3))
    use_cat = bool(scfg.get("catboost", True)) and ensemble.catboost_available()
    cat_params = scfg.get("catboost_params") or {}
    plan = [("LightGBM, config parameters", base_name, lcfg, {"seeds": 1})]
    if tuning and "params" in tuning:
        plan.append(("LightGBM, tuned", base_name, tuned, {"seeds": 1}))
    plan.append((f"LightGBM x{seeds} seeds", base_name, tuned, {"seeds": seeds}))
    if use_cat:
        plan.append((f"LightGBM x{seeds} + CatBoost blend", base_name, tuned,
                     {"seeds": seeds, "catboost": True, "catboost_params": cat_params}))
    best_label, best_ens_cfg = plan[-1][0], plan[-1][3]
    for name in list(feature_sets)[1:]:
        plan.append((f"{best_label} + {name}", name, tuned, best_ens_cfg))

    variants = []
    for label, fname, params, ecfg in plan:
        fs, Xtr, Xes, Xcal = mats[fname]
        log.info("selection: fitting %s", label)
        ens = ensemble.fit_ensemble(Xtr, y_tr, Xes, y_es, qs, params, ecfg, w(train), w(es))
        sc = _score(ens, Xcal, y_cal, qs, g_cal)
        variants.append({"name": label, "features": fname, "n_features": len(fs.columns),
                         "params": "tuned" if params is tuned else "config",
                         "ensemble": {k: v for k, v in ecfg.items() if k != "catboost_params"},
                         "w_cat": ens.w_cat if ens.cat is not None else None,
                         "calibration_half": sc})
    # lowest calibration-half MAE; within 0.001 the earlier (simpler) variant wins
    best = min(range(len(variants)), key=lambda i: variants[i]["calibration_half"]["mae"])
    floor = variants[best]["calibration_half"]["mae"]
    chosen = next(i for i, v in enumerate(variants) if v["calibration_half"]["mae"] <= floor + 0.001)
    ch = variants[chosen]
    label, fname, params, ecfg = plan[chosen]
    return {
        "target": target, "made_at": datetime.now(UTC).isoformat(),
        "rule": ("lowest MAE on the calibration half of validation (within 0.001 the simpler "
                 "variant wins); tuning used the early-stopping half; test not read"),
        "rows": {"train": len(train), "early_stop": len(es), "calibration": len(cal)},
        "tuning": tuning, "variants": variants, "chosen": ch["name"],
        "chosen_config": {"features": fname, "lgbm": {k: params[k] for k in SPACE_KEYS
                                                      if k in params},
                          "ensemble": ecfg},
    }


def apply_selection(sel: dict | None, lcfg: dict) -> tuple[dict, dict, str | None]:
    """(lgbm params, ensemble config, feature-set name) from a saved selection."""
    if not sel or "chosen_config" not in sel:
        return dict(lcfg), {"seeds": 1}, None
    c = sel["chosen_config"]
    return dict(lcfg) | c.get("lgbm", {}), dict(c.get("ensemble") or {"seeds": 1}), c.get("features")
