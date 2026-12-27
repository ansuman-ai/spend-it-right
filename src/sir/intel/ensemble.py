"""Quantile ensemble: LightGBM over several seeds, optionally blended with CatBoost.

Why: one LightGBM fit is a noisy estimate; averaging seeds removes some of that
noise, and CatBoost (ordered target statistics for categoricals, symmetric trees)
makes different mistakes, so a blend usually beats either. The blend weight is
chosen on the early-stopping half of validation by mean pinball loss, so the
calibration half and the test split stay untouched.

Saved layout (model_dir): ensemble.json, lgbm_s{seed}_q{alpha}.txt, catboost.cbm,
and quantile_{alpha}.txt (= first LightGBM seed) for explanations and old loaders.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from sir.intel import gbm

log = logging.getLogger(__name__)


def pinball(y: np.ndarray, pred: np.ndarray, qs) -> float:
    """Mean pinball (quantile) loss over the quantile columns of pred."""
    y = np.asarray(y, float)[:, None]
    q = np.asarray(qs, float)[None, :]
    d = y - pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def catboost_available() -> bool:
    try:
        import catboost  # noqa: F401
    except ImportError:
        return False
    return True


def _cat_frame(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    X = X.copy()
    cats = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), "__missing__").astype(str)
    return X, cats


class QuantileEnsemble:
    def __init__(self, qs, lgbm_models: list[dict], cat=None, w_cat: float = 0.0,
                 info: dict | None = None):
        self.qs = sorted(qs)
        self.lgbm = lgbm_models          # one {alpha: Booster} per seed
        self.cat = cat
        self.w_cat = float(w_cat) if cat is not None else 0.0
        self.info = info or {}

    # -- prediction
    def predict_lgbm(self, X) -> np.ndarray:
        return np.mean([gbm.predict_quantiles(m, X) for m in self.lgbm], axis=0)

    def predict_cat(self, X) -> np.ndarray:
        Xc, _ = _cat_frame(X)
        p = np.asarray(self.cat.predict(Xc))
        return np.sort(p.reshape(len(X), -1), axis=1)

    def predict(self, X) -> np.ndarray:
        p = self.predict_lgbm(X)
        if self.cat is not None and self.w_cat > 0:
            p = (1 - self.w_cat) * p + self.w_cat * self.predict_cat(X)
        return np.sort(p, axis=1)

    @property
    def p50_booster(self) -> lgb.Booster:
        """The first LightGBM seed's median model: used for exact SHAP explanations."""
        return self.lgbm[0][0.5] if 0.5 in self.lgbm[0] else self.lgbm[0][self.qs[len(self.qs) // 2]]

    def trees(self) -> dict:
        out = {str(a): m.best_iteration for a, m in self.lgbm[0].items()}
        if self.cat is not None:
            out["catboost"] = int(self.cat.get_best_iteration() or 0)
        return out

    # -- persistence
    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        for i, m in enumerate(self.lgbm):
            for a, b in m.items():
                b.save_model(str(d / f"lgbm_s{i}_q{a:.2f}.txt"), num_iteration=b.best_iteration)
                if i == 0:
                    b.save_model(str(d / f"quantile_{a:.2f}.txt"), num_iteration=b.best_iteration)
        if self.cat is not None:
            self.cat.save_model(str(d / "catboost.cbm"))
        (d / "ensemble.json").write_text(json.dumps(
            {"quantiles": self.qs, "seeds": len(self.lgbm), "catboost": self.cat is not None,
             "w_cat": self.w_cat, "info": self.info}, indent=1))

    @classmethod
    def load(cls, d: Path, qs=None) -> QuantileEnsemble:
        meta_p = d / "ensemble.json"
        if not meta_p.exists():          # models trained before the ensemble existed
            qs = sorted(qs)
            m = {a: lgb.Booster(model_file=str(d / f"quantile_{a:.2f}.txt")) for a in qs}
            return cls(qs, [m])
        meta = json.loads(meta_p.read_text())
        qs = meta["quantiles"]
        lgbm_models = [{a: lgb.Booster(model_file=str(d / f"lgbm_s{i}_q{a:.2f}.txt"))
                        for a in qs} for i in range(meta["seeds"])]
        cat = None
        if meta.get("catboost") and (d / "catboost.cbm").exists():
            if catboost_available():
                from catboost import CatBoostRegressor

                cat = CatBoostRegressor()
                cat.load_model(str(d / "catboost.cbm"))
            else:
                log.warning("catboost not installed: using the LightGBM members only")
        return cls(qs, lgbm_models, cat, meta.get("w_cat", 0.0), meta.get("info"))


def fit_catboost(X_tr, y_tr, X_es, y_es, qs, ccfg: dict, w_tr=None, w_es=None, seed: int = 0):
    from catboost import CatBoostRegressor, Pool

    Xtr, cats = _cat_frame(X_tr)
    Xes, _ = _cat_frame(X_es)
    alphas = ",".join(f"{a:g}" for a in sorted(qs))
    m = CatBoostRegressor(
        loss_function=f"MultiQuantile:alpha={alphas}",
        iterations=ccfg.get("iterations", 3000), learning_rate=ccfg.get("learning_rate", 0.05),
        depth=ccfg.get("depth", 6), l2_leaf_reg=ccfg.get("l2_leaf_reg", 3.0),
        od_type="Iter", od_wait=ccfg.get("early_stopping_rounds", 200),
        random_seed=seed, thread_count=ccfg.get("thread_count", -1), verbose=False,
        allow_writing_files=False, use_best_model=True,
    )
    m.fit(Pool(Xtr, np.asarray(y_tr, float), cat_features=cats, weight=w_tr),
          eval_set=Pool(Xes, np.asarray(y_es, float), cat_features=cats, weight=w_es))
    return m


def fit_ensemble(X_tr, y_tr, X_es, y_es, qs, lcfg: dict, ecfg: dict | None = None,
                 w_tr=None, w_es=None) -> QuantileEnsemble:
    """ecfg: {seeds: int, catboost: bool, catboost_params: {...}}. Defaults = one LightGBM."""
    ecfg = ecfg or {}
    qs = sorted(qs)
    seeds = max(1, int(ecfg.get("seeds", 1)))
    lgbm_models = []
    for s in range(seeds):
        cfg_s = dict(lcfg) | {"seed": 42 + s}
        lgbm_models.append({a: gbm.train_quantile(X_tr, y_tr, X_es, y_es, a, cfg_s, w_tr, w_es)
                            for a in qs})
    ens = QuantileEnsemble(qs, lgbm_models)
    y_es = np.asarray(y_es, float)
    info = {"seeds": seeds, "es_pinball_lgbm": round(pinball(y_es, ens.predict_lgbm(X_es), qs), 5)}
    if ecfg.get("catboost"):
        if not catboost_available():
            log.warning("catboost requested but not installed: LightGBM only")
            info["catboost"] = "not installed"
        else:
            cat = fit_catboost(X_tr, y_tr, X_es, y_es, qs, ecfg.get("catboost_params") or {},
                               w_tr, w_es)
            ens.cat = cat
            p_l, p_c = ens.predict_lgbm(X_es), ens.predict_cat(X_es)
            grid = np.round(np.linspace(0, 1, 11), 2)
            losses = [pinball(y_es, np.sort((1 - w) * p_l + w * p_c, axis=1), qs) for w in grid]
            ens.w_cat = float(grid[int(np.argmin(losses))])
            info |= {"es_pinball_catboost": round(losses[-1], 5),
                     "es_pinball_blend": round(min(losses), 5), "w_cat": ens.w_cat}
    ens.info = info
    return ens
