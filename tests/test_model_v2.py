"""Model v2: honest creator windows, recent profile, quantile ensemble, validation-only
model selection."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from sir.intel import ensemble
from sir.intel.ensemble import QuantileEnsemble, fit_ensemble, pinball

from .synth import make_warehouse
from .test_intel import FAST, intel_cfg


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    from sir import cli

    d = tmp_path_factory.mktemp("data_v2")
    src = make_warehouse(n_creators=10, n_videos=220, seed=1)
    dst = sqlite3.connect(d / "warehouse.sqlite")
    src.backup(dst)
    dst.close()
    mp = pytest.MonkeyPatch()
    mp.setenv("SIR_DATA_DIR", str(d))
    assert cli.main(["features"]) == 0
    yield d
    mp.undo()


def _frame(data_dir):
    from sir.intel.data import load_frame

    return load_frame(data_dir / "features")


# ------------------------------------------------------------- honest creator windows
def test_creator_window_features_come_only_from_posts_before_t(data_dir):
    from sir.intel.creator import PROFILE_COLUMNS, creator_windows

    df, spec = _frame(data_dir)
    w = creator_windows(df, spec["split_boundaries"], 30, 14, 2)
    assert len(w) > 0
    # the anchor (whose features are used) is published strictly before the window
    assert (w["anchor_post_time"] < w["anchor_time"]).all()
    assert set(PROFILE_COLUMNS) <= set(w.columns)
    for _, r in w.sample(min(30, len(w)), random_state=0).iterrows():
        g = df[df["channel_id"] == r["channel_id"]]
        before = g[g["published_at"] < r["anchor_time"]]
        # the anchor is the creator's newest post before T, not a post inside the window
        assert r["anchor_post_time"] == before["published_at"].max()
        recent = before[before["published_at"] >= r["anchor_time"] - pd.Timedelta(days=90)]
        assert r["recent_posts_90d"] == len(recent)
        if len(recent):
            share = (recent["format_group"].astype(str) == "short").mean()
            assert r["recent_short_share_90d"] == pytest.approx(share)
        gap = (r["anchor_time"] - r["anchor_post_time"]) / pd.Timedelta(days=1)
        assert r["days_since_last_post"] == pytest.approx(gap)


def test_window_features_do_not_move_when_the_window_changes(data_dir):
    """Scramble everything inside each window (views, titles, durations): the features
    of that window must not change, because they only describe posts before T."""
    from sir.intel.creator import PROFILE_COLUMNS, creator_windows

    df, spec = _frame(data_dir)
    w = creator_windows(df, spec["split_boundaries"], 30, 14, 2)
    r = w.iloc[len(w) // 2]
    inside = (df["channel_id"] == r["channel_id"]) & (df["published_at"] >= r["anchor_time"])
    df2 = df.copy()
    rng = np.random.default_rng(0)
    df2.loc[inside, "duration_log"] = rng.normal(5, 3, inside.sum())
    df2.loc[inside, "format_group"] = "short"
    if "text_pred" in df2:
        df2.loc[inside, "text_pred"] = rng.normal(0, 3, inside.sum())
    w2 = creator_windows(df2, spec["split_boundaries"], 30, 14, 2)
    a = w[(w["channel_id"] == r["channel_id"]) & (w["anchor_time"] == r["anchor_time"])]
    b = w2[(w2["channel_id"] == r["channel_id"]) & (w2["anchor_time"] == r["anchor_time"])]
    cols = ["duration_log", "hist_median", "baseline", *PROFILE_COLUMNS]
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True))


def test_planning_profile_matches_training_definition(data_dir):
    from sir.intel.creator import PROFILE_COLUMNS, _arrays, _profile, profile_at

    df, _ = _frame(data_dir)
    now = df["published_at"].max()
    p = profile_at(df, now)
    cid = p.index[0]
    g = df[df["channel_id"] == cid].sort_values("published_at")
    t = np.datetime64(now.tz_convert("UTC").tz_localize(None), "ns") + np.timedelta64(1, "s")
    pub, short, dur, tp = _arrays(g)
    j = int(np.searchsorted(pub, t, side="left"))
    exp = _profile(pub, short, dur, tp, j, t)
    for c in PROFILE_COLUMNS:
        assert p.loc[cid, c] == pytest.approx(exp[c], nan_ok=True)


# ----------------------------------------------------------------------- ensemble
def _toy(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n),
                      "c": pd.Categorical(rng.choice(list("xyz"), n))})
    y = X["a"] * 0.8 + (X["c"] == "x") * 0.5 + rng.normal(0, 0.7, n)
    return X, y.to_numpy()


def test_ensemble_seeds_and_save_load_round_trip(tmp_path):
    X, y = _toy()
    tr, es, te = slice(0, 1000), slice(1000, 1250), slice(1250, None)
    ens = fit_ensemble(X.iloc[tr], y[tr], X.iloc[es], y[es], [0.1, 0.5, 0.9], FAST,
                       {"seeds": 2})
    assert len(ens.lgbm) == 2
    p = ens.predict(X.iloc[te])
    assert p.shape == (len(X.iloc[te]), 3) and (np.diff(p, axis=1) >= 0).all()
    ens.save(tmp_path)
    back = QuantileEnsemble.load(tmp_path)
    np.testing.assert_allclose(back.predict(X.iloc[te]), p, rtol=1e-6)
    # an older single-model directory still loads
    for f in tmp_path.glob("lgbm_s*"):
        f.unlink()
    (tmp_path / "ensemble.json").unlink()
    old = QuantileEnsemble.load(tmp_path, [0.1, 0.5, 0.9])
    assert len(old.lgbm) == 1


@pytest.mark.skipif(not ensemble.catboost_available(), reason="catboost not installed")
def test_catboost_blend_weight_is_chosen_on_early_stopping_data(tmp_path):
    X, y = _toy(seed=1)
    tr, es = slice(0, 1100), slice(1100, None)
    ens = fit_ensemble(X.iloc[tr], y[tr], X.iloc[es], y[es], [0.1, 0.5, 0.9], FAST,
                       {"seeds": 1, "catboost": True,
                        "catboost_params": {"iterations": 200, "early_stopping_rounds": 30}})
    assert ens.cat is not None and 0 <= ens.w_cat <= 1
    # the chosen blend is never worse on the data it was chosen on than either member
    info = ens.info
    assert info["es_pinball_blend"] <= min(info["es_pinball_lgbm"], info["es_pinball_catboost"])
    ens.save(tmp_path)
    back = QuantileEnsemble.load(tmp_path)
    np.testing.assert_allclose(back.predict(X.iloc[es]), ens.predict(X.iloc[es]), rtol=1e-5)


def test_pinball_is_zero_for_perfect_and_positive_otherwise():
    y = np.array([1.0, 2.0])
    assert pinball(y, np.column_stack([y, y, y]), [0.1, 0.5, 0.9]) == 0
    assert pinball(y, np.zeros((2, 3)), [0.1, 0.5, 0.9]) > 0


# -------------------------------------------------- validation-only model selection
def test_select_model_never_reads_test_and_training_uses_the_choice(data_dir, monkeypatch):
    from sir import cli
    from sir.config import load_yaml

    real = load_yaml

    def fast_yaml(name):
        cfg = real(name)
        if name == "intel.yaml":
            cfg = intel_cfg()
            cfg["creator"]["step_days"] = 7
            cfg["selection"] |= {"trials": 2, "trials_post": 2, "seeds": 2,
                                 "catboost_params": {"iterations": 100,
                                                     "early_stopping_rounds": 20}}
        return cfg

    monkeypatch.setattr(cli, "load_yaml", fast_yaml)
    # selection is handed train and validation rows only: its row counts name no test split
    assert cli.main(["select-model", "--target", "both"]) == 0
    sel = json.loads((data_dir / "models" / "selection" / "creator.json").read_text())
    names = [v["name"] for v in sel["variants"]]
    assert names[0] == "LightGBM, config parameters" and any("recent profile" in n for n in names)
    assert sel["chosen"] in names and "test not read" in sel["rule"]
    assert set(sel["rows"]) == {"train", "early_stop", "calibration"}
    assert cli.main(["train-creator"]) == 0
    m = json.loads((data_dir / "models" / "creator_v1" / "metrics.json").read_text())
    assert m["ensemble"]["selection"] == sel["chosen"]
    assert m["ensemble"]["features"] == sel["chosen_config"]["features"]
    assert cli.main(["train"]) == 0
    post = json.loads((data_dir / "models" / "intel_v1" / "metrics.json").read_text())
    assert post["ensemble"]["selection"] == json.loads(
        (data_dir / "models" / "selection" / "post.json").read_text())["chosen"]
    # the planner loads whatever ensemble was trained and still plans
    from sir.plan.service import Planner

    pl = Planner(data_dir, real("plan.yaml"))
    assert pl.plan(150_000)["creators"] >= 1
    assert pl.candidates["forecast_source"].notna().all()
