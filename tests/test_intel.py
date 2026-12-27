import json
import re
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sir.config import load_yaml
from sir.intel import conformal, gbm
from sir.intel.llm_baseline import (
    as_lift,
    build_request,
    describe_post,
    parse_response,
    run_llm_baseline,
)
from sir.intel.metrics import interval_metrics, point_metrics, top_precision

from .synth import make_warehouse

FAST = {"num_boost_round": 60, "early_stopping_rounds": 15, "learning_rate": 0.1,
        "num_leaves": 15, "min_data_in_leaf": 10, "num_threads": 2}


def intel_cfg():
    cfg = load_yaml("intel.yaml")
    cfg["lgbm"].update(FAST)
    cfg["calibration"]["min_group_size"] = 20
    return cfg


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """A synthetic warehouse built into a dataset with `sir features`."""
    from sir import cli

    d = tmp_path_factory.mktemp("data")
    src = make_warehouse(n_creators=10, n_videos=220, seed=1)
    dst = sqlite3.connect(d / "warehouse.sqlite")
    src.backup(dst)
    dst.close()
    mp = pytest.MonkeyPatch()
    mp.setenv("SIR_DATA_DIR", str(d))
    assert cli.main(["features"]) == 0
    yield d
    mp.undo()


# ---------------------------------------------------------------- metrics / conformal
def test_metrics_basics():
    y = np.arange(100, dtype=float)
    assert point_metrics(y, y)["mae"] == 0 and point_metrics(y, y)["spearman"] == pytest.approx(1)
    assert top_precision(y, y) == 1.0
    assert top_precision(y, np.zeros(100)) == pytest.approx(0.1)  # constant = random
    im = interval_metrics(y, y - 1, y + 1)
    assert im["coverage"] == 1.0 and im["width"] == 2.0


def test_cqr_restores_coverage_on_new_data():
    rng = np.random.default_rng(0)
    y_cal, y_new = rng.normal(0, 1, 2000), rng.normal(0, 1, 5000)
    lo, hi = -0.5, 0.5  # raw range far too narrow (~38% coverage)
    off = conformal.fit_cqr(y_cal, np.full(2000, lo), np.full(2000, hi), 0.8)
    a, b = conformal.apply_cqr(np.full(5000, lo), np.full(5000, hi), off)
    cov = interval_metrics(y_new, a, b)["coverage"]
    assert 0.77 < cov < 0.84


def test_cqr_groups_widen_separately():
    rng = np.random.default_rng(1)
    g = np.array(["short"] * 1000 + ["long"] * 1000)
    y = np.concatenate([rng.normal(0, 2, 1000), rng.normal(0, 0.5, 1000)])
    off = conformal.fit_cqr(y, np.zeros(2000), np.zeros(2000), 0.8, g, 50)
    assert off["groups"]["short"] > 2 * off["groups"]["long"]
    _, hi = conformal.apply_cqr(np.zeros(2), np.zeros(2), off, np.array(["short", "unseen"]))
    assert hi[0] == pytest.approx(off["groups"]["short"])
    assert hi[1] == pytest.approx(off["global"])  # unseen group falls back


def test_rank_groups_and_relevance():
    df = pd.DataFrame({
        "niche": ["a", "a", "a", "b"],
        "published_at": pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-20",
                                        "2026-11-02"], utc=True),
    })
    g = gbm.rank_groups(df)
    assert g[0] == g[1] and g[0] != g[2] and g[0] != g[3]
    rel = gbm.relevance(pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series(["x"] * 4), 4)
    assert rel.tolist() == [1, 2, 3, 3]


# ---------------------------------------------------------------- training end to end
def test_train_predict_evaluate(data_dir):
    from sir.intel.data import load_frame
    from sir.intel.train import IntelModel, run_training

    cfg = intel_cfg()
    df, spec = load_frame(data_dir / "features")
    out = data_dir / "models" / "intel_v1"
    report = run_training(df, spec, cfg, out, "fp")

    for f in ("quantile_0.10.txt", "quantile_0.50.txt", "quantile_0.90.txt", "ranker.txt",
              "features.json", "conformal.json", "metrics.json", "metrics.md",
              "test_predictions.parquet"):
        assert (out / f).exists(), f
    models = report["overall"]
    assert {"M1_lgbm_raw", "M2_lgbm_cqr", "B1_recent_median"} <= set(models)
    assert np.isnan(models["B1_recent_median"]["spearman"])  # constant predictor
    assert 0 <= models["M2_lgbm_cqr"]["coverage"] <= 1
    assert "leakage_note" in report and report["rows"]["test"] > 0
    assert (data_dir / "models" / "runs.jsonl").exists()

    model = IntelModel(out)
    test = df[df["split"] == "test"].head(20)
    p = model.predict(test)
    assert (p["lift_p10"] <= p["lift_p50"]).all() and (p["lift_p50"] <= p["lift_p90"]).all()
    assert (p["views_p50"] > 0).all()

    # explanations: contributions add up to the P50 prediction exactly
    from sir.intel.explain import contributions

    X = model._planning_matrix(test)
    c = contributions(model.models[0.5], X)
    raw_p50 = model.models[0.5].predict(X)
    np.testing.assert_allclose(c.sum(axis=1), raw_p50, atol=1e-6)
    drivers = model.explain(test.head(3), k=3)
    assert len(drivers) == 3 and all(len(d) <= 3 for d in drivers)
    assert all({"label", "effect_log", "effect_pct_views"} <= set(d[0]) for d in drivers if d)
    cmp = model.compare(test.iloc[0], test.iloc[1])
    assert cmp["gap_log"] == pytest.approx(
        float(c.iloc[0].drop("bias").sum() - c.iloc[1].drop("bias").sum()), abs=1e-3)


def test_load_frame_reads_topics_file(data_dir, tmp_path):
    """The file written by `sir topics` (column topic_id) must be picked up."""
    import shutil

    from sir.intel.data import feature_set, load_frame

    fdir = tmp_path / "features"
    shutil.copytree(data_dir / "features", fdir)
    ds = pd.read_parquet(fdir / "dataset_v1.parquet")
    labels = np.arange(len(ds)) % 7
    labels[0] = -1
    pd.DataFrame({"video_id": ds["video_id"], "topic_id": labels}).to_parquet(
        fdir / "topics_v1.parquet", index=False)
    df, spec = load_frame(fdir)
    assert "topic" in feature_set(df, spec).categorical
    assert df["topic"].notna().sum() == len(ds) - 1


def test_drop_removes_features_and_rejects_unknown(data_dir):
    from sir.intel.data import feature_set, load_frame

    df, spec = load_frame(data_dir / "features")
    fs = feature_set(df, spec, drop=["hist_trend", "niche"])
    assert "hist_trend" not in fs.columns and "niche" not in fs.columns
    with pytest.raises(ValueError):
        feature_set(df, spec, drop=["no_such_feature"])


def test_split_validation_refuses_tiny_val():
    from sir.intel.train import split_validation

    val = pd.DataFrame({"published_at": pd.date_range("2026-01-01", periods=30, tz="UTC")})
    with pytest.raises(ValueError):
        split_validation(val, 0.5)


def test_cli_train_and_evaluate(data_dir, monkeypatch):
    from sir import cli

    monkeypatch.setenv("SIR_DATA_DIR", str(data_dir))
    fast = intel_cfg()
    monkeypatch.setattr(cli, "load_yaml", lambda name: fast if name == "intel.yaml"
                        else load_yaml(name))
    assert cli.main(["train", "--drop", "hist_trend"]) == 0
    m = json.loads((data_dir / "models" / "intel_v1" / "metrics.json").read_text())
    assert m["features"]["dropped"] == ["hist_trend"]
    assert cli.main(["evaluate"]) == 0
    ev = json.loads((data_dir / "models" / "intel_v1" / "evaluation.json").read_text())
    assert "all_test" in ev and "llm_subset" not in ev


# ---------------------------------------------------------------- LLM baseline (fake client)
class FakeClient:
    """Answers every post with its own creator median; counts calls and tokens."""

    def __init__(self, stop_reason="end_turn", tokens_in=2000, tokens_out=1000):
        self.calls = 0
        self.stop_reason, self.tin, self.tout = stop_reason, tokens_in, tokens_out
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        assert kw["model"] == "claude-opus-5-6"
        assert kw["output_config"]["format"]["type"] == "json_schema"
        prompt = kw["messages"][0]["content"]
        ids = [line[1:-1] for line in prompt.splitlines() if line.startswith("[p")]
        preds = [{"id": i, "p10": 900, "p50": 1000, "p90": 1500} for i in ids]
        preds.append({"id": "p999", "p10": 1, "p50": 1, "p90": 1})  # unknown id: ignored
        text = SimpleNamespace(type="text", text=json.dumps({"predictions": preds}))
        return SimpleNamespace(stop_reason=self.stop_reason, content=[text],
                               usage=SimpleNamespace(input_tokens=self.tin,
                                                     output_tokens=self.tout))


@pytest.fixture(scope="module")
def test_rows(data_dir):
    from sir.intel.data import load_frame, model_rows

    df, _ = load_frame(data_dir / "features", use_topics=False)
    return model_rows(df, "test")


def llm_cfg(**kw):
    cfg = load_yaml("intel.yaml")["llm_baseline"]
    cfg.update(n_posts=40, batch_size=10, **kw)
    return cfg


def test_describe_post_hides_nothing_it_should_not(test_rows):
    row = test_rows.iloc[0]
    txt = describe_post(row, include_title=False)
    assert "title" not in txt and "typical views" in txt
    assert row["anon_id"] not in txt and row["channel_id"] not in txt
    # the answer is never in the prompt
    assert f"{int(row['view_count']):,}" not in txt or row["view_count"] < 1000


def test_llm_dry_run_makes_no_calls(test_rows, tmp_path):
    client = FakeClient()
    s = run_llm_baseline(test_rows, llm_cfg(), tmp_path / "llm.parquet", client=client,
                         dry_run=True)
    assert client.calls == 0 and s["requests"] == 4 and s["estimated_usd"] > 0


def test_llm_answers_resume_and_cost_cap(test_rows, tmp_path):
    out = tmp_path / "llm.parquet"
    # real cost $0.028 per call; the check uses a cautious estimate, so a $0.10 cap allows 2
    client = FakeClient()
    s = run_llm_baseline(test_rows, llm_cfg(max_usd=0.10), out, client=client)
    assert s["stopped_by_cap"] and client.calls == 2 and s["answered_total"] == 20
    assert s["spent_usd"] <= 0.10
    # re-run with a bigger cap only asks about the posts not answered yet
    client2 = FakeClient()
    s2 = run_llm_baseline(test_rows, llm_cfg(max_usd=1.0), out, client=client2)
    assert client2.calls == 2 and s2["answered_total"] == 40 and not s2["stopped_by_cap"]
    llm = pd.read_parquet(out)
    assert llm["video_id"].is_unique and len(llm) == 40


def test_llm_bad_stop_reason_saves_nothing(test_rows, tmp_path):
    s = run_llm_baseline(test_rows, llm_cfg(), tmp_path / "llm.parquet",
                         client=FakeClient(stop_reason="refusal"))
    assert s["failed_batches"] == 4 and s["answered_total"] == 0


def test_parse_response_sorts_and_maps_ids(test_rows):
    _, ids = build_request(test_rows.head(2), include_title=True)
    resp = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(
        type="text", text=json.dumps({"predictions": [
            {"id": "p1", "p10": 300, "p50": 100, "p90": 200},
            {"id": "p2", "p10": -5, "p50": 1, "p90": 2}]}))])
    rows = parse_response(resp, ids)
    assert len(rows) == 1 and rows[0]["llm_views_p10"] == 100 and rows[0]["llm_views_p90"] == 300


def test_as_lift_converts_views_to_lift():
    pred = pd.DataFrame({"video_id": ["a", "b"], "baseline": [np.log1p(1000)] * 2})
    llm = pd.DataFrame({"video_id": ["a"], "llm_views_p10": [500.0], "llm_views_p50": [1000.0],
                        "llm_views_p90": [2000.0]})
    m = as_lift(llm, pred)
    assert len(m) == 1 and m["B2_llm_p50"].iloc[0] == pytest.approx(0)


# ---------------------------------------------------------------- creator-level forecast
def test_creator_windows_respect_splits(data_dir):
    from sir.intel.creator import creator_windows
    from sir.intel.data import load_frame

    df, spec = load_frame(data_dir / "features")
    b = {k: pd.Timestamp(v) for k, v in spec["split_boundaries"].items()}
    w = creator_windows(df, spec["split_boundaries"], 30, 14, 2)
    assert len(w) > 0 and set(w["split"]) <= {"train", "val", "test"}
    assert (w["window_labelled"] >= 2).all()
    # every window's posts stay inside its own split: check against the raw rows
    for _, r in w.sample(min(40, len(w)), random_state=0).iterrows():
        end = {"train": b["train_end"], "val": b["val_end"]}.get(r["split"])
        posts = df[(df["channel_id"] == r["channel_id"])
                   & (df["published_at"] >= r["anchor_time"])
                   & (df["published_at"] < r["anchor_time"] + pd.Timedelta(days=30))]
        if end is not None:
            posts = posts[posts["published_at"] < end]
        posts = posts[posts["label_source"] == "matured"]
        assert r["c_lift"] == pytest.approx(posts["y_log_views"].median() - r["baseline"])


def test_creator_training_end_to_end(data_dir):
    from sir.intel.creator import run_creator_training
    from sir.intel.data import load_frame

    cfg = intel_cfg()
    cfg["creator"]["step_days"] = 7
    df, spec = load_frame(data_dir / "features")
    out = data_dir / "models" / "creator_v1"
    r = run_creator_training(df, spec, cfg, out)
    assert {"C1_lgbm_cqr", "C0_recent_median"} <= set(r["overall"])
    assert r["windows"]["test"] >= 20 and "__all__" in r["niche_prior"]
    assert (out / "quantile_0.50.txt").exists() and (out / "metrics.json").exists()
    assert (out / "test_predictions.parquet").exists() and (out / "conformal.json").exists()
    assert 0 <= r["residual_icc_niche_week"] <= 0.9

    # Day 6: the planner runs end to end on the saved creator model
    # a text prediction file like the laptop's: the model trains on it, the planner
    # must load it too
    import shutil

    from sir.config import load_yaml
    from sir.plan.service import Planner
    tdir = data_dir / "models" / "text_v1"
    tdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"video_id": df["video_id"], "text_pred": np.linspace(-1, 1, len(df))}) \
        .to_parquet(tdir / "text_pred.parquet", index=False)
    df2, spec2 = load_frame(data_dir / "features")
    assert "text_pred" in df2
    run_creator_training(df2, spec2, cfg, out)
    pl = Planner(data_dir, load_yaml("plan.yaml"))
    # prices follow usual views, not the forecast (else every creator has the same
    # views per rupee and the optimizer has nothing to choose on)
    cand = pl.candidates
    from sir.plan.candidates import rate_card
    assert np.allclose(cand["cost"], rate_card(np.expm1(cand["baseline"]).round(),
                                               cand["main_format"], pl.cfg["rate_card"]))
    plan = pl.plan(200_000)
    assert 0 < plan["spent"] <= 200_000 and plan["creators"] >= 1
    lo, mid, hi = plan["total_views_p10_p50_p90"]
    assert lo <= mid <= hi
    out_c = [c for c in pl.candidates["creator"] if c not in
             {a["creator"] for a in plan["allocation"]}]
    if out_c:
        assert "answer" in pl.why_not(out_c[0])
    cut = pl.change_budget(100_000)
    assert cut["views_after_p10_p50_p90"][1] <= cut["views_before_p10_p50_p90"][1]
    from sir import cli
    assert cli.main(["plan", "--budget", "200000", "--budget-to", "100000", "--curve",
                     "--sensitivity"]) == 0
    assert (data_dir / "models" / "plans" / "last_plan.json").exists()
    assert cli.main(["plan-backtest"]) == 0
    assert cli.main(["plan-calibrate"]) == 0
    calib = json.loads((data_dir / "models" / "plans" / "calibration.json").read_text())
    assert calib["recommended_s_post"] >= 0 and calib["chosen_post_noise"]["how"].startswith(("narrowest", "none reached"))
    assert "validation_portfolio" in calib and (data_dir / "models" / "creator_v1" / "val_predictions.parquet").exists()
    assert Planner(data_dir, load_yaml("plan.yaml")).evidence["s_post_source"] == "training posts"
    # demo bundle: same plan as the full planner, no real channel IDs
    bdir = data_dir.parent / "bundle"
    assert cli.main(["export-demo", "--out", str(bdir)]) == 0
    raw = (bdir / "candidates.json").read_text()
    assert "channel_id" not in raw and "UC" not in raw.replace("UCB", "")
    full = Planner(data_dir, load_yaml("plan.yaml"))
    demo = Planner.from_bundle(bdir, load_yaml("plan.yaml"))
    a, b = full.plan(300_000), demo.plan(300_000)
    assert a["total_views_p10_p50_p90"] == b["total_views_p10_p50_p90"]
    assert [x["creator"] for x in a["allocation"]] == [x["creator"] for x in b["allocation"]]
    assert "answer" in demo.why_not(demo.candidates["creator"].iloc[-1])
    assert cli.main(["data-check"]) == 0
    assert cli.main(["report"]) == 0
    rep = (data_dir.parent / "reports" / "eval_report.md").read_text()
    for section in ("## Headline", "creator-level forecast", "Example plan", "Planner backtest",
                    "Are the ranges honest?", "Leakage disclosure"):
        assert section in rep
    assert "None creators" not in rep
    # the PDF report renders from eval_report.json alone, says "not run yet" for what is
    # missing and never prints a raw None or names a creator
    assert cli.main(["paper"]) == 0
    paper = (data_dir.parent / "reports" / "spend_it_right_report.html").read_text()
    paper = re.sub(r"data:image/[a-z]+;base64,[A-Za-z0-9+/=]+", "", paper)  # embedded screenshot
    for section in ("Summary", "1 · Data", "4.3 Are the 80% ranges honest?", "4.4 Test the plan",
                    "Where it fails", "not run yet"):
        assert section in paper
    assert "None" not in paper and "UC" not in paper and "cr_" in paper  # cr_ only in prose
    shutil.rmtree(tdir)


# ---------------------------------------------------------------- text model (OOF)
class Memoriser:
    """Returns the training label for any text it has seen, else the mean: a perfect
    leak detector. Out-of-fold predictions must never be a memorised label."""

    def fit(self, texts, y, sample_weight=None):
        self.seen = dict(zip(texts, y, strict=True))
        self.mean = float(np.mean(y))
        return self

    def predict(self, texts):
        return np.array([self.seen.get(t, self.mean) for t in texts])


def test_text_oof_never_sees_own_creator(data_dir, tmp_path):
    from sir.intel.data import load_frame
    from sir.intel.text_model import post_text, run_text_model

    df, _ = load_frame(data_dir / "features", use_topics=False)
    # make every title unique and tied to its creator, so memorising would be detectable
    df = df.copy()
    df["title"] = df["channel_id"] + " " + df["video_id"]
    cfg = {"learner": "x", "folds": 3}
    s = run_text_model(df, cfg, tmp_path / "text", learner_factory=Memoriser)
    out = pd.read_parquet(tmp_path / "text" / "text_pred.parquet").set_index("video_id")
    train = df[(df["split"] == "train") & df["y_lift"].notna()]
    oof = out.loc[train["video_id"], "text_pred"].to_numpy()
    # no OOF value equals the post's own label (it was never seen)
    assert not np.isclose(oof, train["y_lift"].to_numpy()).any()
    # OOF values are fold means: one distinct value per fold
    assert len(np.unique(oof.round(8))) == 3
    assert out["text_pred"].notna().all() and s["train_posts"] == len(train)
    assert "Short" in post_text(df.head(50)).str.cat() or "long video" in post_text(
        df.head(50)).str.cat()


def test_text_tfidf_learner_runs_and_feeds_training(data_dir, tmp_path):
    import shutil

    from sir.intel.data import feature_set, load_frame
    from sir.intel.text_model import run_text_model

    root = tmp_path / "root"
    shutil.copytree(data_dir / "features", root / "features")
    df, _ = load_frame(root / "features", use_topics=False)
    s = run_text_model(df, {"learner": "tfidf", "folds": 3, "save_models": True},
                       root / "models" / "text_v1")
    assert s["learner"] == "tfidf" and np.isfinite(s["oof_spearman"])
    assert (root / "models" / "text_v1" / "fold_0" / "tfidf.joblib").exists()
    df2, spec2 = load_frame(root / "features", use_topics=False)
    assert "text_pred" in feature_set(df2, spec2).numeric
