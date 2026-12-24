import json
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
