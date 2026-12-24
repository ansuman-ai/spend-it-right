import numpy as np
import pandas as pd
import pytest

from sir.config import load_yaml
from sir.features.build import FEATURE_SPEC, build_dataset
from sir.features.history import creator_history
from sir.features.io import load_tables
from sir.features.labels import views_at_age
from sir.features.text import content_type, video_text_features
from sir.features.trend import niche_momentum

from .synth import make_warehouse

CFG = load_yaml("features.yaml")


@pytest.fixture(scope="module")
def tables():
    con = make_warehouse()
    t = load_tables(con)
    con.close()
    return t


@pytest.fixture(scope="module")
def dataset(tables):
    return build_dataset(tables, CFG)


# ---------------------------------------------------------------- text
@pytest.mark.parametrize("title,expected", [
    ("How to apply sunscreen", "tutorial"),
    ("iPhone 17 vs Pixel 10", "comparison"),
    ("Honest review: new serum", "review"),
    ("सनस्क्रीन कैसे लगाएं", "tutorial"),
    ("Unboxing the new laptop", "unboxing"),
    ("Random title", "other"),
])
def test_content_type(title, expected):
    assert content_type(title) == expected


def test_sponsor_and_short_detection():
    v = pd.DataFrame({
        "title": ["Morning routine #ad", "Quick tip #shorts", "Long talk", "Thanks!"],
        "description": ["", "", "Use code GLOW20 for 20% off", "Paid partnership with X"],
        "tags_json": ["[]"] * 4,
        "duration_s": [600, 150, 1200, 50],
        "has_paid_placement": [None, None, None, 0],
        "caption": [0] * 4, "definition": ["hd"] * 4, "made_for_kids": [0] * 4,
        "was_live": [0] * 4,
    })
    f = video_text_features(v)
    assert f["sponsored"].tolist() == [1, 0, 1, 1]
    assert f["is_short"].tolist() == [0, 1, 0, 1]  # 150s with #shorts; 50s always short


# ---------------------------------------------------------------- history
def _toy_creator():
    t0 = pd.Timestamp("2026-01-01", tz="UTC")
    days = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    return pd.DataFrame({
        "published_at": [t0 + pd.Timedelta(days=d) for d in days],
        "log_views": np.arange(10, dtype=float),
        "like_rate": 0.05, "comment_rate": 0.001,
        "sponsored": [False] * 10,
        "format_group": ["long"] * 10,
        "content_type": ["review", "vlog"] * 5,
    })


def test_history_respects_gap_and_window():
    g = _toy_creator()
    h = creator_history(g, gap_days=28, window=3, trend_window=2, sponsor_window=50)
    # post at day 90 -> history = posts before day 62 -> days 0..60 = 7 posts
    assert h.loc[9, "hist_n"] == 7
    assert h.loc[9, "hist_median"] == np.median([4, 5, 6])  # last 3 of history
    assert h.loc[9, "hist_trend"] == np.median([5, 6]) - 5
    # post at day 20 has nothing 28+ days earlier
    assert h.loc[2, "hist_n"] == 0 and np.isnan(h.loc[2, "hist_median"])
    # same content type (vlog = odd rows) in history of row 9: rows 1,3,5
    assert h.loc[9, "type_hist_n"] == 3
    assert h.loc[9, "type_hist_median"] == np.median([1, 3, 5])
    # cadence counts all earlier posts, including the last 28 days
    assert h.loc[9, "days_since_prev"] == 10
    assert h.loc[9, "posts_30d"] == 3  # days 60, 70, 80 (window includes exactly 30 days back)


def test_history_is_order_independent():
    g = _toy_creator()
    a = creator_history(g, gap_days=28, window=3, trend_window=2, sponsor_window=50)
    b = creator_history(g.sample(frac=1, random_state=1), gap_days=28, window=3,
                        trend_window=2, sponsor_window=50)
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


# ---------------------------------------------------------------- leakage
FEATURE_COLS = FEATURE_SPEC["numeric"] + FEATURE_SPEC["categorical"]


def test_features_ignore_outcomes_inside_gap_and_future(tables, dataset):
    """Changing views/likes of any post published after t - gap must not change
    the features of the post at t. This is the core leakage guarantee."""
    df, _ = dataset
    rng = np.random.default_rng(7)
    gap = pd.Timedelta(days=CFG["history"]["gap_days"])
    targets = df[df["hist_n"] >= 5].sample(15, random_state=3)
    for _, row in targets.iterrows():
        v2 = tables.videos.copy()
        future = (v2["channel_id"] == row["channel_id"]) & (
            v2["published_at"] >= row["published_at"] - gap)
        v2.loc[future, "view_count"] = rng.integers(1, 10**8, future.sum())
        v2.loc[future, "like_count"] = rng.integers(0, 10**6, future.sum())
        df2, _ = build_dataset(type(tables)(v2, tables.snapshots, tables.wiki), CFG)
        a = df.set_index("video_id").loc[row["video_id"], FEATURE_COLS]
        b = df2.set_index("video_id").loc[row["video_id"], FEATURE_COLS]
        pd.testing.assert_series_equal(a, b, check_names=False)


def test_trend_ignores_same_day_and_future(tables):
    w = tables.wiki
    base = niche_momentum(w)
    cutoff = pd.Timestamp("2026-06-01")
    w2 = w.copy()
    w2.loc[w2["date"] >= cutoff, "views"] = 10**7  # future spike, including day d itself
    changed = niche_momentum(w2)
    a = base[base["date"] <= cutoff].reset_index(drop=True)
    b = changed[changed["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_no_post_time_fields_in_features():
    banned = {"view_count", "like_count", "comment_count", "log_views", "like_rate",
              "subscriber_count", "stats_fetched_at", "y_log_views", "y_lift"}
    assert banned.isdisjoint(FEATURE_COLS)


# ---------------------------------------------------------------- splits & labels
def test_splits_are_ordered_with_embargo(dataset):
    df, _spec = dataset
    emb = pd.Timedelta(days=CFG["split"]["embargo_days"])
    tr = df[df["split"] == "train"]["published_at"]
    va = df[df["split"] == "val"]["published_at"]
    te = df[df["split"] == "test"]["published_at"]
    assert len(tr) and len(va) and len(te)
    assert tr.max() + emb <= va.min()
    assert va.max() + emb <= te.min()
    assert not df.loc[df["split"].isin(["train", "val", "test"]), "eligible"].eq(False).any()


def test_labels(dataset):
    df, spec = dataset
    el = df[df["eligible"]]
    t = CFG["target"]
    lo = t["min_adjust_age_days"] if spec["label_mode"] == "age_adjusted" else t["min_age_days"]
    assert (el["age_at_fetch_days"] >= lo).all()
    np.testing.assert_allclose(el["y_lift"], el["y_log_views"] - el["baseline"])
    assert set(el["label_source"]) <= {"matured", "adjusted"}
    mat = el["label_source"] == "matured"
    assert (el.loc[mat, "age_at_fetch_days"] >= t["min_age_days"]).all()
    assert (el.loc[mat, "label_weight"] == 1).all()
    assert df["y_log_views_d3"].notna().sum() > 0


def test_matured_mode_keeps_old_labels(tables):
    cfg = {**CFG, "target": {**CFG["target"], "mode": "matured"}}
    df, spec = build_dataset(tables, cfg)
    el = df[df["eligible"]]
    assert spec["label_mode"] == "matured"
    assert (el["age_at_fetch_days"] >= CFG["target"]["min_age_days"]).all()


# ---------------------------------------------------------------- growth curves
def _growth_fixture(n=400, seed=0):
    """Videos whose log views grow as 0.5*log(age+1); snapshots at several ages."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2026-10-01", tz="UTC")
    vids, snaps = [], []
    for i in range(n):
        pub = t0 + pd.Timedelta(days=float(rng.uniform(0, 60)))
        fmt = "short" if i % 2 else "long"
        k = 0.8 if fmt == "short" else 0.5
        base = rng.normal(9, 1)
        for a in (0.3, 1.2, 2.5, 4, 6, 9, 13, 20):
            snaps.append((f"v{i}", pub + pd.Timedelta(days=a), np.expm1(base + k * np.log1p(a))))
        fetch = pub + pd.Timedelta(days=float(np.exp(rng.uniform(np.log(3), np.log(400)))))
        age = (fetch - pub).days
        vids.append((f"v{i}", pub, fetch, fmt, np.expm1(base + k * np.log1p(age)), base))
    v = pd.DataFrame(vids, columns=["video_id", "published_at", "stats_fetched_at",
                                    "format_group", "view_count", "base"])
    s = pd.DataFrame(snaps, columns=["video_id", "captured_at", "view_count"])
    # like the real code: log views minus the creator's baseline, plus post-level noise
    rel = pd.Series(np.log1p(v["view_count"]) - v["base"] + rng.normal(0, 0.3, len(v)),
                    index=v.index)
    return v, s, rel


def test_growth_curve_recovers_shape_from_snapshots():
    from sir.features.growth import fit_growth_curve

    v, s, rel = _growth_fixture(n=1000)
    curve = fit_growth_curve(s, v, rel, min_n=20)
    for fmt, k in (("short", 0.8), ("long", 0.5)):
        ages = [3.0, 10.0, 100.0, 200.0]  # the far end of the range is the noisiest
        got = curve.offset(ages, [fmt] * 4)
        want = k * (np.log1p(ages) - np.log1p(30))
        np.testing.assert_allclose(got, want, atol=0.1)
        assert curve.sources[fmt][3] == "snapshots"  # 2-3 days: within-video data
    assert curve.offset([30.0], ["short"])[0] == pytest.approx(0)


def test_growth_curve_is_monotone_and_roundtrips():
    from sir.features.growth import GrowthCurve, fit_growth_curve

    v, s, rel = _growth_fixture(seed=1)
    curve = fit_growth_curve(s, v, rel, min_n=20)
    ages = np.geomspace(0.5, 400, 60)
    for fmt in ("short", "long"):
        off = curve.offset(ages, [fmt] * len(ages))
        assert (np.diff(off) >= -1e-9).all()
    again = GrowthCurve.from_json(curve.to_json())
    np.testing.assert_allclose(again.offset(ages, ["long"] * 60),
                               curve.offset(ages, ["long"] * 60), atol=1e-3)


def test_views_at_age_interpolates():
    t0 = pd.Timestamp("2026-12-01", tz="UTC")
    snaps = pd.DataFrame({
        "video_id": ["a", "a", "b"],
        "captured_at": [t0 + pd.Timedelta(days=2), t0 + pd.Timedelta(days=4),
                        t0 + pd.Timedelta(days=30)],
        "view_count": [99, 9999, 5],
    })
    pub = pd.Series([t0, t0], index=["a", "b"])
    out = views_at_age(snaps, pub, 3)
    assert set(out.index) == {"a"}  # b has no bracketing pair
    assert out["a"] == pytest.approx((np.log1p(99) + np.log1p(9999)) / 2)


def test_parallel_history_matches_serial():
    from sir.features.history import history_features

    rng = np.random.default_rng(1)
    rows = 60 * 40
    t0 = pd.Timestamp("2025-01-01", tz="UTC")
    v = pd.DataFrame({
        "channel_id": np.repeat([f"c{i}" for i in range(60)], 40),
        "published_at": t0 + pd.to_timedelta(rng.uniform(0, 400, rows), unit="D"),
        "log_views": rng.normal(10, 1, rows), "like_rate": 0.04, "comment_rate": 0.002,
        "sponsored": rng.random(rows) < 0.2,
        "format_group": rng.choice(["long", "short"], rows),
        "content_type": rng.choice(["review", "vlog"], rows),
    })
    cfg = CFG["history"]
    pd.testing.assert_frame_equal(history_features(v, cfg, n_jobs=1),
                                  history_features(v, cfg, n_jobs=4))


def test_embed_and_topics_pipeline(dataset, tmp_path):
    from sir.features.embed import load_embeddings, run_embed
    from sir.features.topics import run_topics

    df, _ = dataset

    def fake_encoder(texts, model_name, batch_size):
        assert all(t.startswith("passage: ") for t in texts)
        rng = np.random.default_rng(len(texts))
        # two clear clusters: beauty vs tech titles
        centers = {True: np.ones(8), False: -np.ones(8)}
        return np.stack([centers["sun" in t.lower() or "skin" in t.lower()]
                         + rng.normal(0, 0.05, 8) for t in texts]).astype(np.float16)

    path = tmp_path / "emb.parquet"
    first = run_embed(df.iloc[:100], path, "fake", 32, encoder=fake_encoder)
    second = run_embed(df, path, "fake", 32, encoder=fake_encoder)
    assert first == {"embedded": 100, "total": 100}
    assert second == {"embedded": len(df) - 100, "total": len(df)}  # incremental

    emb = load_embeddings(path, df["video_id"])
    out = run_topics(df, emb, tmp_path, n_clusters=2, top_n=5)
    assert out["assigned"] == len(df)
    topics = pd.read_parquet(tmp_path / "topics_v1.parquet")
    assert topics["topic_id"].nunique() == 2


def test_cli_features_end_to_end(tmp_path, monkeypatch):
    import json
    import sqlite3

    from sir import cli

    src = make_warehouse()
    monkeypatch.setenv("SIR_DATA_DIR", str(tmp_path))
    dst = sqlite3.connect(tmp_path / "warehouse.sqlite")
    src.backup(dst)
    dst.close()
    assert cli.main(["features"]) == 0
    report = json.loads((tmp_path / "features" / "report_v1.json").read_text())
    assert report["eligible_rows"] > 0 and report["creators"] == 4
    assert (tmp_path / "features" / "dataset_v1.parquet").exists()


def test_split_survives_recent_heavy_data():
    """Most posts in the last 2 months (daily posters): every split must be non-empty,
    ordered, separated by the embargo, with test ~= its share of eligible rows."""
    from sir.features.splits import assign_split

    rng = np.random.default_rng(0)
    now = pd.Timestamp("2026-12-01", tz="UTC")
    old = now - pd.to_timedelta(rng.uniform(60, 900, 2000), unit="D")
    recent = now - pd.to_timedelta(rng.uniform(0, 60, 8000), unit="D")
    pub = pd.Series(np.concatenate([old, recent]))
    eligible = pd.Series(True, index=pub.index)
    split, _ = assign_split(pub, eligible, [0.70, 0.15, 0.15], 28)
    emb = pd.Timedelta(days=28)
    tr, va, te = (pub[split == s] for s in ("train", "val", "test"))
    assert len(tr) and len(va) and len(te)
    assert tr.max() + emb <= va.min() and va.max() + emb <= te.min()
    assert abs(len(te) / len(pub) - 0.15) < 0.01


def test_adjusted_labels_only_where_curve_has_data():
    from sir.features.growth import EDGES, GrowthCurve
    from sir.features.labels import primary_labels

    n = len(EDGES) - 1
    src = ["none"] * 5 + ["cross_section"] * (n - 5)   # nothing below EDGES[5] = 5 days
    curve = GrowthCurve(EDGES, {"long": np.linspace(0, 3, len(EDGES))}, {"long": src})
    assert curve.valid_from("long") == 5.0
    t0 = pd.Timestamp("2026-12-01", tz="UTC")
    ages = [3.5, 6.0, 40.0]
    v = pd.DataFrame({"published_at": [t0] * 3,
                      "stats_fetched_at": [t0 + pd.Timedelta(days=a) for a in ages],
                      "view_count": [1000, 1000, 1000], "format_group": ["long"] * 3})
    out = primary_labels(v, pd.Series([5.0] * 3), CFG["target"], curve)
    assert pd.isna(out["label_source"].iloc[0])
    assert out["label_source"].iloc[1:].tolist() == ["adjusted", "matured"]
    assert np.isnan(out["y_lift"].iloc[0]) and out["y_lift"].iloc[1:].notna().all()


def test_split_boundaries_come_from_measured_labels():
    from sir.features.splits import assign_split

    pub = pd.Series(pd.date_range("2025-01-01", periods=400, freq="D", tz="UTC"))
    eligible = pd.Series(True, index=pub.index)
    measured = pd.Series(True, index=pub.index)
    measured.iloc[-30:] = False          # newest month: growth-curve labels only
    split, b = assign_split(pub, eligible, [0.7, 0.15, 0.15], 28, bound_on=measured)
    assert (split.iloc[-30:] == "test_recent").all()
    assert (split[measured] != "test_recent").all()
    assert pd.Timestamp(b["test_end"]) < pub.iloc[-30]  # boundaries ignore the newest month
