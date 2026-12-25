import sqlite3

import numpy as np
import pandas as pd
import pytest

from sir.audit.auditor import content_profile, creator_signals, robust_z, run_audit
from sir.config import load_yaml
from sir.plan.realloc import (
    allocate,
    backtest,
    posterior,
    reallocate,
    sigma_at,
    update_creators,
)
from sir.trend.scout import run_trend_scout, trend_frame, weekly_articles

from .synth import make_warehouse

FAST = {"num_boost_round": 200, "early_stopping_rounds": 20, "learning_rate": 0.1,
        "num_threads": 2}


# ------------------------------------------------------------------------ Trend Scout
def seasonal_wiki(weeks=200, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2022-01-03", periods=weeks * 7, freq="D")
    rows = []
    for niche, amp in (("a", 0.5), ("b", 0.3), ("c", 0.0)):
        for art in range(3):
            season = amp * np.sin(2 * np.pi * days.day_of_year / 365.25)
            lv = 7 + art + season + rng.normal(0, 0.05, len(days))
            rows.append(pd.DataFrame({"niche": niche, "article": f"{niche}{art}",
                                      "date": days, "views": np.expm1(lv).astype(int)}))
    return pd.concat(rows, ignore_index=True)


def test_trend_frame_has_no_future_in_features():
    piv = weekly_articles(seasonal_wiki(80))
    df = trend_frame(piv, (1, 4))
    last = df["week"].max()
    assert df.loc[df["week"] == last, "y"].isna().all()      # target is in the future
    assert df.loc[df["week"] == last, "mom_1"].notna().any()  # features are known
    # target for h equals the momentum feature h weeks later
    a = df[(df["niche"] == "a") & (df["h"] == 1)].set_index("week")
    w = a.index[60]
    assert a.loc[w, "y"] == pytest.approx(a.loc[w + pd.Timedelta(weeks=1), "mom_1"])


def test_trend_scout_beats_random_walk_on_seasonal_data(tmp_path):
    cfg = load_yaml("scout.yaml")["trend"] | {"test_weeks": 20, "cal_weeks": 20}
    lcfg = load_yaml("intel.yaml")["lgbm"] | FAST
    r = run_trend_scout(seasonal_wiki(), cfg, lcfg, tmp_path)
    h4 = r["by_horizon"]["4"]
    assert h4["T1_lgbm_cqr"]["mae"] < h4["T0_random_walk"]["mae"]
    assert 0.5 < h4["T1_lgbm_cqr"]["coverage"] <= 1.0
    assert (tmp_path / "outlook.parquet").exists()
    assert {o["direction"] for o in r["outlook_4w"]} <= {"rising", "falling",
                                                          "no clear change"}
    assert all("vs_all_niches_pct" in o for o in r["outlook_4w"])


# ---------------------------------------------------------------------------- Auditor
def test_robust_z_ignores_outliers():
    x = pd.Series([1.0] * 5 + [1.1] * 5 + [50.0])
    z = robust_z(x)
    assert z.iloc[-1] > 20 and z.iloc[:10].abs().max() < 2


def audit_tables(seed=0):
    con = make_warehouse(n_creators=30, n_videos=40, seed=seed)
    # one creator with almost no likes for its views
    con.execute("UPDATE videos SET like_count = view_count / 5000 WHERE channel_id = 'UC_3'")
    con.commit()
    from sir.audit.auditor import load_audit_tables
    return load_audit_tables(con)


def test_auditor_flags_low_engagement_without_accusing(tmp_path):
    t = audit_tables()
    cfg = load_yaml("scout.yaml")["audit"]
    c = creator_signals(t, cfg)
    row = c[c["channel_id"] == "UC_3"].iloc[0]
    assert row["low_engagement"] and row["z_like_rate"] < -3
    assert c["low_engagement"].sum() == 1
    r = run_audit(t, cfg, tmp_path)
    out = pd.read_parquet(tmp_path / "creator_audit.parquet")
    assert "channel_id" not in out and out["anon_id"].str.startswith("cr_").all()
    top = out.iloc[0]
    assert top["anon_id"] == row["anon_id"] and top["review"] != "no notes"
    text = " ".join(out["notes"]) + " ".join(map(str, r["examples"]))
    assert not any(w in text.lower() for w in ("fake", "fraud", "bot", "bought"))


def test_content_profile_shares():
    t = audit_tables()
    p = content_profile(t["videos"])
    assert p["sponsored_share"].between(0, 1).all()
    assert p["main_content_type"].notna().all()


def test_audit_cli_runs(tmp_path, monkeypatch):
    from sir import cli

    src = make_warehouse(n_creators=12, n_videos=30, seed=3)
    dst = sqlite3.connect(tmp_path / "warehouse.sqlite")
    src.backup(dst)
    dst.close()
    monkeypatch.setenv("SIR_DATA_DIR", str(tmp_path))
    assert cli.main(["audit"]) == 0
    assert (tmp_path / "models" / "audit_v1" / "metrics.json").exists()


# ----------------------------------------------------------------------- reallocation
def test_posterior_is_precision_weighted():
    m, t = posterior(10.0, 1.0, [12.0], [1.0])
    assert m == pytest.approx(11.0) and t == pytest.approx(np.sqrt(0.5))
    m2, _ = posterior(10.0, 1.0, [12.0], [100.0])  # noisy reading barely moves it
    assert 10.0 < m2 < 10.05


def test_sigma_shrinks_with_age():
    s = sigma_at([1, 3, 7, 30], {1.0: 0.7, 3.0: 0.45, 7.0: 0.3, 30.0: 0.0})
    assert list(s) == sorted(s, reverse=True) and s[-1] == 0


def plan_frame():
    return pd.DataFrame({
        "creator": ["cr_a", "cr_b", "cr_c"], "format": "long",
        "prior_p10": [9.0, 9.0, 9.0], "prior_p50": [10.0, 10.0, 10.0],
        "prior_p90": [11.0, 11.0, 11.0], "cost": [1000.0, 1000.0, 1000.0],
        "delivered": [1, 1, 1], "booked": [3, 3, 3], "max_posts": [5, 5, 5],
        "cancellable": [True, True, False]})


def test_reallocation_moves_budget_to_the_creator_doing_well():
    readings = pd.DataFrame({"creator": ["cr_a", "cr_b", "cr_c"], "age_days": [7, 7, 7],
                             "views": [np.expm1(11.5), np.expm1(8.5), np.expm1(10)]})
    cfg = load_yaml("scout.yaml")["realloc"]
    out = reallocate(plan_frame(), readings, 6000.0, None, cfg)
    ch = {r["creator"]: r["change"] for r in out["creators"]}
    assert ch["cr_a"] > 0 and ch["cr_b"] < 0
    assert ch["cr_c"] >= 0                        # not cancellable: keeps its 2 posts
    assert out["budget_used_after"] <= 6000.0
    assert out["simulation"]["p_new_beats_old"] > 0.7 and not out["keep_old_plan"]


def test_no_readings_keeps_a_fair_plan():
    cfg = load_yaml("scout.yaml")["realloc"]
    st = update_creators(plan_frame(), pd.DataFrame(columns=["creator", "age_days", "views"]),
                         None, cfg.get("sigma") or {1.0: 0.7, 30.0: 0.0}, cfg["s_post"])
    todo = allocate(st, 6000.0, cfg["s_post"])
    assert todo.tolist() == [2, 2, 2]


def test_realloc_backtest_on_synthetic_dataset():
    rng = np.random.default_rng(0)
    rows = []
    for c in range(80):
        level = rng.normal(10, 1)           # true creator level, unknown to the prior
        for k in range(6):
            rows.append({"channel_id": f"c{c}", "niche": f"n{c % 4}", "split": "test",
                         "label_source": "matured", "baseline": 10.0,
                         "published_at": pd.Timestamp("2026-06-01", tz="UTC")
                         + pd.Timedelta(days=7 * k),
                         "y_log_views": level + rng.normal(0, 0.4)})
    cfg = load_yaml("scout.yaml")["realloc"] | {"s_post": 0.4}
    r = backtest(pd.DataFrame(rows), cfg, n_campaigns=60)
    assert r["campaigns"] == 60
    assert r["median_gain_pct"] > 0 and r["share_campaigns_improved"] > 0.6
    assert r["oracle_median_gain_pct"] >= r["median_gain_pct"]
