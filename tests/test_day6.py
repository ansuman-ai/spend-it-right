import json

import numpy as np
import pandas as pd
import pytest

from sir.config import load_yaml
from sir.intel.creator import residual_icc
from sir.plan.arbitration import arbitrate
from sir.plan.backtest import run_plan_backtest
from sir.plan.candidates import Z90, rate_card
from sir.plan.counterfactual import budget_curve, change_budget, price_sensitivity, why_not
from sir.plan.optimizer import objective, optimize


def cfg():
    c = load_yaml("plan.yaml")
    c["optimizer"].update(scenarios=800)
    return c


def candidates(n=30, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(9, 12, n)
    lift = rng.normal(0, 0.5, n)
    tau = rng.uniform(0.2, 0.6, n)
    c = pd.DataFrame({
        "creator": [f"cr_{i:03d}" for i in range(n)], "channel_id": [f"UC{i}" for i in range(n)],
        "niche": np.where(np.arange(n) % 3 == 0, "tech", np.where(np.arange(n) % 3 == 1,
                                                                    "beauty", "food")),
        "main_format": "long", "shorts_share": 0.0, "baseline": base, "hist_n": 20,
        "last_post": pd.Timestamp("2026-12-01", tz="UTC"),
        "log_views_p50": base + lift, "log_views_p10": base + lift - Z90 * tau,
        "log_views_p90": base + lift + Z90 * tau, "tau": tau, "forecast_source": "creator_model",
        "audit_review": "no notes", "audit_notes": "[]", "kids_share": 0.0,
        "trend_vs_niches_pct": 0.0, "trend_direction": "no clear change",
        "price_source": "rate card (assumed)"})
    for q in ("p10", "p50", "p90"):
        c[f"views_{q}"] = np.expm1(c[f"log_views_{q}"])
    c["cost"] = rate_card(np.expm1(base), c["main_format"], cfg()["rate_card"])
    return c


NOW = pd.Timestamp("2026-12-20", tz="UTC")


def arb(c, brief=None, evidence=None):
    return arbitrate(c, cfg(), evidence or {"trend_creator_spearman": 0.06}, brief, NOW)


# ------------------------------------------------------------------------ arbitration
def test_arbitration_rules():
    c = candidates()
    c.loc[0, ["audit_review", "audit_notes"]] = ["closer look advised",
                                                 json.dumps(["likes per view are low"])]
    c.loc[1, ["audit_review", "audit_notes"]] = ["minor note", json.dumps(["x"])]
    c.loc[2, "last_post"] = pd.Timestamp("2026-01-01", tz="UTC")
    c.loc[4, "kids_share"] = 0.9
    a = arb(c)
    assert a.loc[0, "status"] == "excluded" and a.loc[2, "status"] == "excluded"
    assert a.loc[4, "status"] == "excluded"
    assert a.loc[1, "tau_adj"] > c.loc[1, "tau"]
    # widening is mean-preserving: expected views fall by exactly the haircut, so a
    # flagged creator never gains from its wider range (log-normal mean exp(m + tau^2/2))
    mean = lambda m, t: np.exp(m + t**2 / 2)
    assert mean(a.loc[1, "m"], a.loc[1, "tau_adj"]) == pytest.approx(
        0.9 * mean(c.loc[1, "log_views_p50"], c.loc[1, "tau"]))
    assert arb(c, {"allow_flagged": True}).loc[0, "status"] != "excluded"
    assert (arb(c, {"niches": ["tech"]}).query("niche != 'tech'")["status"]
            == "excluded").all()


def test_cold_start_range_is_wider_but_expected_views_unchanged():
    c = candidates()
    c.loc[3, "forecast_source"] = "niche_prior"
    a = arb(c)
    assert a.loc[3, "tau_adj"] > c.loc[3, "tau"] and a.loc[3, "m"] < c.loc[3, "log_views_p50"]
    assert np.exp(a.loc[3, "m"] + a.loc[3, "tau_adj"] ** 2 / 2) == pytest.approx(
        np.exp(c.loc[3, "log_views_p50"] + c.loc[3, "tau"] ** 2 / 2))


def test_weak_trend_reports_conflict_but_does_not_move_forecast():
    c = candidates()
    c["trend_vs_niches_pct"] = -20.0
    weak = arb(c, evidence={"trend_creator_spearman": 0.06})
    assert np.allclose(weak["m"], c["log_views_p50"])
    d = json.loads(weak.loc[0, "decisions"])
    assert d[0]["rule"] == "trend" and "0.06" in d[0]["why"]
    strong = arb(c, evidence={"trend_creator_spearman": 0.6})
    assert (strong["m"] < c["log_views_p50"]).all()


# -------------------------------------------------------------------------- optimizer
def test_objective_blends_mean_and_bad_case():
    T = np.arange(100, dtype=float)
    assert objective(T, 0.0) == pytest.approx(49.5)
    assert objective(T, 1.0) == pytest.approx(9.5)


def test_optimizer_respects_budget_and_caps_and_picks_value():
    c = arb(candidates())
    conf = cfg()
    p = optimize(c, 300_000, conf)
    assert p["spent"] <= 300_000
    for a in p["allocation"]:
        assert a["posts"] <= conf["optimizer"]["max_posts_per_creator"]
        assert a["spend"] <= conf["optimizer"]["max_budget_share"] * 300_000 + 1
    chosen = {a["creator"] for a in p["allocation"]}
    ratio = (c["adj_views_p50"] / c["cost"]).set_axis(c["creator"])
    assert ratio[list(chosen)].mean() > ratio.mean()


def test_more_risk_aversion_raises_the_bad_case():
    c = arb(candidates(60, seed=3))
    lo = optimize(c, 500_000, cfg(), risk=0.0)
    hi = optimize(c, 500_000, cfg(), risk=1.0)
    assert hi["total_views_p10_p50_p90"][0] >= lo["total_views_p10_p50_p90"][0] * 0.99
    assert lo["expected_views"] >= hi["expected_views"] * 0.99


# --------------------------------------------------------------------- counterfactuals
def test_why_not_break_even_price_gets_creator_in():
    c = arb(candidates())
    conf = cfg()
    plan = optimize(c, 300_000, conf)
    chosen = {a["creator"] for a in plan["allocation"]}
    cap = conf["optimizer"]["max_budget_share"] * 300_000
    out_c = next(x for x in c.sort_values("adj_views_p50", ascending=False)["creator"]
                 if x not in chosen and c.set_index("creator").loc[x, "cost"] <= cap)
    w = why_not(c, plan, out_c, conf)
    if w["answer"].startswith("should be in"):  # greedy missed it; the offer must be better
        assert w["better_plan"]["objective"] > plan["objective"]
        return
    assert w["answer"].startswith("eligible")
    assert w["if_forced_in"]["objective_change"] <= 0
    price = w["would_make_the_plan_if"]["price_at_most"]
    cheaper = c.copy()
    cheaper.loc[cheaper["creator"] == out_c, "cost"] = price * 0.8
    p2 = optimize(cheaper, 300_000, conf)
    assert out_c in {a["creator"] for a in p2["allocation"]}


def test_why_not_excluded_names_the_rule():
    c = candidates()
    c.loc[0, ["audit_review", "audit_notes"]] = ["closer look advised", json.dumps(["n"])]
    c = arb(c)
    plan = optimize(c, 300_000, cfg())
    w = why_not(c, plan, "cr_000", cfg())
    assert w["answer"] == "excluded by a rule" and w["rule"]["rule"] == "audit_closer_look"


def test_budget_cut_and_curve():
    c = arb(candidates(60))
    conf = cfg()
    plan = optimize(c, 1_000_000, conf)
    cut = change_budget(c, plan, 600_000, conf)
    assert cut["views_after_p10_p50_p90"][1] < cut["views_before_p10_p50_p90"][1]
    assert cut["views_change_pct_p50"] > -40  # cutting 40% loses less than 40% of views
    assert cut["changes"]
    curve = budget_curve(c, plan, [250_000, 500_000, 1_000_000], conf)
    v = [x["views_p10_p50_p90"][1] for x in curve]
    assert v == sorted(v)
    assert curve[1]["extra_views_per_extra_1000_inr"] >= curve[2]["extra_views_per_extra_1000_inr"]
    s = price_sensitivity(c, plan, conf)
    assert 0 <= s["prices_noisy"]["same_creators_share"] <= 1


# ---------------------------------------------------------------------------- backtest
def test_residual_icc_detects_shared_shocks():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(200), 5)
    shared = rng.normal(0, 1, 200)[g]
    assert residual_icc(pd.Series(shared + rng.normal(0, 1, len(g))), pd.Series(g)) > 0.3
    assert residual_icc(pd.Series(rng.normal(0, 1, len(g))), pd.Series(g)) < 0.1


def test_plan_backtest_beats_random_with_informative_forecast():
    rng = np.random.default_rng(0)
    rows, subs = [], []
    for c in range(40):
        base = rng.uniform(9, 12)
        subs.append({"channel_id": f"UC{c}", "subscriber_count": int(np.expm1(base) * 10)})
        for k in range(4):
            true = rng.normal(0, 0.6)
            p50 = true + rng.normal(0, 0.3)  # informative forecast
            rows.append({"channel_id": f"UC{c}", "anon_id": f"cr_{c:03d}", "niche": "n",
                         "anchor_time": pd.Timestamp("2026-06-01") + pd.Timedelta(days=14 * k),
                         "baseline": base, "format_group": "long", "window_posts": 3,
                         "c_lift": true, "lift_p10": p50 - 0.5, "lift_p50": p50,
                         "lift_p90": p50 + 0.5})
    conf = cfg()
    r = run_plan_backtest(pd.DataFrame(rows), pd.DataFrame(subs), conf, (0.25,), 10)
    b = r["budget_25pct"]
    assert r["campaigns"] >= 3
    assert b["planner_vs_random_pct"] > 0 and b["planner_vs_most_followed_pct"] > 0
    assert b["planner_share_of_oracle"] <= 1.0
    # winner's curse is measured: picking the best-looking noisy forecasts means the picks
    # deliver less of their forecast than the pool does
    pr = b["promise"]
    assert pr["planner_creators"] > 0 and 0 <= pr["planner_creators_in_80pct_range"] <= 1
    assert pr["planner_real_vs_promised"] < pr["pool_real_vs_promised"]
