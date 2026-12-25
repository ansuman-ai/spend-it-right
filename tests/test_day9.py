import numpy as np
import pandas as pd

from sir.plan.calibrate import (
    estimate_s_post,
    portfolio_coverage,
    posts_with_forecast,
    run_plan_calibration,
    single_post_coverage,
)

Z90 = 1.2815515655446004


def world(seed=0, s_post=0.8, tau=0.5, rho=0.2, creators=150, extra_noise=0.0):
    """Creators with a known level per 30-day window; posts scatter by s_post. The forecast
    knows m (the expected level) and tau, exactly as the optimizer assumes."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2025-01-01")
    niches = rng.integers(0, 5, creators)
    base = rng.normal(9, 1.2, creators)
    posts, preds = [], []
    for w in range(12):                      # 12 windows of 30 days; last 3 are test
        split = "test" if w >= 9 else "train"
        zn = rng.standard_normal(5)
        for c in range(creators):
            level = base[c] + tau * (np.sqrt(rho) * zn[niches[c]]
                                     + np.sqrt(1 - rho) * rng.standard_normal())
            anchor = t0 + pd.Timedelta(days=30 * w)
            for k in range(rng.integers(2, 5)):
                posts.append({"channel_id": f"ch{c}", "split": split, "format_group": "long",
                              "published_at": anchor + pd.Timedelta(days=int(rng.integers(0, 29))),
                              "label_source": "matured",
                              "y_log_views": level + rng.normal(0, s_post + extra_noise)})
            if split == "test":
                half = Z90 * tau
                preds.append({"channel_id": f"ch{c}", "anon_id": f"cr_{c}", "niche": str(niches[c]),
                              "anchor_time": anchor, "baseline": base[c], "format_group": "long",
                              "lift_p10": -half, "lift_p50": 0.0, "lift_p90": half})
    return pd.DataFrame(posts), pd.DataFrame(preds)


def test_s_post_is_recovered_from_training_pairs():
    df, _ = world(s_post=0.8)
    est = estimate_s_post(df)
    assert abs(est["s_post"] - 0.8) < 0.08 and est["pairs"] > 1000


def test_single_post_coverage_is_80pct_with_the_true_noise_and_too_low_without():
    df, pred = world(s_post=0.8)
    posts = posts_with_forecast(df, pred)
    cov = single_post_coverage(posts, [0.0, 0.8])
    assert abs(cov["0.80"] - 0.8) < 0.04
    assert cov["0.00"] < 0.6


def test_portfolio_total_covers_when_the_model_is_right():
    df, pred = world(s_post=0.8, rho=0.3, seed=1)
    posts = posts_with_forecast(df, pred)
    r = portfolio_coverage(posts, {"right": (0.3, 0.8), "no_noise": (0.3, 0.0)},
                           portfolios=40, scenarios=600)
    assert r["windows"] >= 3
    assert 0.65 <= r["coverage_80"]["right"] <= 0.95
    assert r["coverage_80"]["no_noise"] < r["coverage_80"]["right"]


def test_run_plan_calibration_recommends_the_training_estimate():
    df, pred = world(s_post=0.6, extra_noise=0.0, seed=2)
    r = run_plan_calibration(df, pred, rho=0.2, s_post_config=0.7)
    assert abs(r["recommended_s_post"] - 0.6) < 0.08
    assert "portfolio" in r and r["test_posts"] > 0
