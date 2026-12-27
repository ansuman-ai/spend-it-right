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


def test_paired_bootstrap_sees_a_real_gap_and_not_a_fake_one():
    import numpy as np
    import pandas as pd

    from sir.intel.evaluate import paired_mae_diff

    rng = np.random.default_rng(1)
    n = 3000
    y = rng.normal(size=n)
    d = pd.DataFrame({"y": y, "anon_id": rng.integers(0, 150, n),
                      "A_p50": y + rng.normal(0, 0.5, n),
                      "B_p50": y + rng.normal(0, 1.0, n),
                      "C_p50": y + rng.normal(0, 0.5, n)})
    assert paired_mae_diff(d, "A", "B")["ci95"][1] < 0
    same = paired_mae_diff(d, "A", "C")
    assert same["ci95"][0] < 0 < same["ci95"][1] and "no clear" in same["verdict"]


def test_report_renders_audit_llm_comparison_and_range_bias(tmp_path):
    import json

    import pandas as pd

    from sir.report import build_report

    m, f = tmp_path / "models", tmp_path / "features"
    (m / "intel_v1").mkdir(parents=True)
    (m / "audit_v1").mkdir()
    (m / "plans").mkdir()
    f.mkdir()
    row = {"n": 299, "mae": 1.03, "spearman": 0.1, "top10_precision": 0.1,
           "coverage": 0.86, "width": 3.8}
    (m / "intel_v1" / "evaluation.json").write_text(json.dumps({"llm_subset": {
        "n_test": 299, "overall": {"M2_lgbm_cqr": row, "B2_llm": row | {"coverage": 0.69}},
        "paired": [{"model": "M2_lgbm_cqr", "other": "B2_llm", "mae_diff": -0.005,
                    "ci95": [-0.05, 0.04], "clusters": 90,
                    "verdict": "M2_lgbm_cqr vs B2_llm: no clear difference"}]}}))
    pd.DataFrame({"anon_id": ["cr_a", "cr_b"], "review": ["no notes", "minor note"],
                  "main_content_type": ["gaming", "tech"], "low_engagement": [False, True]}
                 ).to_parquet(m / "audit_v1" / "creator_audit.parquet")
    k = "planner (rho, s_post from train)"
    (m / "plans" / "calibration.json").write_text(json.dumps({
        "s_post_train_estimate": {"s_post": 0.96, "pairs": 10, "by_format": {}},
        "portfolio": {"portfolios": 200, "creators_each": 20, "coverage_80": {k: 0.77},
                      "range_width_vs_p50": {k: 1.3}, "below_p10": {k: 0.2},
                      "above_p90": {k: 0.03},
                      "by_window": [{"start": "2026-11-05", "creators": 40,
                                     "real_total_vs_p50_median": 0.7}]}}))
    rep = build_report(m, f)[0]
    assert "1 no notes, 1 minor note" in rep and "low engagement 1" in rep
    assert "no clear difference" in rep and "the LLM's 69.0%" in rep
    assert "| 20.0% | 3.0% |" in rep and "| 2026-11-05 | 0.7" in rep
    assert "one-sided" in rep and "window starting 2026-11-05" in rep


def test_real_noise_shape_keeps_plan_totals_honest_when_normal_overstates():
    """Skewed post noise (long left tail): a normal curve with the same robust spread
    inflates totals; sampling the real distribution does not."""
    import numpy as np

    from sir.plan.calibrate import NOISE_PROBS, draw_noise, residual_summary

    rng = np.random.default_rng(0)
    r = -rng.gamma(1.5, 0.7, 20000)
    r -= np.median(r)
    s = residual_summary(r)
    assert s["mean_multiplier_if_normal"] > s["mean_multiplier_real"] + 0.2
    real = np.exp(rng.choice(r, 50000)).mean()
    drawn = np.exp(draw_noise(rng, 50000, 1.0, s["quantiles"])).mean()
    assert abs(drawn - real) / real < 0.05
    assert len(s["quantiles"]) == len(NOISE_PROBS)


def test_post_noise_uses_young_validation_posts_not_old_training_posts():
    """Old training posts carry late viral runs (long right tail); young 'val' posts do not.
    The plan-total noise must come from the young validation posts."""
    import numpy as np
    import pandas as pd

    from sir.plan.calibrate import VALIDATION_SPLITS, post_residuals, residual_summary

    rng = np.random.default_rng(0)
    rows = []
    for split, age, tail in (("train", 300, True), ("val", 90, False), ("test", 40, False)):
        for c in range(80):
            for i in range(9):
                y = 10 + rng.normal(0, 0.5) + (rng.exponential(2.5) if tail and i == 0 else 0)
                rows.append({"split": split, "channel_id": f"{split}{c}", "y_log_views": y,
                             "label_source": "matured", "age_at_fetch_days": age,
                             "published_at": pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)})
    df = pd.DataFrame(rows)
    old = residual_summary(post_residuals(df))
    young = residual_summary(post_residuals(df, 30, VALIDATION_SPLITS, max_age_days=120))
    assert young and young["n"] == 80 * 9
    assert old["mean_multiplier_real"] > young["mean_multiplier_real"] + 0.3
