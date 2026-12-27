"""Speed-ups must not change plans: pruned search == scoring every candidate,
chunked scenarios == one big draw, cached plans are copies."""

import numpy as np
import pandas as pd
import pytest

from sir.plan import optimizer as O


def _brute(T, V, js, kk, risk, scale):
    val = (O.objective(T[:, None] + V[:, js, kk], risk) - O.objective(T, risk)) / scale
    b = int(np.argmax(val))
    return b, float(val[b])


@pytest.mark.parametrize("risk", [0.0, 0.3, 1.0])
def test_pruned_best_equals_brute_force_over_a_greedy_run(risk):
    rng = np.random.default_rng(1)
    n, C, k = 500, 120, 3
    V = np.expm1(rng.normal(8, 1.2, (n, C, k))).astype(np.float32)
    M = V.mean(axis=0, dtype=np.float64)
    tail = O._Tail(V)
    cost = rng.uniform(1e3, 5e4, C)
    T = np.zeros(n, np.float32)
    posts = np.zeros(C, int)
    for _ in range(40):   # the tail sum is updated incrementally between calls
        js = np.flatnonzero(posts < k)
        b, v = O._best(T, V, M, tail, js, posts[js], risk, cost[js])
        bb, vv = _brute(T, V, js, posts[js], risk, cost[js])
        assert b == bb and v == pytest.approx(vv, rel=1e-6)
        j = js[b]
        T = T + V[:, j, posts[j]]
        posts[j] += 1


def test_chunked_scenarios_match_one_draw():
    rng = np.random.default_rng(2)
    c = pd.DataFrame({"niche": rng.choice(list("abc"), 50), "m": rng.normal(9, 1, 50),
                      "tau_adj": rng.uniform(0.2, 1, 50)})
    a = O.scenarios(c, 3, 0.1, 0.9, 0.85, 1000, 0, chunk=1000)
    b = O.scenarios(c, 3, 0.1, 0.9, 0.85, 1000, 0, chunk=77)
    assert np.array_equal(a, b)


def test_plan_cache_returns_equal_independent_copies():
    rng = np.random.default_rng(3)
    C = 60
    c = pd.DataFrame({
        "creator": [f"cr_{i:03d}" for i in range(C)], "niche": rng.choice(list("ab"), C),
        "main_format": "long", "status": "eligible", "m": rng.normal(10, 1, C),
        "tau_adj": rng.uniform(0.2, 0.8, C), "audit_review": "none", "price_source": "rate card"})
    c["cost"] = 0.9 * np.expm1(c["m"])
    for q in ("p10", "p50", "p90"):
        c[f"adj_views_{q}"] = np.expm1(c["m"])
    cfg = {"optimizer": {"risk": 0.3, "max_posts_per_creator": 2, "max_budget_share": 0.3,
                         "rho": 0.1, "s_post": 0.9, "decay": 0.85, "scenarios": 300,
                         "seed": 0, "swap_rounds": 1, "polish_top": 2}}
    O.clear_caches()
    budget = float(c["cost"].sum() / 4)
    p1 = O.optimize(c, budget, cfg)
    p1["allocation"].clear()                       # a caller mutating its copy ...
    p2 = O.optimize(c, budget, cfg, risk=0.3)      # ... does not reach the cache; None == default
    O.clear_caches()
    p3 = O.optimize(c, budget, cfg)
    assert p2["allocation"] and p2["allocation"] == p3["allocation"]
    assert p2["total_views_p10_p50_p90"] == p3["total_views_p10_p50_p90"]
    assert not p2["_V"].flags.writeable            # shared scenarios are read-only
