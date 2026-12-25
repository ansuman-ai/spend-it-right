"""Counterfactuals the co-pilot answers with numbers:
  why_not(creator)      why a creator is not in the plan, and what would change that
  change_budget(new)    re-plan at another budget and list what changes
  budget_curve(budgets) views at several budgets (where extra money stops paying)
  price_sensitivity     how the plan moves if prices are off by +-x%
Every answer re-runs the optimizer with the same scenarios, so differences are exact.
"""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np
import pandas as pd

from sir.plan.optimizer import optimize, public


def _alloc_map(plan: dict) -> dict:
    return {a["creator"]: a["posts"] for a in plan["allocation"]}


def why_not(c: pd.DataFrame, plan: dict, creator: str, cfg: dict) -> dict:
    row = c[c["creator"] == creator]
    if row.empty:
        return {"creator": creator, "answer": "not in the candidate list (not collected, "
                "or too little history)"}
    r = row.iloc[0]
    base = {"creator": creator, "niche": r["niche"],
            "forecast_views_p10_p50_p90": [int(r["adj_views_p10"]), int(r["adj_views_p50"]),
                                           int(r["adj_views_p90"])],
            "cost_per_post": float(r["cost"]), "price_source": r["price_source"],
            "decisions": json.loads(r["decisions"])}
    if creator in _alloc_map(plan):
        return base | {"answer": f"already in the plan with {_alloc_map(plan)[creator]} post(s)"}
    if r["status"] == "excluded":
        return base | {"answer": "excluded by a rule", "rule": base["decisions"][-1]}
    cap = cfg["optimizer"]["max_budget_share"] * plan["budget"]
    if r["cost"] > cap:
        return base | {"answer": f"one post costs more than the per-creator cap "
                       f"({cfg['optimizer']['max_budget_share']:.0%} of the budget = "
                       f"Rs {cap:,.0f})", "rule": {"rule": "budget_share_cap"}}
    forced = optimize(c, plan["budget"], cfg, plan["risk"], forced={creator: 1},
                      V=plan["_V"])
    before, after = _alloc_map(plan), _alloc_map(forced)
    dropped = {k: before[k] - after.get(k, 0) for k in before if after.get(k, 0) < before[k]}
    d_exp = forced["expected_views"] - plan["expected_views"]
    d_obj = forced["objective"] - plan["objective"]
    if d_obj > 0:  # the greedy search missed a better plan: say so and offer it
        return base | {"answer": "should be in: adding it improves the plan (the search "
                       "missed it)", "if_forced_in": {"objective_change": d_obj,
                                                      "expected_views_change": d_exp},
                       "better_plan": public(forced)}
    d_p10 = forced["total_views_p10_p50_p90"][0] - plan["total_views_p10_p50_p90"][0]
    bar = plan["bar_views_per_rupee"] or 0
    own = float(r["adj_views_p50"]) / float(r["cost"])
    return base | {
        "answer": "eligible, but the plan is better without it (risk-adjusted views)",
        "views_per_rupee": round(own, 3), "plan_bar_views_per_rupee": round(bar, 3),
        "if_forced_in": {"objective_change": d_obj, "expected_views_change": d_exp,
                         "p10_views_change": d_p10,
                         "posts_dropped": dropped},
        "would_make_the_plan_if": {
            "price_at_most": float(np.floor(r["adj_views_p50"] / bar / 100) * 100) if bar else None,
            "or_views_p50_at_least": int(np.ceil(bar * r["cost"])) if bar else None},
    }


def change_budget(c: pd.DataFrame, plan: dict, new_budget: float, cfg: dict) -> dict:
    new = optimize(c, new_budget, cfg, plan["risk"], V=plan["_V"])
    a, b = _alloc_map(plan), _alloc_map(new)
    changes = [{"creator": k, "posts_before": a.get(k, 0), "posts_after": b.get(k, 0)}
               for k in sorted(set(a) | set(b)) if a.get(k, 0) != b.get(k, 0)]
    pb, pn = plan["total_views_p10_p50_p90"], new["total_views_p10_p50_p90"]
    return {"budget_before": plan["budget"], "budget_after": new_budget,
            "views_before_p10_p50_p90": pb, "views_after_p10_p50_p90": pn,
            "views_change_pct_p50": round(100 * (pn[1] / max(pb[1], 1) - 1), 1),
            "budget_change_pct": round(100 * (new_budget / plan["budget"] - 1), 1),
            "cost_per_1000_views_before": plan["cost_per_1000_views_p50"],
            "cost_per_1000_views_after": new["cost_per_1000_views_p50"],
            "changes": changes, "plan": public(new)}


def budget_curve(c: pd.DataFrame, plan: dict, budgets, cfg: dict) -> list[dict]:
    out = []
    for b in budgets:
        p = optimize(c, b, cfg, plan["risk"], V=plan["_V"])
        out.append({"budget": b, "views_p10_p50_p90": p["total_views_p10_p50_p90"],
                    "creators": p["creators"], "cost_per_1000_views": p["cost_per_1000_views_p50"]})
    for prev, cur in pairwise(out):
        db = cur["budget"] - prev["budget"]
        cur["extra_views_per_extra_1000_inr"] = round(
            1000 * (cur["views_p10_p50_p90"][1] - prev["views_p10_p50_p90"][1]) / db, 1)
    return out


def price_sensitivity(c: pd.DataFrame, plan: dict, cfg: dict, pct: float = 0.2) -> dict:
    """Prices are assumed: how stable is the plan if they are off?"""
    base = set(_alloc_map(plan))
    out = {}
    for name, f in (("prices_lower", 1 - pct), ("prices_higher", 1 + pct)):
        cc = c.assign(cost=c["cost"] * f)
        p = optimize(cc, plan["budget"], cfg, plan["risk"], V=plan["_V"])
        s = set(_alloc_map(p))
        out[name] = {"factor": f, "views_p50": p["total_views_p10_p50_p90"][1],
                     "same_creators_share": round(len(base & s) / max(len(base | s), 1), 3)}
    # random noise per creator: prices are wrong in different directions
    rng = np.random.default_rng(1)
    cc = c.assign(cost=c["cost"] * np.exp(rng.normal(0, pct, len(c))))
    p = optimize(cc, plan["budget"], cfg, plan["risk"], V=plan["_V"])
    s = set(_alloc_map(p))
    out["prices_noisy"] = {"sd": pct, "views_p50": p["total_views_p10_p50_p90"][1],
                           "same_creators_share": round(len(base & s) / max(len(base | s), 1), 3)}
    return out
