"""Backtest the planner against how brands usually pick creators.

Each campaign is a 14-day start window in the test period. Candidates are creators
with a creator-forecast test window starting then; each can get one post. The price
is the rate card applied to the creator's usual views (their baseline, known at the
start), so every strategy pays the same prices. Strategies with the same budget:

  planner        the optimizer on the creator forecast (P10/P50/P90)
  most_followed  highest subscriber count first (the usual shortcut)
  most_viewed    highest recent typical views first
  random         average of many random orders
  oracle         knows the real outcome (the ceiling)

Outcome: real views of the creator's posts in the window (median label, log scale,
converted back), summed over the chosen creators.

Promise check (winner's curse): an optimizer picks the creators whose forecasts look
best, so their forecasts may be too high exactly where it matters. For the planner's
picks we compare the real total with the forecast it bought (sum of P50s) and count
how many picked creators landed in their own 80% range; the same ratio over the whole
pool is the reference. Subscriber counts are as of
collection, which slightly favours most_followed (stated in the report).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sir.plan.candidates import Z90, rate_card
from sir.plan.optimizer import optimize


def _greedy(order: np.ndarray, cost: np.ndarray, budget: float) -> np.ndarray:
    pick, left = np.zeros(len(cost), bool), budget
    for j in order:
        if cost[j] <= left:
            pick[j], left = True, left - cost[j]
    return pick


def run_plan_backtest(pred: pd.DataFrame, subscribers: pd.DataFrame, cfg: dict,
                      budget_fractions=(0.1, 0.25), min_candidates: int = 10,
                      random_orders: int = 50, seed: int = 0, window_days: int = 14) -> dict:
    rng = np.random.default_rng(seed)
    p = pred.merge(subscribers[["channel_id", "subscriber_count"]], on="channel_id", how="left")
    p["start"] = pd.to_datetime(p["anchor_time"]).dt.floor(f"{window_days}D")
    p = p.sort_values("anchor_time").groupby(["start", "channel_id"]).head(1)
    ocfg = {**cfg, "optimizer": {**cfg["optimizer"], "max_posts_per_creator": 1,
                                 "max_budget_share": 1.0, "risk": 0.0}}
    rows = []
    for start, g in p.groupby("start"):
        if len(g) < min_candidates:
            continue
        g = g.reset_index(drop=True)
        actual = np.expm1(g["baseline"] + g["c_lift"]).to_numpy()
        fmt = np.where(g["format_group"] == "short", "short", "long")
        cost = rate_card(np.expm1(g["baseline"]), fmt, cfg["rate_card"])
        cand = pd.DataFrame({
            "creator": g["anon_id"], "niche": g["niche"], "main_format": fmt, "cost": cost,
            "status": "eligible", "m": g["baseline"] + g["lift_p50"],
            "tau_adj": np.maximum((g["lift_p90"] - g["lift_p10"]) / (2 * Z90), 1e-3),
            "audit_review": "n/a", "price_source": "rate card"})
        for q in ("p10", "p50", "p90"):
            cand[f"adj_views_{q}"] = np.expm1(g["baseline"] + g[f"lift_{q}"])
        for frac in budget_fractions:
            budget = frac * cost.sum()
            plan = optimize(cand, budget, ocfg)
            chosen = cand["creator"].isin({a["creator"] for a in plan["allocation"]}).to_numpy()
            subs = g["subscriber_count"].fillna(-1).to_numpy()
            res = {
                "planner": chosen,
                "most_followed": _greedy(np.argsort(-subs, kind="stable"), cost, budget),
                "most_viewed": _greedy(np.argsort(-g["baseline"].to_numpy(), kind="stable"),
                                       cost, budget),
                "oracle": _greedy(np.argsort(-actual / cost), cost, budget),
            }
            row = {"start": str(start.date()), "budget_fraction": frac, "candidates": len(g)}
            p10, p50, p90 = (cand[f"adj_views_{q}"].to_numpy() for q in ("p10", "p50", "p90"))
            row["planner_promised"] = float(p50[chosen].sum())
            row["pool_promised"], row["pool_views"] = float(p50.sum()), float(actual.sum())
            inr = (actual >= p10) & (actual <= p90)
            row["planner_in_range"], row["planner_n"] = float(inr[chosen].sum()), int(chosen.sum())
            for k, pick in res.items():
                row[f"{k}_views"] = float(actual[pick].sum())
                row[f"{k}_spend"] = float(cost[pick].sum())
            rnd = [actual[_greedy(rng.permutation(len(g)), cost, budget)].sum()
                   for _ in range(random_orders)]
            row["random_views"] = float(np.mean(rnd))
            rows.append(row)
    if not rows:
        return {"campaigns": 0, "note": f"no start window with {min_candidates}+ candidates"}
    r = pd.DataFrame(rows)
    out = {"campaigns": len(r), "starts": int(r["start"].nunique()), "window_days": window_days,
           "note": ("same rate-card prices for every strategy; subscriber counts are as of "
                    "collection (slightly favours most_followed)"
                    + ("; start windows are shorter than the 30-day outcome, so neighbouring "
                       "campaigns share some posts and are not independent"
                       if window_days < 30 else ""))}
    for frac, x in r.groupby("budget_fraction"):
        strat = ["planner", "most_followed", "most_viewed", "random", "oracle"]
        tot = {s: x[f"{s}_views"].sum() for s in strat}
        out[f"budget_{int(frac * 100)}pct"] = {
            "campaigns": len(x),
            "total_views": {s: round(v) for s, v in tot.items()},
            "planner_vs_most_followed_pct": round(100 * (tot["planner"] / tot["most_followed"] - 1), 1),
            "planner_vs_most_viewed_pct": round(100 * (tot["planner"] / tot["most_viewed"] - 1), 1),
            "planner_vs_random_pct": round(100 * (tot["planner"] / tot["random"] - 1), 1),
            "planner_share_of_oracle": round(tot["planner"] / tot["oracle"], 3),
            "planner_beats_most_followed_share": round(float(
                (x["planner_views"] > x["most_followed_views"]).mean()), 3),
            "promise": {
                "planner_real_vs_promised": round(tot["planner"] / x["planner_promised"].sum(), 3),
                "pool_real_vs_promised": round(x["pool_views"].sum() / x["pool_promised"].sum(), 3),
                "planner_creators_in_80pct_range": round(
                    x["planner_in_range"].sum() / max(x["planner_n"].sum(), 1), 3),
                "planner_creators": int(x["planner_n"].sum())},
        }
    return out
