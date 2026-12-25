"""Budget optimizer: how many posts to buy from which creators.

Uncertainty is simulated, not assumed away. Each scenario draws:
    creator level   c_j = m_j + tau_j * (sqrt(rho) * G_niche(j) + sqrt(1 - rho) * E_j)
    each post       log views = c_j + e,  e ~ N(0, s_post^2)
G is a shock shared by all creators of a niche (a Gaussian copula with the
correlation `rho` measured on the creator model's residuals), so a plan cannot hide
risk by stacking one niche. The k-th post by the same creator is worth decay^(k-1)
(audience overlap).

Objective over scenarios of total views T:
    (1 - risk) * mean(T) + risk * mean(worst 20% of T)
risk = 0 maximises expected views; risk = 1 maximises the bad-case outcome.

Search: greedy by objective gain per rupee under the budget and constraints
(max posts per creator, max budget share per creator), then a swap pass that tries
replacing each chosen post with a better one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TAIL = 0.2


def scenarios(c: pd.DataFrame, max_posts: int, rho: float, s_post: float, decay: float,
              n: int = 2000, seed: int = 0, noise_q=None) -> np.ndarray:
    """(n, creators, max_posts) views of each extra post, float32."""
    rng = np.random.default_rng(seed)
    niches, inv = np.unique(c["niche"].to_numpy(), return_inverse=True)
    g = rng.standard_normal((n, len(niches)))[:, inv]
    z = np.sqrt(rho) * g + np.sqrt(1 - rho) * rng.standard_normal((n, len(c)))
    level = c["m"].to_numpy()[None, :] + c["tau_adj"].to_numpy()[None, :] * z
    if noise_q:   # real post noise from training posts (see plan/calibrate.py)
        from sir.plan.calibrate import NOISE_PROBS
        e = np.interp(rng.random((n, len(c), max_posts)), NOISE_PROBS, np.asarray(noise_q))
    else:
        e = rng.normal(0, s_post, (n, len(c), max_posts))
    w = decay ** np.arange(max_posts)
    return (np.expm1(level[:, :, None] + e) * w[None, None, :]).astype(np.float32)


def objective(T: np.ndarray, risk: float) -> np.ndarray:
    """T: (n,) or (n, k) totals -> objective per column."""
    k = max(1, int(TAIL * T.shape[0]))
    worst = np.partition(T, k - 1, axis=0)[:k].mean(axis=0)
    return (1 - risk) * T.mean(axis=0) + risk * worst


def optimize(c: pd.DataFrame, budget: float, cfg: dict, risk: float | None = None,
             forced: dict | None = None, banned: set | None = None,
             V: np.ndarray | None = None, polish: bool = True) -> dict:
    """Greedy + swaps, then a polish pass: the best creators left out are each forced in
    (which can drop several cheaper posts at once, a move single swaps cannot make) and
    kept when the objective improves."""
    best = _optimize(c, budget, cfg, risk, forced, banned, V)
    n = cfg["optimizer"].get("polish_top", 0) if polish else 0
    if not n:
        return best
    pool, posts = best["_pool"], best["_posts"]
    val = (np.expm1(pool["m"]) / pool["cost"]).to_numpy()
    cap = cfg["optimizer"]["max_budget_share"] * budget
    order = [j for j in np.argsort(-val)
             if posts[j] == 0 and pool["cost"].iat[j] <= cap][:n]
    for j in order:
        f = dict(forced or {}) | {pool["creator"].iat[j]: 1}
        cand = _optimize(c, budget, cfg, risk, f, banned, best["_V"])
        if cand["objective"] > best["objective"] * (1 + 1e-4):
            best = cand
    return best


def _optimize(c: pd.DataFrame, budget: float, cfg: dict, risk: float | None = None,
              forced: dict | None = None, banned: set | None = None,
              V: np.ndarray | None = None) -> dict:
    """One greedy + swap run.
    c: arbitrated candidates (status, m, tau_adj, cost, niche, creator).
    forced: creator -> minimum posts; banned: creators never chosen.
    V: scenarios from an earlier call on the same pool (common random numbers make
    plan-to-plan differences exact rather than simulation noise)."""
    o = cfg["optimizer"]
    risk = o["risk"] if risk is None else risk
    kmax, share = o["max_posts_per_creator"], o["max_budget_share"]
    pool = c[c["status"] != "excluded"].reset_index(drop=True)
    if banned:
        pool = pool[~pool["creator"].isin(banned)].reset_index(drop=True)
    if pool.empty:
        raise ValueError("no eligible creators for this brief")
    if V is None:
        V = scenarios(pool, kmax, o["rho"], o["s_post"], o["decay"], o["scenarios"], o["seed"],
                      o.get("post_noise_quantiles"))
    cost = pool["cost"].to_numpy(float)
    cap_posts = np.minimum(kmax, np.floor(share * budget / cost)).astype(int)
    posts = np.zeros(len(pool), int)
    T = np.zeros(V.shape[0], np.float32)
    left = float(budget)
    for cr, k in (forced or {}).items():
        j = np.flatnonzero(pool["creator"].to_numpy() == cr)
        if not len(j):
            raise ValueError(f"{cr} is not an eligible creator")
        j = int(j[0])
        for _ in range(k):
            if posts[j] >= cap_posts[j] or cost[j] > left:
                break
            T += V[:, j, posts[j]]
            posts[j] += 1
            left -= cost[j]
    idx = np.arange(len(pool))
    base = objective(T, risk)
    while True:
        ok = (posts < cap_posts) & (cost <= left + 1e-6)
        if not ok.any():
            break
        js = idx[ok]
        gain = objective(T[:, None] + V[:, js, posts[js]], risk) - base
        ratio = gain / cost[js]
        b = int(np.argmax(ratio))
        if ratio[b] <= 0:
            break
        j = js[b]
        T += V[:, j, posts[j]]
        posts[j] += 1
        left -= cost[j]
        base = objective(T, risk)
    # swap pass: drop the last post of one creator, add the best affordable post instead
    forced_idx = {int(np.flatnonzero(pool["creator"].to_numpy() == cr)[0])
                  for cr in (forced or {})}
    for _ in range(o["swap_rounds"]):
        improved = False
        for j in idx[posts > 0]:
            if j in forced_idx:
                continue
            T0 = T - V[:, j, posts[j] - 1]
            room = left + cost[j]
            ok = ((posts < cap_posts) & (cost <= room + 1e-6))
            ok[j] = False
            if not ok.any():
                continue
            js = idx[ok]
            cand = objective(T0[:, None] + V[:, js, posts[js]], risk)
            b = int(np.argmax(cand))
            if cand[b] > base * (1 + 1e-4):
                k = js[b]
                posts[j] -= 1
                T = T0 + V[:, k, posts[k]]
                posts[k] += 1
                left = room - cost[k]
                base = objective(T, risk)
                improved = True
        if not improved:
            break
    chosen = posts > 0
    per = np.stack([V[:, j, :posts[j]].sum(axis=1) if posts[j] else np.zeros(V.shape[0])
                    for j in idx], axis=1)
    alloc = pool.loc[chosen, ["creator", "niche", "main_format", "cost", "adj_views_p10",
                              "adj_views_p50", "adj_views_p90", "audit_review",
                              "price_source"]].copy()
    alloc["posts"] = posts[chosen]
    alloc["spend"] = alloc["posts"] * alloc["cost"]
    q = np.quantile(per[:, chosen], [0.1, 0.5, 0.9], axis=0) if chosen.any() \
        else np.zeros((3, 0))
    alloc["views_p10"], alloc["views_p50"], alloc["views_p90"] = q.round()
    alloc = alloc.sort_values("spend", ascending=False)
    tq = np.quantile(T, [0.1, 0.5, 0.9])
    spent = float(budget - left)
    # value per rupee of the last item bought: the bar any creator must clear
    spend_each = posts[chosen] * cost[chosen]
    gain_each = per[:, chosen].mean(axis=0) / np.maximum(spend_each, 1)
    return {
        "budget": float(budget), "spent": round(spent), "unspent": round(left),
        "risk": risk, "creators": int(chosen.sum()), "posts": int(posts.sum()),
        "niches": alloc["niche"].value_counts().to_dict(),
        "total_views_p10_p50_p90": [round(float(x)) for x in tq],
        "expected_views": round(float(T.mean())),
        "objective": round(float(objective(T, risk))),
        "cost_per_1000_views_p50": round(1000 * spent / max(float(tq[1]), 1), 1),
        "bar_views_per_rupee": float(gain_each.min()) if len(spend_each) else None,
        "allocation": alloc.to_dict(orient="records"),
        "_posts": posts, "_pool": pool, "_V": V,
    }


def public(plan: dict) -> dict:
    """Plan without the internal arrays (for JSON / the co-pilot)."""
    return {k: v for k, v in plan.items() if not k.startswith("_")}
