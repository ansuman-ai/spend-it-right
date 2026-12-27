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

Speed (exact, same plan): every step needs the best of ~1,500 candidates, and the
bad-case term needs a partial sort per candidate. Adding views v to totals T can raise
mean(worst 20% of T+v) by at most the mean of v over T's current worst 20%, so
    gain <= (1 - risk) * mean(v) + risk * mean(v over T's worst scenarios),
which is cheap. Candidates are scored exactly in order of that bound and the search
stops once no remaining bound can beat the best exact score.
"""

from __future__ import annotations

import copy
import hashlib
import threading
import time as _time
from collections import OrderedDict

import numpy as np
import pandas as pd

from sir import progress

TAIL = 0.2

# Caches (the hosted demo runs on a small CPU with 512 MB). Scenarios depend only on the
# pool's forecasts and the optimizer settings, so every session shares one read-only
# copy (2,000 x 1,500 creators x 3 posts is ~35 MB); plans are pure functions of their
# inputs, so a repeated request (the brief every visitor starts with) is answered at once.
_LOCK = threading.Lock()
_SCEN: OrderedDict = OrderedDict()
_PLANS: OrderedDict = OrderedDict()
_SCEN_MAX, _PLANS_MAX = 4, 48
_PLAN_COLS = ["creator", "status", "m", "tau_adj", "cost", "niche", "main_format",
              "adj_views_p10", "adj_views_p50", "adj_views_p90", "audit_review", "price_source"]


def _fp(*parts) -> str:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        if isinstance(p, pd.DataFrame):
            h.update(pd.util.hash_pandas_object(p, index=False).to_numpy().tobytes())
        elif isinstance(p, np.ndarray):
            h.update(repr((p.shape, p.dtype)).encode())
            h.update(np.ascontiguousarray(p.reshape(p.shape[0], -1)[::97, ::13]).tobytes())
        else:
            h.update(repr(p).encode())
    return h.hexdigest()


def _cache_get(cache: OrderedDict, key):
    with _LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return None


def _cache_put(cache: OrderedDict, key, value, maxsize: int):
    with _LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > maxsize:
            cache.popitem(last=False)


def clear_caches() -> None:
    with _LOCK:
        _SCEN.clear()
        _PLANS.clear()


def shared_scenarios(pool: pd.DataFrame, o: dict) -> np.ndarray:
    """scenarios() for this pool and settings, computed once and shared read-only."""
    args = (o["max_posts_per_creator"], o["rho"], o["s_post"], o["decay"], o["scenarios"],
            o["seed"], o.get("post_noise_quantiles"))
    key = _fp(pool[["m", "tau_adj", "niche"]], args)
    V = _cache_get(_SCEN, key)
    what = (f"{o['scenarios']:,} futures for {len(pool):,} creators; creators in one niche "
            f"rise and fall together (correlation {o['rho']:.2f})")
    if V is None:
        progress.report("simulate", "Simulating possible futures", what)
        V = scenarios(pool, *args[:-1], noise_q=args[-1])
        V.flags.writeable = False
        _cache_put(_SCEN, key, V, _SCEN_MAX)
    else:
        progress.report("simulate", "Simulating possible futures", what + " (already done)")
    return V


def _copy_plan(p: dict) -> dict:
    return {k: (v if k in ("_V", "_pool") else copy.deepcopy(v)) for k, v in p.items()}


def scenarios(c: pd.DataFrame, max_posts: int, rho: float, s_post: float, decay: float,
              n: int = 2000, seed: int = 0, noise_q=None, chunk: int = 250) -> np.ndarray:
    """(n, creators, max_posts) views of each extra post, float32.
    Post noise is drawn in blocks of scenarios (the random stream is the same as one big
    draw) so peak memory stays near the float32 result, not several float64 copies."""
    rng = np.random.default_rng(seed)
    niches, inv = np.unique(c["niche"].to_numpy(), return_inverse=True)
    g = rng.standard_normal((n, len(niches)))[:, inv]
    z = np.sqrt(rho) * g + np.sqrt(1 - rho) * rng.standard_normal((n, len(c)))
    level = c["m"].to_numpy()[None, :] + c["tau_adj"].to_numpy()[None, :] * z
    del g, z
    w = decay ** np.arange(max_posts)
    if noise_q:   # real post noise from training posts (see plan/calibrate.py)
        from sir.plan.calibrate import NOISE_PROBS
        q = np.asarray(noise_q)
    out = np.empty((n, len(c), max_posts), np.float32)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        if noise_q:
            e = np.interp(rng.random((b - a, len(c), max_posts)), NOISE_PROBS, q)
        else:
            e = rng.normal(0, s_post, (b - a, len(c), max_posts))
        out[a:b] = np.expm1(level[a:b, :, None] + e) * w[None, None, :]
    return out


def objective(T: np.ndarray, risk: float) -> np.ndarray:
    """T: (n,) or (n, k) totals -> objective per column."""
    k = max(1, int(TAIL * T.shape[0]))
    worst = np.partition(T, k - 1, axis=0)[:k].mean(axis=0)
    return (1 - risk) * T.mean(axis=0) + risk * worst


_CHUNK = 16


class _Tail:
    """Sum of V over the current worst-20% scenarios, kept up to date incrementally:
    between steps only a few scenarios enter or leave the worst set."""

    def __init__(self, V: np.ndarray):
        self.V, self.k = V, max(1, int(TAIL * V.shape[0]))
        self.mask = np.zeros(V.shape[0], bool)
        self.S = np.zeros(V.shape[1:], np.float64)
        self.calls = 0

    def mean(self, T: np.ndarray) -> np.ndarray:
        new = np.zeros_like(self.mask)
        new[np.argpartition(T, self.k - 1)[:self.k]] = True
        self.calls += 1
        if self.calls % 200 == 0:          # refresh now and then: no rounding drift
            self.S = self.V[new].sum(axis=0, dtype=np.float64)
        else:
            enter, leave = new & ~self.mask, self.mask & ~new
            if enter.any():
                self.S += self.V[enter].sum(axis=0, dtype=np.float64)
            if leave.any():
                self.S -= self.V[leave].sum(axis=0, dtype=np.float64)
        self.mask = new
        return self.S / self.k


def _best(T: np.ndarray, V: np.ndarray, M: np.ndarray, tail: _Tail, js: np.ndarray,
          kk: np.ndarray, risk: float, scale: np.ndarray) -> tuple[int, float]:
    """Position b in js maximising (objective(T + V[:, js, kk]) - objective(T)) / scale,
    the same answer as scoring all of them (ties go to the first position)."""
    base = objective(T, risk)
    tm = tail.mean(T)[js, kk] if risk > 0 else 0.0
    ub = ((1 - risk) * M[js, kk] + risk * tm) / scale
    ub = ub + 1e-6 * np.abs(ub) + 1e-9          # float32 rounding slack: never prune a winner
    order = np.argsort(-ub, kind="stable")
    best, bpos = -np.inf, -1
    for s in range(0, len(order), _CHUNK):
        cand = order[s:s + _CHUNK]
        if ub[cand[0]] < best:
            break
        val = (objective(T[:, None] + V[:, js[cand], kk[cand]], risk) - base) / scale[cand]
        for v, b in zip(val, cand, strict=True):
            if v > best or (v == best and b < bpos):
                best, bpos = float(v), int(b)
    return bpos, best


def optimize(c: pd.DataFrame, budget: float, cfg: dict, risk: float | None = None,
             forced: dict | None = None, banned: set | None = None,
             V: np.ndarray | None = None, polish: bool = True) -> dict:
    """Greedy + swaps, then a polish pass: the best creators left out are each forced in
    (which can drop several cheaper posts at once, a move single swaps cannot make) and
    kept when the objective improves. Same inputs give the same plan, from a cache."""
    risk = cfg["optimizer"]["risk"] if risk is None else float(risk)
    cols = [x for x in _PLAN_COLS if x in c.columns]
    key = _fp(c[cols], float(budget), risk, sorted((forced or {}).items()),
              sorted(banned or ()), polish, sorted(cfg["optimizer"].items(), key=str),
              None if V is None else V)
    hit = _cache_get(_PLANS, key)
    if hit is not None:
        progress.report("cache", "Same brief as before",
                        "reusing the plan already computed for exactly these inputs")
        return _copy_plan(hit)
    best = _search(c, budget, cfg, risk, forced, banned, V, polish)
    _cache_put(_PLANS, key, best, _PLANS_MAX)
    return _copy_plan(best)


def _search(c, budget, cfg, risk, forced, banned, V, polish) -> dict:
    best = _optimize(c, budget, cfg, risk, forced, banned, V)
    n = cfg["optimizer"].get("polish_top", 0) if polish else 0
    if not n:
        return best
    pool, posts = best["_pool"], best["_posts"]
    val = (np.expm1(pool["m"]) / pool["cost"]).to_numpy()
    cap = cfg["optimizer"]["max_budget_share"] * budget
    order = [j for j in np.argsort(-val)
             if posts[j] == 0 and pool["cost"].iat[j] <= cap][:n]
    kept = 0
    for i, j in enumerate(order, 1):
        cr = pool["creator"].iat[j]
        progress.report("polish", "Second opinion on creators left out",
                        f"{i}/{len(order)} · forcing {cr} in and re-planning around it"
                        + (f" · {kept} improved the plan" if kept else ""))
        f = dict(forced or {}) | {cr: 1}
        with progress.muted():
            cand = _optimize(c, budget, cfg, risk, f, banned, best["_V"])
        if cand["objective"] > best["objective"] * (1 + 1e-4):
            best, kept = cand, kept + 1
    if order:
        progress.report("polish", "Second opinion on creators left out",
                        f"tried {len(order)} strong creators the search left out: "
                        + (f"{kept} made the plan better and were kept" if kept
                           else "none beat the plan"))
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
        V = shared_scenarios(pool, o)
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
    M = V.mean(axis=0, dtype=np.float64)
    tail = _Tail(V)
    last_report = 0.0
    base = objective(T, risk)
    while True:
        ok = (posts < cap_posts) & (cost <= left + 1e-6)
        if not ok.any():
            break
        js = idx[ok]
        b, ratio = _best(T, V, M, tail, js, posts[js], risk, cost[js])
        if ratio <= 0:
            break
        j = js[b]
        T += V[:, j, posts[j]]
        posts[j] += 1
        left -= cost[j]
        base = objective(T, risk)
        if progress.active() and _time.time() - last_report > 0.3:
            last_report = _time.time()
            progress.report("greedy", "Buying posts, best value per rupee first",
                            f"{int(posts.sum())} posts from {int((posts > 0).sum())} creators · "
                            f"{progress.inr(budget - left)} of {progress.inr(budget)} · "
                            f"{progress.views(float(np.median(T)))} views expected")
    progress.report("greedy", "Buying posts, best value per rupee first",
                    f"{int(posts.sum())} posts from {int((posts > 0).sum())} creators · "
                    f"{progress.inr(budget - left)} of {progress.inr(budget)} · "
                    f"{progress.views(float(np.median(T)))} views expected")
    # swap pass: drop the last post of one creator, add the best affordable post instead
    forced_idx = {int(np.flatnonzero(pool["creator"].to_numpy() == cr)[0])
                  for cr in (forced or {})}
    swaps = 0
    for rnd in range(o["swap_rounds"]):
        progress.report("swap", "Trying swaps",
                        f"round {rnd + 1}: drop one post, buy a better one with the money"
                        + (f" · {swaps} swap{'s' if swaps != 1 else ''} made" if swaps else ""))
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
            b, g = _best(T0, V, M, tail, js, posts[js], risk, np.ones(len(js)))
            if objective(T0, risk) + g > base * (1 + 1e-4):
                k = js[b]
                posts[j] -= 1
                T = T0 + V[:, k, posts[k]]
                posts[k] += 1
                left = room - cost[k]
                base = objective(T, risk)
                improved = True
                swaps += 1
        if not improved:
            break
    chosen = posts > 0
    per = np.zeros((V.shape[0], len(pool)), np.float32)
    for j in idx[chosen]:
        per[:, j] = V[:, j, :posts[j]].sum(axis=1)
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
