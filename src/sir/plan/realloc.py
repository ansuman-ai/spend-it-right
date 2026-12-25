"""Mid-campaign reallocation with a Bayesian update of each creator's expected views.

Model (log scale, "30-day views of one post"):
    creator level   c  ~ Normal(m0, tau0^2)        prior from the creator forecast
    one post        y  =  c + e,  e ~ Normal(0, s_post^2)
    early reading   z  =  log1p(views at age t) - growth_offset(t)  (projected to 30 days)
                    z  =  y + n,  n ~ Normal(0, sigma(t)^2)
The conjugate update gives the creator posterior after the posts seen so far; the
next post of that creator is predicted as Normal(m, tau^2 + s_post^2).

The budget not yet spent then goes to the posts with the best value per rupee
(posterior median views by default, so a lucky first post is not over-trusted), with
diminishing returns for repeat posts by the same creator. Monte Carlo draws from the
posteriors give the chance that the new plan beats the old one. All numbers come
from this code; the language model only explains them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z90 = 1.2815515655446004
DEFAULT_SIGMA = {1.0: 0.70, 3.0: 0.45, 7.0: 0.30, 14.0: 0.18, 30.0: 0.0}


# ------------------------------------------------------------------ early-reading noise
def calibrate_sigma(df: pd.DataFrame, curve, ages=(1, 3, 7), min_n: int = 30) -> dict:
    """Spread of (actual 30-day log views - projection from views at age t), measured on
    posts that have both a snapshot-based reading at age t and a matured label.
    Ages without enough posts keep the default."""
    out = dict(DEFAULT_SIGMA)
    measured = {}
    if curve is None:
        return {"sigma": out, "measured": measured}
    mat = df[df.get("label_source", pd.Series("matured", index=df.index)) == "matured"]
    for a in ages:
        col = f"y_log_views_d{a}"
        if col not in mat:
            continue
        x = mat[[col, "y_log_views", "format_group"]].dropna()
        if len(x) < min_n:
            continue
        proj = x[col] - curve.offset(np.full(len(x), float(a)), x["format_group"])
        r = x["y_log_views"] - proj
        sd = 1.4826 * float((r - r.median()).abs().median())  # robust spread
        out[float(a)] = sd
        measured[str(a)] = {"n": len(x), "sigma": round(sd, 4), "bias": round(float(r.median()), 4)}
    return {"sigma": out, "measured": measured}


def sigma_at(age_days, table: dict) -> np.ndarray:
    ages = np.array(sorted(table))
    vals = np.array([table[a] for a in ages])
    a = np.clip(np.asarray(age_days, float), ages[0], ages[-1])
    return np.interp(np.log(a), np.log(ages), vals)


# ------------------------------------------------------------------------ the update
def prior_from_quantiles(p10, p50, p90) -> tuple[np.ndarray, np.ndarray]:
    p10, p50, p90 = (np.asarray(x, float) for x in (p10, p50, p90))
    return p50, np.maximum((p90 - p10) / (2 * Z90), 1e-3)


def posterior(m0, tau0, z, var_obs) -> tuple[float, float]:
    """Normal-normal update of a creator level from readings z with variances var_obs."""
    z, var_obs = np.atleast_1d(np.asarray(z, float)), np.atleast_1d(np.asarray(var_obs, float))
    ok = np.isfinite(z) & np.isfinite(var_obs)
    prec = 1 / tau0**2 + np.sum(1 / var_obs[ok])
    mean = (m0 / tau0**2 + np.sum(z[ok] / var_obs[ok])) / prec
    return float(mean), float(np.sqrt(1 / prec))


def update_creators(plan: pd.DataFrame, readings: pd.DataFrame, curve, sigma_table: dict,
                    s_post: float) -> pd.DataFrame:
    """plan: creator, prior_p10, prior_p50, prior_p90 (log 30-day views per post), format.
    readings: creator, age_days, views (one row per early reading of a delivered post;
    only the newest reading per post should be passed).
    Returns plan with m0, tau0, m, tau, z_mean, n_readings."""
    out = plan.copy()
    out["m0"], out["tau0"] = prior_from_quantiles(plan["prior_p10"], plan["prior_p50"],
                                                  plan["prior_p90"])
    r = readings.merge(plan[["creator", "format"]], on="creator", how="inner")
    if len(r):
        off = curve.offset(r["age_days"].to_numpy(float), r["format"]) if curve is not None \
            else np.zeros(len(r))
        r["z"] = np.log1p(r["views"].astype(float)) - off
        r["var"] = s_post**2 + sigma_at(r["age_days"], sigma_table) ** 2
    ms, taus, zs, ns = [], [], [], []
    for _, row in out.iterrows():
        rr = r[r["creator"] == row["creator"]] if len(r) else r
        if len(rr):
            m, t = posterior(row["m0"], row["tau0"], rr["z"], rr["var"])
            zs.append(float(rr["z"].mean()))
        else:
            m, t = row["m0"], row["tau0"]
            zs.append(np.nan)
        ms.append(m), taus.append(t), ns.append(len(rr))
    out["m"], out["tau"], out["z_mean"], out["n_readings"] = ms, taus, zs, ns
    return out


# ---------------------------------------------------------------------- reallocation
def post_value(m, tau, s_post, objective: str) -> np.ndarray:
    """Value of one more post (views). median: exp(m); mean: lognormal mean;
    p25: a cautious value."""
    sd = np.sqrt(np.asarray(tau) ** 2 + s_post**2)
    m = np.asarray(m, float)
    if objective == "mean":
        return np.expm1(m + sd**2 / 2)
    if objective == "p25":
        return np.expm1(m - 0.6745 * sd)
    return np.expm1(m)


def allocate(state: pd.DataFrame, budget_left: float, s_post: float, objective: str = "median",
             decay: float = 0.85) -> pd.Series:
    """Greedy integer allocation of the posts still to deliver.

    state: creator, cost, delivered, booked, max_posts, cancellable, m, tau.
    Booked-but-undelivered posts of non-cancellable creators are kept. Returns the new
    number of posts still to deliver per creator (index = state index)."""
    base = post_value(state["m"], state["tau"], s_post, objective)
    cost = state["cost"].to_numpy(float)
    todo = np.zeros(len(state), int)
    must = np.where(~state["cancellable"].to_numpy(bool),
                    (state["booked"] - state["delivered"]).clip(lower=0).to_numpy(), 0)
    todo += must
    left = budget_left - float(np.sum(must * cost))
    if left < -1e-6:
        raise ValueError("committed posts already exceed the remaining budget")
    cap = (state["max_posts"] - state["delivered"]).clip(lower=0).to_numpy()
    done_before = state["delivered"].to_numpy()
    while True:
        k = done_before + todo  # posts this creator will have made
        ratio = base * decay ** np.maximum(k - 0, 0) / cost
        ratio[(todo >= cap) | (cost > left + 1e-9)] = -np.inf
        j = int(np.argmax(ratio))
        if not np.isfinite(ratio[j]) or ratio[j] <= 0:
            break
        todo[j] += 1
        left -= cost[j]
    return pd.Series(todo, index=state.index)


def simulate(state: pd.DataFrame, todo_a, todo_b, s_post: float, n: int = 4000,
             seed: int = 0) -> dict:
    """Monte Carlo over creator posteriors and post-level scatter: total views of the
    remaining posts under plan A (as booked) and plan B (reallocated)."""
    rng = np.random.default_rng(seed)
    m, tau = state["m"].to_numpy(float), state["tau"].to_numpy(float)
    c = rng.normal(m, tau, size=(n, len(m)))
    a, b = np.asarray(todo_a), np.asarray(todo_b)
    kmax = int(max(a.max(initial=0), b.max(initial=0)))
    e = rng.normal(0, s_post, size=(n, len(m), max(kmax, 1)))
    views = np.expm1(c[:, :, None] + e)  # (n, creators, posts)
    idx = np.arange(max(kmax, 1))
    tot_a = (views * (idx[None, None, :] < a[None, :, None])).sum(axis=(1, 2))
    tot_b = (views * (idx[None, None, :] < b[None, :, None])).sum(axis=(1, 2))
    q = lambda x: [float(v) for v in np.quantile(x, [0.1, 0.5, 0.9])]
    return {"p_new_beats_old": float(np.mean(tot_b > tot_a)),
            "old_total_p10_p50_p90": q(tot_a), "new_total_p10_p50_p90": q(tot_b),
            "median_gain_pct": float(100 * (np.median(tot_b) / max(np.median(tot_a), 1) - 1))}


def reallocate(plan: pd.DataFrame, readings: pd.DataFrame, budget_left: float, curve,
               cfg: dict) -> dict:
    """End to end: update creators from early readings, reallocate the unspent budget,
    simulate both plans, and return numbers for the co-pilot to explain."""
    s_post = cfg["s_post"]
    sigma = cfg.get("sigma") or DEFAULT_SIGMA
    st = update_creators(plan, readings, curve, sigma, s_post)
    old = (st["booked"] - st["delivered"]).clip(lower=0)
    new = allocate(st, budget_left, s_post, cfg.get("objective", "median"),
                   cfg.get("decay", 0.85))
    sim = simulate(st, old.to_numpy(), new.to_numpy(), s_post, cfg.get("draws", 4000))
    rows = []
    for i, r in st.iterrows():
        lo, hi = r["m"] - Z90 * r["tau"], r["m"] + Z90 * r["tau"]
        rows.append({
            "creator": r["creator"], "cost_per_post": float(r["cost"]),
            "prior_views_p50": round(float(np.expm1(r["m0"]))),
            "early_projection_views": (round(float(np.expm1(r["z_mean"])))
                                       if np.isfinite(r["z_mean"]) else None),
            "posterior_views_p10_p50_p90": [round(float(np.expm1(x))) for x in (lo, r["m"], hi)],
            "readings": int(r["n_readings"]),
            "posts_left_before": int(old[i]), "posts_left_after": int(new[i]),
            "change": int(new[i] - old[i]),
        })
    spent_new = float((new * st["cost"]).sum())
    return {"creators": rows, "budget_left": budget_left, "budget_used_after": spent_new,
            "simulation": sim, "objective": cfg.get("objective", "median"),
            "keep_old_plan": sim["p_new_beats_old"] < cfg.get("min_confidence", 0.7)}


# --------------------------------------------------------------------------- backtest
def backtest(df: pd.DataFrame, cfg: dict, curve=None, n_campaigns: int = 300,
             creators_per_campaign: int = 8, posts_booked: int = 3, seed: int = 0) -> dict:
    """Replay campaigns on measured posts from the test period.

    For each campaign: creators from one niche, each booked for `posts_booked` posts at a
    price proportional to their usual views (so the starting plan is fair). The first
    post's early reading is its real 30-day views plus projection noise sigma(t) (the
    early reading itself is simulated, at the measured noise level). The rest of the
    budget is reallocated and judged on the creators' real later posts.
    """
    rng = np.random.default_rng(seed)
    t_age = float(cfg.get("backtest_reading_age_days", 3))
    sig = float(sigma_at(t_age, cfg.get("sigma") or DEFAULT_SIGMA))
    s_post = cfg["s_post"]
    d = df[(df["split"] == "test") & df["y_log_views"].notna()]
    if "label_source" in d:
        d = d[d["label_source"] == "matured"]
    d = d.sort_values("published_at")
    posts = d.groupby("channel_id")
    seqs = {c: g for c, g in posts if len(g) >= posts_booked}
    by_niche: dict[str, list] = {}
    for c, g in seqs.items():
        by_niche.setdefault(str(g["niche"].iloc[0]), []).append(c)
    niches = [n for n, cs in by_niche.items() if len(cs) >= creators_per_campaign]
    if not niches:
        return {"campaigns": 0, "note": "not enough creators with later posts in the test period"}
    tau0 = float(cfg.get("backtest_prior_sd", 0.6))
    res = []
    for _ in range(n_campaigns):
        niche = niches[rng.integers(len(niches))]
        cs = rng.choice(by_niche[niche], creators_per_campaign, replace=False)
        rows, actual = [], {}
        for c in cs:
            g = seqs[c]
            prior = float(g["baseline"].iloc[0])
            lv = g["y_log_views"].to_numpy(float)
            actual[c] = lv
            rows.append({"creator": c, "prior_p50": prior, "prior_p10": prior - Z90 * tau0,
                         "prior_p90": prior + Z90 * tau0, "format": "long",
                         "cost": float(np.expm1(prior)), "delivered": 1,
                         "booked": posts_booked, "max_posts": posts_booked + 2,
                         "cancellable": True})
        plan = pd.DataFrame(rows)
        z = np.array([actual[c][0] for c in cs]) + rng.normal(0, sig, len(cs))
        readings = pd.DataFrame({"creator": cs, "age_days": 30.0, "views": np.expm1(z)})
        st = update_creators(plan, readings, None, {1.0: sig, 30.0: sig}, s_post)
        budget = float((plan["cost"] * (posts_booked - 1)).sum())
        old = np.full(len(cs), posts_booked - 1)
        new = allocate(st, budget, s_post, cfg.get("objective", "median"),
                       cfg.get("decay", 0.85)).to_numpy()

        def realised(todo, cs=cs, actual=actual):
            tot = 0.0
            for j, c in enumerate(cs):
                later = actual[c][1:]
                for k in range(todo[j]):  # beyond the real posts: reuse their mean
                    tot += np.expm1(later[k] if k < len(later) else later.mean())
            return tot

        r_old, r_new = realised(old), realised(new)
        oracle_m = np.array([actual[c][1:].mean() for c in cs])
        orc = allocate(st.assign(m=oracle_m, tau=0.0), budget, s_post, "median",
                       cfg.get("decay", 0.85)).to_numpy()
        res.append({"old": r_old, "new": r_new, "oracle": realised(orc)})
    r = pd.DataFrame(res)
    gain = r["new"] / r["old"] - 1
    return {"campaigns": len(r), "creators_per_campaign": creators_per_campaign,
            "reading_age_days": t_age, "reading_sigma": round(sig, 4),
            "median_gain_pct": round(100 * float(gain.median()), 2),
            "mean_gain_pct": round(100 * float(gain.mean()), 2),
            "share_campaigns_improved": round(float((gain > 0).mean()), 4),
            "p10_gain_pct": round(100 * float(gain.quantile(0.1)), 2),
            "oracle_median_gain_pct": round(100 * float((r["oracle"] / r["old"] - 1).median()), 2),
            "note": ("later posts are real; the early reading is the first post's real "
                     "views plus noise at the measured projection error")}
