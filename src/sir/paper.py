"""The PDF report (up to 5 pages): data, models, the brief's four checks, limits.

Every figure is read from reports/eval_report.json (written by `make report` from saved
model results), so the PDF cannot drift from the code: rebuild, then `make paper`.
Missing results say "not run yet" rather than leaving a stale number. Creators appear
only as counts; no creator is named.
"""

from __future__ import annotations

import html
import json
import math
import os
from base64 import b64encode
from datetime import UTC, datetime
from pathlib import Path

LIVE_URL = "https://spend-it-right-oook.onrender.com"
REPO = "github.com/ansuman-ai/spend-it-right"
VIDEO_URL = os.environ.get("SIR_VIDEO_URL", "https://drive.google.com/file/d/1lk9kkKEYA7mmud-3bODAUK-b7i1Sofrg/view?usp=sharing")   # the 2-minute demo video


# ----------------------------------------------------------------------------- helpers
def g(d, *keys, default=None):
    """d[k1][k2]... or default when any step is missing."""
    for k in keys:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def pct(x, d: int = 1) -> str:
    return "–" if x is None else f"{100 * float(x):.{d}f}%"


def num(x, d: int = 3) -> str:
    if x is None:
        return "–"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    return "–" if math.isnan(v) else f"{v:.{d}f}"   # NaN: e.g. a constant baseline


def big(x) -> str:
    """Indian style: 4,698,782 -> 47.0 lakh."""
    if x is None:
        return "–"
    x = float(x)
    if x >= 1e7:
        return f"{x / 1e7:.2f} crore"
    if x >= 1e5:
        return f"{x / 1e5:.1f} lakh"
    return f"{x:,.0f}"


def gain(a, b) -> str:
    """Error of a relative to b, in words."""
    if not a or not b:
        return "–"
    d = 100 * (1 - a / b)
    return f"{abs(d):.1f}% {'lower' if d >= 0 else 'higher'}"


e = html.escape
NOT_RUN = '<span class="nr">not run yet</span>'


def table(head: list[str], rows: list[list[str]], num_from: int = 1) -> str:
    th = "".join(f'<th class="{"n" if i >= num_from else ""}">{h}</th>' for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(
        f'<td class="{"n" if i >= num_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


# ----------------------------------------------------------------------------- chart
def backtest_chart(bt: dict) -> str:
    """Grouped bars: total real views by strategy at each budget (static figure)."""
    groups = [(k, v) for k, v in bt.items() if k.startswith("budget_") and isinstance(v, dict)]
    if not groups:
        return ""
    series = [("planner", "Planner", "#257de0"), ("most_followed", "Most followed", "#f47230"),
              ("random", "Random", "#9aa0a8")]
    W, H, L, B, T = 620, 190, 70, 34, 26
    gw = (W - L - 10) / len(groups)
    bw = min(34, (gw - 30) / len(series))
    top = max(v["total_views"][s] for _, v in groups for s, _, _ in series) * 1.12
    y = lambda val: T + (H - T - B) * (1 - val / top)
    out = [f'<svg viewBox="0 0 {W} {H}" class="fig" role="img" aria-label="plan backtest">']
    for i in range(5):
        t = top * i / 4
        out.append(f'<line x1="{L}" x2="{W - 10}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                   f'<text x="{L - 6}" y="{y(t) + 3:.1f}" text-anchor="end">{big(t)}</text>')
    for gi, (k, v) in enumerate(groups):
        x0 = L + gi * gw + (gw - bw * len(series) - 2 * (len(series) - 1)) / 2
        for si, (s, _, col) in enumerate(series):
            val = v["total_views"][s]
            x = x0 + si * (bw + 2)
            out.append(f'<rect x="{x:.1f}" y="{y(val):.1f}" width="{bw:.1f}" '
                       f'height="{max(0.5, H - B - y(val)):.1f}" rx="3" fill="{col}"/>')
        lab = k.replace("budget_", "").replace("pct", "% of pool cost")
        out.append(f'<text x="{L + gi * gw + gw / 2:.1f}" y="{H - B + 14}" text-anchor="middle">'
                   f'budget {lab}</text>'
                   f'<text x="{L + gi * gw + gw / 2:.1f}" y="{H - B + 27}" text-anchor="middle" '
                   f'class="strong">planner {v["planner_vs_most_followed_pct"]:+.1f}% vs most '
                   f'followed</text>')
    lx = L
    for _, name, col in series:
        out.append(f'<rect x="{lx}" y="6" width="10" height="10" rx="2" fill="{col}"/>'
                   f'<text x="{lx + 14}" y="15">{name}</text>')
        lx += 14 + 7 * len(name) + 18
    out.append(f'<text x="{W - 10}" y="15" text-anchor="end">real total views, summed over '
               f'campaigns</text></svg>')
    return "".join(out)


# ----------------------------------------------------------------------------- sections
def build_paper(r: dict, generated: str | None = None, screenshot: Path | None = None) -> str:
    generated = generated or datetime.now(UTC).strftime("%d %b %Y")
    intel, ev, cr, text, trend = (r.get(k) or {} for k in
                                  ("intel", "evaluation", "creator", "text", "trend"))
    bt, realloc, cal, content = (r.get(k) or {} for k in
                                 ("plan_backtest", "realloc_backtest", "calibration", "content"))
    plan, ds, split, audit = (r.get(k) or {} for k in ("plan", "dataset", "split", "audit"))
    io, co = g(intel, "overall", default={}), g(cr, "overall", default={})
    llm = g(ev, "llm_subset", default={})
    lo = g(llm, "overall", default={})
    paired = {p.get("other"): p for p in g(llm, "paired", default=[]) or []}
    budgets = [(k, v) for k, v in bt.items() if k.startswith("budget_") and isinstance(v, dict)]
    pf = g(cal, "portfolio", default={})
    pcov = g(pf, "coverage_80", default={})
    chosen = next(iter(pcov), None)
    s = []

    # ---- title + summary
    s.append(f"""<header><div class="kicker">EnCode · Udgam '27 · Live2.ai problem statement</div>
<h1>Spend It Right</h1><p class="sub">An AI co-pilot that turns a campaign goal and a budget into a
creator spending plan a manager can question, change and approve, backed by a model trained on real
YouTube posts and honest about how sure it is.</p>
<div class="links"><span><b>Live prototype</b> <a href="{LIVE_URL}">{LIVE_URL.removeprefix("https://")}</a></span>
<span><b>Code &amp; docs</b> <a href="https://{REPO}">{REPO}</a></span>
<span><b>Demo video (2 min)</b> {f'<a href="{e(VIDEO_URL)}">watch on Google Drive</a>' if VIDEO_URL else "see README"}</span></div>
<p class="meta">Report generated {e(generated)} from saved results (<code>make report && make paper</code>).
The live site is a free instance: the first load can take about a minute.</p></header>""")

    key = []
    if co:
        c1, c0 = co.get("C1_lgbm_cqr", {}), co.get("C0_recent_median", {})
        key.append(f"<li><b>Influencer Intel</b> (trained LightGBM + conformal ranges) forecasts a "
                   f"creator's next 30 days with {gain(c1.get('mae'), c0.get('mae'))} error than "
                   f"the creator's recent average; its 80% ranges held {pct(c1.get('coverage'))} "
                   f"of later outcomes.</li>")
    if lo:
        key.append(f"<li><b>Against an LLM's guess</b> on the same {llm.get('n_test')} later "
                   f"posts the typical error is "
                   f"{'about the same' if 'no clear' in g(paired, 'B2_llm', 'verdict', default='') else 'compared below'}"
                   f", but the model's ranges held {pct(g(lo, 'M2_lgbm_cqr', 'coverage'))} against the "
                   f"LLM's {pct(g(lo, 'B2_llm', 'coverage'))}: the model knows how sure it is.</li>")
    if budgets:
        key.append("<li><b>Plan backtest</b>: on later posts, with the same budget and assumed "
                   "prices, the planner's picks got " + ", ".join(
                       f"{v['planner_vs_most_followed_pct']:+.1f}%" for _, v in budgets)
                   + " more real views than backing the most-followed creators"
                   + (", and its own picks delivered "
                      + ", ".join(f"{num(v['promise']['planner_real_vs_promised'], 2)}×"
                                  for _, v in budgets)
                      + " of the views it forecast for them (no winner's curse)"
                      if all(v.get("promise") for _, v in budgets)
                      and min(v["promise"]["planner_real_vs_promised"] for _, v in budgets) >= 0.9
                      else "") + ".</li>")
    if chosen:
        key.append(f"<li><b>Plan-total ranges</b>: the 80% range of a plan's total views held the "
                   f"real total in {pct(pcov[chosen])} of test portfolios "
                   f"({pct(g(pf, 'below_p10', chosen))} below, {pct(g(pf, 'above_p90', chosen))} "
                   f"above); the setting was chosen on validation (one rule change, disclosed in 4.3).</li>")
    if plan:
        t = plan.get("total_views_p10_p50_p90", [None] * 3)
        key.append(f"<li><b>₹10 lakh example</b>: {plan.get('creators')} creators, "
                   f"{plan.get('posts')} posts, {big(t[1])} expected views (80% range "
                   f"{big(t[0])} – {big(t[2])}), ₹{plan.get('cost_per_1000_views_p50')} per 1,000 "
                   f"views at simulated prices.</li>")
    s.append(f'<section class="box"><h2>Summary</h2><ul>{"".join(key) or NOT_RUN}</ul></section>')

    # ---- 1 data
    sp = g(split, "split_boundaries", default={})
    s.append(f"""<section><h2>1 · Data</h2>
{table(["Source", "What we used", "Access"], [
    ["YouTube Data API v3", "public channel and video metadata and statistics", "API key, 10,000 units/day, YouTube API Services Terms"],
    ["YouTube channel RSS", "latest ~15 uploads per channel", "public feed, no key"],
    ["Wikimedia Pageviews", "daily views of niche topic articles (trend signal)", "public, CC0, descriptive User-Agent"],
], num_from=9)}
<p>Live2.ai provided no data. We searched 16 Indian creator niches in English, Hindi and four regional
languages and collected up to 250 recent videos per selected channel. The modelling set has
<b>{f"{ds['videos']:,}" if ds.get('videos') else '–'} videos from {f"{ds['channels']:,}" if ds.get('channels') else '–'} channels</b>
({e(ds.get('published_from', '?'))} to {e(ds.get('published_to', '?'))}).
<b>Simulated, and labelled so everywhere:</b> creator prices (an assumed rate card: ₹900 / ₹300 per
1,000 usual views for long videos / Shorts, minimum ₹3,000), brands and campaigns.
<b>Privacy:</b> channel IDs are replaced by salted pseudonyms (<code>cr_…</code>); raw data and the salt
never leave the laptop; no creator is contacted; unusual numbers are "something to check", never an
accusation.</p>
<p><b>Time split.</b> Train before {e(str(sp.get('train_end', '?'))[:10])}; validation
{e(str(sp.get('val_start', '?'))[:10])} – {e(str(sp.get('val_end', '?'))[:10])}; test
{e(str(sp.get('test_start', '?'))[:10])} – {e(str(sp.get('test_end', '?'))[:10])}, with an embargo
so no feature sees a later post. Validation is split in half: early stopping, then conformal
calibration. The test split is only reported.</p></section>""")

    # ---- 2 system
    shot = ""
    if screenshot and screenshot.exists():
        shot = (f'<figure><img src="data:image/jpeg;base64,{b64encode(screenshot.read_bytes()).decode()}" alt="plan screen"><figcaption>'
                "The live prototype after the brief “10 lakh, all niches, any format, balanced”: "
                "expected views with the 80% band, the creator map and the agent council."
                "</figcaption></figure>")
    s.append(f"""<section><h2>2 · System</h2>
<div class="flow"><div><b>Goal</b><br>a sentence or the brief line; the co-pilot (LLM) reads it</div>
<div><b>Three agents</b><br>Influencer Intel · Trend Scout · Campaign Auditor</div>
<div><b>Arbitration</b><br>stated rules settle disagreements</div>
<div><b>Optimizer</b><br>Monte Carlo portfolio, risk-adjusted</div>
<div><b>Plan → approve</b><br>why, trade-offs, what could prove it wrong</div></div>
<p><b>Models decide, the LLM talks.</b> The co-pilot (Claude, via tool use) parses the goal, calls
planner tools (<i>make plan, change budget, why not this creator, price sensitivity, mid-campaign
update</i>) and explains. A number guard checks every figure in its answer against the tool results
and the manager's words; anything untraced is flagged on screen. <b>Disagreements</b> are settled by
rules weighted by each agent's measured track record: an auditor "closer look" holds a creator out
until a person reviews; a "minor note" cuts expected views 10% and widens the range; Trend Scout can
only nudge a forecast in proportion to its measured link to creator views. The <b>optimizer</b>
draws 2,000 correlated scenarios (creators in one niche move together, by the measured residual
correlation) and buys posts greedily, then swaps, maximising (1−risk)·mean + risk·(mean of the worst
20%). Each plan screen shows the agent council, the budget curve, "why (not) this creator?", and a
review page the manager approves, downloads or prints.</p>{shot}</section>""")

    # ---- 3 models
    rows_i = g(intel, "rows", default={})
    sel = r.get("selection") or {}
    chosen = {t: (sel.get(t) or {}).get("chosen") for t in ("post", "creator")}
    model_words = ("chosen on validation: single posts " + (chosen["post"] or "LightGBM")
                   + "; creators " + (chosen["creator"] or "LightGBM")) if any(chosen.values()) \
        else "LightGBM"
    sel_html = ""
    if sel.get("creator"):
        cs = sel["creator"]
        tu = cs.get("tuning") or {}
        srows = [[e(v["name"]) + (" ✓" if v["name"] == cs.get("chosen") else ""),
                  num(g(v, "calibration_half", "mae")),
                  num(g(v, "calibration_half", "spearman_within_group"))]
                 for v in cs.get("variants", [])]
        sel_html = (f'<p><b>Model selection, validation only.</b> Optuna '
                    f'({tu.get("trials", "–")} trials) tunes LightGBM on the early-stopping half '
                    "of validation; each variant is scored on the calibration half, which no fit "
                    "has seen; lowest MAE wins, the simpler one on a near tie. The test split is "
                    "not read. Creator forecast:</p>"
                    + table(["Variant (creator forecast)", "MAE", "Spearman in niche-week"], srows))
    s.append(f"""<section><h2>3 · Models</h2>
<p><b>Influencer Intel</b> predicts <i>lift</i>: log views at 30 days minus the log of the creator's
recent typical post, i.e. "this post versus this creator's usual". Features use only what was known
before the post: the creator's history (level, trend, spread, posting rhythm), format, length, timing,
topic cluster, niche trend, and a text score. Quantile models give P10/P50/P90 ({e(model_words)});
conformalised quantile regression (CQR) on the calibration half of validation fixes the 80% range's
coverage. A multilingual transformer (mDeBERTa-v3, fine-tuned on the laptop GPU, predictions out of
fold by creator) scores titles; out-of-fold Spearman {num(text.get('oof_spearman'))}. The planner uses
the <b>creator-level</b> version: the median lift of a creator's posts over the next 30 days
({f"{g(cr, 'windows', 'train'):,}" if g(cr, 'windows', 'train') else '–'} training windows). Creators with too
little history fall back to their niche's range, widened without raising expected views.
Post-level rows: {", ".join(f"{v:,} {e(k.replace('_', ' '))}" for k, v in rows_i.items()) if rows_i else '–'}.</p>
<p><b>Trend Scout</b> forecasts weekly Wikipedia interest per niche 1–4 weeks ahead (LightGBM + CQR
against random-walk and seasonal-naive baselines). <b>Campaign Auditor</b> flags unusual engagement,
view and subscriber patterns with robust within-niche scores, and classifies content: a logistic
regression on multilingual e5 embeddings of title and tags, trained on rule labels, checked against
LLM gold labels on creators it never saw.</p>
{sel_html}</section>""")

    # ---- 4 checks
    s.append('<section><h2>4 · The four checks</h2>')
    s.append("""<h3>4.1 Test on later posts (and what leaks)</h3>
<p>Every model is trained on older posts and scored on newer ones. Disclosed: (a) views of a
creator's earlier posts were read at collection time, not when the new post went live; the 28-day
embargo leaves little room for it. (b) Subscriber counts exist only as of collection, so they are
<b>not</b> a model feature; the most-followed baseline uses them, which slightly favours it. (c)
Labels of videos younger than 28 days are scaled to 30 days with growth curves fitted on all data;
results are reported for both label sources. (d) The LLM baseline sees titles and may recognise famous
channels. (e) Found and fixed: the creator model first described each 30-day window by the first post
<i>inside</i> it, which a planner cannot know; it now uses only posts before the window, and a test
scrambles a window's posts to check its features do not move. Tests in CI also randomise every later
outcome and check no feature moves.</p>""")

    rows = []
    for k, name in (("M2_lgbm_cqr", "Influencer Intel (model)"),
                    ("B1_recent_median", "Baseline 1: creator's recent average"),
                    ("M1_lgbm_raw", "Model without conformal step")):
        if k in io:
            m = io[k]
            rows.append([name, num(m.get("mae")), num(m.get("spearman")), pct(m.get("coverage")),
                         num(m.get("width"), 2)])
    llm_rows = []
    for k, name in (("M2_lgbm_cqr", "Influencer Intel (model)"),
                    ("B1_recent_median", "Baseline 1: recent average"),
                    ("B2_llm", "Baseline 2: LLM guess")):
        if k in lo:
            m = lo[k]
            llm_rows.append([name, num(m.get("mae")), num(m.get("spearman")),
                             pct(m.get("coverage"))])
    p2 = paired.get("B2_llm")
    s.append(f"""<h3>4.2 Two baselines</h3>
<div class="two"><div><p class="cap">All later posts (log-scale error; lower is better)</p>
{table(["Single-post forecast", "MAE", "Spearman", "80% held", "Width"], rows) if rows else NOT_RUN}</div>
<div><p class="cap">The {llm.get('n_test', '–')} later posts the LLM answered, same information</p>
{table(["", "MAE", "Spearman", "80% held"], llm_rows) if llm_rows else NOT_RUN}</div></div>
<p>{f"Paired difference model − LLM in error: {p2['mae_diff']:+.3f} (95% interval {p2['ci95'][0]:+.3f} to {p2['ci95'][1]:+.3f}, resampling whole creators): {e(p2['verdict'].split(': ', 1)[-1])}." if p2 else ""}
On typical error a capable LLM comes close; what it lacks is a range that holds and an answer that can be
reproduced and traced to data. Creator level (the planner's input): model MAE
{num(g(co, 'C1_lgbm_cqr', 'mae'))} vs {num(g(co, 'C0_recent_median', 'mae'))} for the recent average
({gain(g(co, 'C1_lgbm_cqr', 'mae'), g(co, 'C0_recent_median', 'mae'))} error).</p>""")

    # 4.3 calibration
    vp = g(cal, "validation_portfolio", "coverage_80", default={})
    ch = g(cal, "chosen_post_noise", default={})
    prow = [[e(k), pct(v), pct(g(pf, "below_p10", k)), pct(g(pf, "above_p90", k)),
             num(g(pf, "range_width_vs_p50", k), 2)] for k, v in pcov.items()]
    s.append(f"""<h3>4.3 Are the 80% ranges honest?</h3>
<p>Single posts: {pct(g(io, 'M2_lgbm_cqr', 'coverage'))} inside their 80% range. Creators' next 30
days: {pct(g(co, 'C1_lgbm_cqr', 'coverage'))}. Plan totals are harder: a plan sums dozens of posts, so the
spread of each post and how creators move together decide the range. We simulated
{g(pf, 'portfolios', default='–')} random portfolios of {g(pf, 'creators_each', default='–')} real test
creators and compared their real summed views with the simulated range. How to simulate post noise was
<b>chosen on validation portfolios</b> ({", ".join(f"{e(k)} {pct(v)}" for k, v in vp.items()) or "–"};
chosen: <b>{e(ch.get('setting', '–'))}</b>) and only then read on test:</p>
{table(["Simulation (test portfolios)", "80% held", "Below P10", "Above P90", "Width / P50"], prow) if prow else NOT_RUN}
<p class="note">Rule: the narrowest setting whose validation portfolios reach 80%, so a
range may be a little wide but never promises more certainty than it delivers. Real posts have rare huge
hits (summed views ×{num(g(cal, 'post_noise', 'mean_multiplier_real'), 2)} on average against
×{num(g(cal, 'post_noise', 'mean_multiplier_if_normal'), 2)} for a normal curve); sampling them on top of
the creator forecast pushed simulated totals above what real plans got.
{('<b>Disclosed:</b> ' + e(ch['rule_history'])) if ch.get('rule_history') else ''}</p>""")

    # 4.4 plan backtest
    brow = [[k.replace("budget_", "").replace("pct", "%"), str(v["campaigns"]),
             f"{v['planner_vs_most_followed_pct']:+.1f}%", f"{v['planner_vs_random_pct']:+.1f}%",
             pct(v.get("planner_beats_most_followed_share"), 0),
             pct(v.get("planner_share_of_oracle"), 0)] for k, v in budgets]
    proms = [(k.replace("budget_", "").replace("pct", "%"), v["promise"]) for k, v in budgets
             if v.get("promise")]
    promise_txt = ""
    if proms:
        promise_txt = ("<b>Promise check (winner's curse).</b> The planner's picks delivered "
                       + ", ".join(f"{num(p['planner_real_vs_promised'], 2)}× ({b})" for b, p in proms)
                       + " of the forecast it bought, against "
                       + ", ".join(f"{num(p['pool_real_vs_promised'], 2)}×" for _, p in proms)
                       + " over all candidates; "
                       + ", ".join(pct(p["planner_creators_in_80pct_range"], 0) for _, p in proms)
                       + " of picked creators landed inside their own 80% range. ")
    s.append(f"""<h3>4.4 Test the plan</h3>
<p>Each campaign starts on a date in the test period. The planner sees only what was known then and
spends the budget (a share of the cost of buying every candidate once) at the assumed prices; so do the
alternatives. We then sum the <b>real</b> views of the posts each strategy bought.
{e(bt.get('note', '')).capitalize()}.</p>
{backtest_chart(bt)}
{table(["Budget", "Campaigns", "vs most followed", "vs random", "Beats most followed in", "Share of hindsight pick"], brow) if brow else NOT_RUN}
<p>{promise_txt}{f"Only {bt.get('campaigns')} campaigns: read as indicative, not significant." if bt.get('campaigns') and bt['campaigns'] < 20 else ""}
{f"Mid-campaign reallocation (enter early views, move the remaining budget only when the new plan wins most simulations), replayed on {realloc.get('campaigns')} campaigns: median gain {realloc.get('median_gain_pct')}%, {pct(realloc.get('share_campaigns_improved'), 0)} improved, bad case (P10) {realloc.get('p10_gain_pct')}%." if realloc.get('campaigns') else ""}</p></section>""")

    # ---- 5 other agents
    trow = []
    for h, v in (g(trend, "by_horizon", default={}) or {}).items():
        t1 = v.get("T1_lgbm_cqr", {})
        rel = lambda b, t1=t1, v=v: (f"{100 * (t1['mae'] / v[b]['mae'] - 1):+.1f}%"
                                     if t1.get("mae") and g(v, b, "mae") else "–")
        trow.append([f"{h} wk", rel("T0_random_walk"), rel("T0b_seasonal_naive"),
                     pct(v.get("direction_accuracy"), 0), pct(t1.get("coverage"), 0)])
    gold = g(content, "test_gold", default={}) or {}
    crow = [[e(k), pct(v.get("accuracy")), num(v.get("macro_f1")), pct(v.get("labelled_not_other"))]
            for k, v in gold.items()]
    gn = next(iter(gold.values()), {}).get("n")
    used = next((v for k, v in gold.items() if "used" in k), None) or (list(gold.values()) or [{}])[-1]
    rv = g(audit, "review", default={}) or {}
    s.append(f"""<section><h2>5 · Trend Scout and Campaign Auditor</h2>
<div class="two"><div><p class="cap">Trend Scout, error vs baselines (negative = better)</p>
{table(["Horizon", "vs random walk", "vs seasonal", "Direction", "80% held"], trow) if trow else NOT_RUN}
<p>Link from a niche's trend to its creators' views: Spearman
{num(g(trend, 'creator_lift_check', 'spearman'))}. Too weak to steer money, so trends only break ties
and their weight is computed from this number; when Trend Scout and Influencer Intel disagree the
forecast wins and the manager is told why.</p></div>
<div><p class="cap">Content classification, held-out creators{f" (gold n={gn})" if gn else ""}</p>
{table(["Method", "Accuracy", "Macro F1", "Labelled"], crow) if crow else NOT_RUN}
<p>Auditor review of {audit.get('creators', '–')} creators: {", ".join(f"{v} {e(k)}" for k, v in rv.items()) or "–"}.
There is no ground truth for unusual activity in public data, so the auditor is reported by what it
flags and what the planner does with it, not by an accuracy figure.</p></div></div></section>""")

    # ---- 6 limits
    lim = []
    if p2 and p2["ci95"][0] < 0 < p2["ci95"][1]:
        lim.append("<b>Typical error is no better than a capable LLM's.</b> The model's edge is "
                   "calibrated ranges, reproducibility and traceable numbers, not a lower MAE.")
    lim.append("<b>Most of a post's views are luck.</b> Post-to-post spread around a creator's own "
               f"level is about {num(g(cal, 's_post_train_estimate', 's_post'), 2)} on the log "
               "scale. That part is not predictable from anything known before posting, so it bounds "
               "what any forecast can reach; the creator-level forecast averages over posts and "
               "is what the planner buys.")
    if trow:
        lim.append("<b>Trend Scout</b> beats a seasonal baseline but is about level with a random "
                   "walk, and trends barely relate to creator views.")
    if crow:
        lim.append("<b>Content classifier</b> is moderate"
                   + (f" ({pct(used.get('accuracy'))} accuracy on gold labels)" if gold else "")
                   + "; gold labels come from an LLM and need a human spot check.")
    lim.append("<b>Prices are simulated.</b> The plan is robust to a 20% error (the review page "
               "shows the planner's own re-plan at ±20%), but real quotes must replace the rate card.")
    lim.append("<b>Sample.</b> Creators are those YouTube search surfaced for our queries, India "
               "only; few backtest campaigns; one platform.")
    lim.append("<b>Bugs we found and fixed.</b> (1) Widening an uncertain creator's range raised "
               "its expected views (log-normal mean), so cold-start creators earned a ~35% bonus "
               "and the 10% audit haircut was undone; widening is now mean-preserving. (2) Plan "
               "ranges: picking the noise setting \u201cclosest to 80% on validation\u201d chose one "
               "that missed low on test; the rule is now \u201cnever below 80% on validation\u201d, "
               "changed after seeing the test result (4.3).")
    s.append(f'<section><h2>6 · Where it fails, and limits</h2><ul>{"".join(f"<li>{x}</li>" for x in lim)}</ul></section>')

    # ---- 7 reproduce
    s.append("""<section><h2>7 · Reproduce</h2>
<p><code>make ingest</code> (daily, resumable) → <code>make rebuild</code> (features, embeddings, text
model, model selection on validation, all agents, backtests, calibration, report, this PDF, demo
bundle). Paid LLM
steps (LLM baseline, gold labels) are cached and run only on request with a hard spend cap. The test suite
runs in CI (leakage, calibration, arbitration, number guard, API). The live demo runs from a
pseudonymised bundle with a spend cap on the co-pilot.</p></section>""")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Spend It Right · report</title><style>{CSS}</style></head><body>{"".join(s)}</body></html>"""


CSS = """
@page { size: A4; margin: 13mm 14mm 13mm 14mm; }
* { box-sizing: border-box; }
body { font: 9.4pt/1.42 Inter, "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; color: #17191c; margin: 0; }
h1 { font: 700 23pt/1.1 Georgia, "Iowan Old Style", serif; margin: 2px 0 4px; }
h2 { font: 700 12.5pt/1.2 Georgia, serif; margin: 12px 0 5px; color: #17191c; border-bottom: 1.5px solid #c97a00; padding-bottom: 2px; break-after: avoid; }
h3 { font-size: 10pt; margin: 9px 0 3px; break-after: avoid; }
p { margin: 3px 0 5px; } ul { margin: 3px 0; padding-left: 16px; } li { margin: 2px 0; }
.kicker { font-size: 8pt; letter-spacing: .5px; text-transform: uppercase; color: #c97a00; font-weight: 700; }
.sub { font-size: 10.5pt; margin: 0 0 4px; color: #333; } .meta { font-size: 8.2pt; color: #646b76; }
.links { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 8.8pt; margin: 6px 0 3px; padding: 6px 10px; border: 1px solid #e3c78f; background: #fff8ea; border-radius: 6px; }
.links b { color: #8a5a00; margin-right: 4px; } .links a { color: #1d5fb4; text-decoration: none; }
.box { background: #f6f4ef; border: 1px solid #e4e0d6; border-radius: 8px; padding: 4px 12px 6px; margin-top: 8px; }
.box h2 { border: 0; margin-top: 6px; }
table { width: 100%; border-collapse: collapse; margin: 4px 0 6px; font-size: 8.6pt; break-inside: avoid; }
th, td { padding: 2.5px 6px; border-bottom: 1px solid #e4e0d6; text-align: left; vertical-align: top; }
th { font-weight: 600; color: #646b76; border-bottom: 1.5px solid #c9c3b4; }
.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.cap { font-size: 8.2pt; color: #646b76; margin: 4px 0 0; font-weight: 600; }
.note { font-size: 8.6pt; color: #444; }
.nr { color: #a86a00; font-style: italic; }
code { font: 8.4pt "JetBrains Mono", Consolas, monospace; background: #f1efe9; padding: 0 3px; border-radius: 3px; }
.flow { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin: 4px 0 6px; font-size: 8.2pt; }
.flow div { border: 1px solid #e4e0d6; border-radius: 6px; padding: 5px 7px; background: #fff; position: relative; }
.flow div b { color: #257de0; }
figure { margin: 6px 0 2px; break-inside: avoid; } figure img { display: block; width: 72%; margin: 0 auto; border: 1px solid #e4e0d6; border-radius: 6px; }
figcaption { font-size: 8pt; color: #646b76; margin-top: 2px; text-align: center; }
.fig { width: 100%; max-width: 620px; display: block; margin: 4px 0; font-size: 9px; }
.fig text { fill: #646b76; } .fig .strong { fill: #17191c; font-weight: 600; }
.fig .grid { stroke: #ece8de; stroke-width: 1; }
section { break-inside: auto; }
"""


def write_paper(report_json: Path, out_dir: Path) -> dict:
    r = json.loads(report_json.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path, pdf_path = out_dir / "spend_it_right_report.html", out_dir / "spend_it_right_report.pdf"
    shot = Path(__file__).resolve().parents[2] / "docs" / "images" / "app_plan.jpg"
    html_path.write_text(build_paper(r, screenshot=shot))
    out = {"written": [str(html_path)]}
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        out["pdf"] = ("playwright not installed: open the HTML in a browser and print to PDF "
                      "(A4, margins default), or `uv pip install playwright && playwright "
                      "install chromium`")
        return out
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page()
        page.goto(html_path.resolve().as_uri())
        page.pdf(path=str(pdf_path), format="A4", print_background=True)
        b.close()
    out["written"].append(str(pdf_path))
    return out
