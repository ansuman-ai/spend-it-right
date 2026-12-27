"""One evaluation report from every saved result (Day 9): `make report`.

Reads only files under data/models (metrics, backtests, calibration) and writes
reports/eval_report.md + reports/eval_report.json. It never retrains anything and never
calls an API. Creators appear only as cr_ pseudonyms; the report holds no raw data.
Sections whose inputs are missing say which make target produces them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

MODEL_NOTES = {
    "M2_lgbm_cqr": "LightGBM quantiles + conformal ranges (the model the planner uses)",
    "M1_lgbm_raw": "LightGBM quantiles, no conformal step",
    "B1_recent_median": "baseline 1: the creator's recent typical (median) post",
    "B1b_recent_mean": "baseline 1b: the creator's recent average post",
    "B1c_creator_spread": "baseline 1c: recent median with the creator's own spread",
    "B2_llm": "baseline 2: an LLM's guess from what a planner would see",
    "C1_lgbm_cqr": "creator forecast: LightGBM quantiles + conformal ranges",
    "C0_recent_median": "baseline: the creator keeps doing what they do",
}


def _j(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _missing(target: str) -> str:
    return f"_Not available yet: run `make {target}`._"


def _f(x, nd=3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


AUDIT_SIGNALS = ("low_engagement", "high_engagement", "comment_like_ratio", "views_per_sub",
                 "hit_dependence", "late_view_jumps", "subscriber_jumps")


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def model_table(overall: dict) -> list[str]:
    rows = [("| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | "
            "Range width | What it is |"), "|---|---|---|---|---|---|---|"]
    for m, s in sorted(overall.items(), key=lambda kv: kv[1].get("mae", 9e9)):
        rows.append(f"| {m} | {_f(s.get('mae'))} | {_f(s.get('spearman'))} | "
                    f"{_f(s.get('top10_precision'))} | {_pct(s.get('coverage'))} | "
                    f"{_f(s.get('width'), 2)} | {MODEL_NOTES.get(m, '')} |")
    return rows


def _gain(overall: dict, model: str, base: str) -> str | None:
    """'12.3% lower' or '2.9% higher' error than the baseline."""
    if model in overall and base in overall:
        a, b = overall[model]["mae"], overall[base]["mae"]
        d = 100 * (1 - a / b)
        return f"{abs(d):.1f}% {'lower' if d >= 0 else 'higher'}"
    return None


def _paired_words(paired: list, other: str) -> str:
    for p in paired:
        if p["other"] == other:
            lo, hi = p["ci95"]
            if lo < 0 < hi:
                return (f" (difference {p['mae_diff']:+.3f}, 95% interval {lo:+.3f} to "
                        f"{hi:+.3f}: no clear difference in typical error)")
            return (f" (difference {p['mae_diff']:+.3f}, 95% interval {lo:+.3f} to {hi:+.3f}: "
                    f"{'model lower' if hi < 0 else 'model higher'})")
    return ""


def _coverage_words(c: float) -> str:
    if c > 0.9:
        return "wider than needed (cautious): real totals land inside more often than 80%"
    if c < 0.7:
        return "too narrow: real totals fall outside more often than promised"
    return "about right for an 80% range"


def selection_section(selection: dict) -> list[str]:
    if not selection:
        return []
    md = ["## Model selection (validation only)", "",
          ("Protocol fixed in advance (`make tune`): Optuna tunes LightGBM on the early-stopping "
           "half of validation; each variant is then scored on the calibration half, which no "
           "fit has seen; the lowest MAE wins (within 0.001 the simpler one). The test split is "
           "not read."), ""]
    names = {"creator": "Creator forecast", "post": "Single-post forecast"}
    for t, sel in selection.items():
        tu = sel.get("tuning") or {}
        md += [f"**{names.get(t, t)}**"
               + (f": {tu.get('trials')} tuning trials, early-stopping MAE "
                  f"{_f(tu.get('config_es_mae'))} with the config parameters, "
                  f"{_f(tu.get('es_mae'))} tuned." if tu.get("trials") else "."), "",
               "| Variant | Features | MAE | Pinball | Within-group Spearman |",
               "|---|---|---|---|---|"]
        for v in sel.get("variants", []):
            c = v.get("calibration_half", {})
            mark = " **(chosen)**" if v["name"] == sel.get("chosen") else ""
            md.append(f"| {v['name']}{mark} | {v.get('n_features')} | {_f(c.get('mae'))} | "
                      f"{_f(c.get('pinball'), 4)} | {_f(c.get('spearman_within_group'))} |")
        md += [""]
    return md


def build_report(models_dir: Path, features_dir: Path) -> tuple[str, dict]:
    intel = _j(models_dir / "intel_v1" / "metrics.json")
    evaluation = _j(models_dir / "intel_v1" / "evaluation.json")
    creator = _j(models_dir / "creator_v1" / "metrics.json")
    text = _j(models_dir / "text_v1" / "summary.json") or _j(models_dir / "text_v1" / "metrics.json")
    selection = {t: sel for t in ("creator", "post")
                 if (sel := _j(models_dir / "selection" / f"{t}.json"))}
    trend = _j(models_dir / "trend_v1" / "metrics.json")
    realloc = _j(models_dir / "realloc_v1" / "backtest.json")
    plan_bt = _j(models_dir / "plans" / "backtest.json")
    calib = _j(models_dir / "plans" / "calibration.json")
    plan = (_j(models_dir / "plans" / "last_plan.json") or {}).get("plan")
    spec = _j(features_dir / "spec_v1.json")
    content = _j(models_dir / "content_v1" / "metrics.json")
    audit_p = models_dir / "audit_v1" / "creator_audit.parquet"
    audit = pd.read_parquet(audit_p) if audit_p.exists() else None

    md: list[str] = ["# Spend It Right: evaluation report", "",
                     (f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} by "
                     "`make report` from saved results. Creators are cr_ pseudonyms."), ""]

    # ---- headline
    md += ["## Headline", ""]
    head = []
    if creator:
        o = creator["overall"]
        g = _gain(o, "C1_lgbm_cqr", "C0_recent_median")
        c1 = o.get("C1_lgbm_cqr", {})
        head.append(f"- **Creator forecast** (what the planner buys): MAE {_f(c1.get('mae'))} "
                    f"vs {_f(o.get('C0_recent_median', {}).get('mae'))} for “recent typical "
                    f"post” ({g} error); 80% ranges hold {_pct(c1.get('coverage'))} of "
                    "test outcomes.")
    if intel:
        g = _gain(intel["overall"], "M2_lgbm_cqr", "B1_recent_median")
        head.append(f"- **Single-post forecast**: {g} error than the creator's recent "
                    f"median; ranges hold {_pct(intel['overall'].get('M2_lgbm_cqr', {}).get('coverage'))}.")
    if evaluation and evaluation.get("llm_subset"):
        o = evaluation["llm_subset"]["overall"]
        head.append(f"- **vs an LLM guess** (same {evaluation['llm_subset']['n_test']} posts): "
                    f"model MAE {_f(o.get('M2_lgbm_cqr', {}).get('mae'))}, LLM "
                    f"{_f(o.get('B2_llm', {}).get('mae'))}"
                    + _paired_words(evaluation["llm_subset"].get("paired", []), "B2_llm")
                    + f"; model ranges hold {_pct(o.get('M2_lgbm_cqr', {}).get('coverage'))}, "
                    f"the LLM's {_pct(o.get('B2_llm', {}).get('coverage'))}.")
    for k, v in (plan_bt or {}).items():
        if k.startswith("budget_") and isinstance(v, dict):
            head.append(f"- **Plan backtest ({k.replace('budget_', '').replace('pct', '% of pool cost')})**: "
                        f"planner {v['planner_vs_most_followed_pct']:+.1f}% views vs most-followed, "
                        f"{v['planner_vs_random_pct']:+.1f}% vs random, "
                        f"{_pct(v['planner_share_of_oracle'])} of a hindsight pick "
                        f"({v['campaigns']} campaigns).")
    if calib and calib.get("portfolio", {}).get("coverage_80"):
        cov = calib["portfolio"]["coverage_80"]
        first = next(iter(cov))
        head.append(f"- **Plan-total range**: the 80% range of a plan's total views held the "
                    f"real total in {_pct(cov[first])} of {calib['portfolio']['portfolios']} "
                    f"test portfolios: {_coverage_words(cov[first])}.")
    md += head or ["_No results yet: run the day targets first._"]
    md += [""]

    # ---- data
    md += ["## Data and split", ""]
    if spec:
        b = spec.get("split_boundaries", {})
        md += [(f"- Time split with embargo: train before {b.get('train_end', '?')[:10]}, "
               f"validation {b.get('val_start', '?')[:10]} to {b.get('val_end', '?')[:10]}, "
               f"test from {b.get('test_start', '?')[:10]} to {b.get('test_end', '?')[:10]}."),
               f"- Dataset fingerprint `{spec.get('fingerprint', '?')}`."]
    else:
        md += [_missing("features")]
    if intel:
        md += [f"- Rows: {json.dumps(intel.get('rows', {}))}"]
    md += [""]

    # ---- intel
    md += ["## Influencer Intel: post-level forecast", ""]
    if intel:
        md += model_table(intel["overall"]) + [""]
        if intel.get("test_recent"):
            md += [(f"Newest posts (labels scaled by growth curves, less reliable; "
                   f"n={intel['test_recent']['n_test']}):"), ""]
            md += model_table(intel["test_recent"]["overall"]) + [""]
    else:
        md += [_missing("train"), ""]
    md += ["### Baseline 2: LLM guess", ""]
    if evaluation and evaluation.get("llm_subset"):
        md += [(f"All models scored on the {evaluation['llm_subset']['n_test']} test posts the "
               "LLM answered:"), ""] + model_table(evaluation["llm_subset"]["overall"]) + [""]
        paired = evaluation["llm_subset"].get("paired", [])
        if paired:
            md += [("Paired difference in error (same posts; the 95% interval resamples whole "
                   "creators):"), "", "| Comparison | MAE difference | 95% interval | Reading |",
                   "|---|---|---|---|"]
            for p in paired:
                md.append(f"| {p['model']} − {p['other']} | {p['mae_diff']:+.3f} | "
                          f"{p['ci95'][0]:+.3f} to {p['ci95'][1]:+.3f} | "
                          f"{p['verdict'].split(': ', 1)[-1]} |")
            md += ["", ("Negative means the model's error is lower. On typical error the model "
                        "and an LLM can be close; the difference that matters for planning is "
                        "the range: a plan built on ranges that hold less often than promised "
                        "takes risk it does not show. The LLM's answers also cannot be "
                        "reproduced exactly or traced to data, which is why the co-pilot never "
                        "lets the language model produce numbers."), ""]
    else:
        md += [("_Not run yet (paid). `make llm-estimate` prints the cost, `make llm-baseline` "
               "runs it with a hard cap, then `make evaluate`._"), ""]
    if text:
        md += [(f"Text model (titles, tags): out-of-fold Spearman "
               f"{_f(text.get('oof_spearman'))}; used as one feature."), ""]

    md += ["## Influencer Intel: creator-level forecast (the planner's input)", ""]
    if creator:
        md += model_table(creator["overall"]) + [""]
        if creator.get("by_size"):
            md += ["| Creator size | n | C1 MAE | C0 MAE | C1 coverage |", "|---|---|---|---|---|"]
            for band, v in creator["by_size"].items():
                c1, c0 = v.get("C1_lgbm_cqr", {}), v.get("C0_recent_median", {})
                md.append(f"| {band} | {c1.get('n')} | {_f(c1.get('mae'))} | "
                          f"{_f(c0.get('mae'))} | {_pct(c1.get('coverage'))} |")
            md += [""]
        md += [(f"Residual correlation of creators in the same niche and week (ICC): "
               f"{_f(creator.get('residual_icc_niche_week'))}. The optimizer uses it so a plan "
               "cannot hide risk by stacking one niche."), ""]
        md += [("Features describe the creator as of the window start: their newest post "
                "before it and a 90-day profile. An earlier version used the first post inside "
                "the window, which planning cannot know; scores here are after that fix."), ""]
    else:
        md += [_missing("train-creator"), ""]

    md += selection_section(selection)

    # ---- trend
    md += ["## Trend Scout", ""]
    if trend:
        md += [("| Horizon (weeks) | n | MAE | Error vs random walk | vs seasonal naive | "
               "Direction accuracy | 80% coverage |"), "|---|---|---|---|---|---|---|"]
        for h, v in (trend.get("by_horizon") or {}).items():
            t1 = v.get("T1_lgbm_cqr", {})
            def rel(b, t1=t1, v=v):
                if t1.get("mae") and v.get(b, {}).get("mae"):
                    return f"{100 * (t1['mae'] / v[b]['mae'] - 1):+.1f}%"
                return "–"
            md.append(f"| {h} | {v.get('n')} | {_f(t1.get('mae'))} | {rel('T0_random_walk')} | "
                      f"{rel('T0b_seasonal_naive')} | {_pct(v.get('direction_accuracy'))} | "
                      f"{_pct(t1.get('coverage'))} |")
        chk = trend.get("creator_lift_check") or {}
        md += ["", (f"Link from niche trend to creator views: Spearman {_f(chk.get('spearman'))} "
               f"(n={chk.get('n')}). Weak, so the planner uses trends only as a tie-breaker."),
               "", f"_{trend.get('note', '')}_", ""]
    else:
        md += [_missing("trend"), ""]

    # ---- audit
    md += ["## Campaign Auditor", ""]
    if audit is not None:
        col = next((c for c in ("review", "audit_review") if c in audit), None)
        counts = audit[col].value_counts().to_dict() if col else {}
        md += [f"{len(audit)} creators reviewed: " +
               (", ".join(f"{v} {k}" for k, v in counts.items()) or "no review column") + ".",
               ""]
        if "main_content_type" in audit:
            mix = audit["main_content_type"].value_counts().head(6)
            md += ["Main content type per creator (content classification): " +
                   ", ".join(f"{k} {v}" for k, v in mix.items()) + ".", ""]
        sig = [c for c in AUDIT_SIGNALS if c in audit]
        if sig:
            md += ["Signals raised (creators): " + ", ".join(
                f"{c.replace('_', ' ')} {int(audit[c].sum())}" for c in sig) + ".", ""]
        if content:
            md += ["### Content classification", "",
                   ("A classifier on the multilingual e5 embeddings of title and tags "
                    "(logistic regression, trained on rule labels"
                    + (" and LLM gold labels" if content.get("test_gold") else "")
                    + f"; {content['creators']['test']} creators held out, never trained on). "
                    f"Answers below confidence {content['threshold']} stay “other”."), ""]
            cov = content.get("test_coverage", {})
            md += [("Held-out creators' videos with a content type: rules alone "
                    f"{_pct(cov.get('rules'))}, rules then model "
                    f"{_pct(cov.get('rules then model'))}."), ""]
            if content.get("test_gold"):
                gn = next(iter(content["test_gold"].values()))["n"]
                md += [(f"Against gold labels on held-out creators (n={gn}; labels made by an "
                        "LLM from title, tags and description; spot-check advised"
                        + ("; too few to read as accuracy" if gn < 60 else "") + "):"), "",
                       "| Method | Accuracy | Macro F1 | Labelled (not other) |",
                       "|---|---|---|---|"]
                for k, v in content["test_gold"].items():
                    md.append(f"| {k} | {_pct(v['accuracy'])} | {v['macro_f1']:.3f} | "
                              f"{_pct(v['labelled_not_other'])} |")
                md.append("")
            if content.get("test_weak_labels"):
                w = content["test_weak_labels"]
                md += [(f"On rule-labelled videos of held-out creators the model agrees with "
                        f"the rule {_pct(w['accuracy'])} of the time (macro F1 "
                        f"{w['macro_f1']:.3f}): it learnt what the rules mean, not one "
                        "channel's words."), ""]
        md += [
               ("Notes are reasons for a person to look closer before booking, never evidence "
               "of wrongdoing. There is no ground truth for unusual activity in public data, "
               "so this agent is reported by what it flags, not by accuracy."), ""]
    else:
        md += [_missing("audit"), ""]

    # ---- planner
    md += ["## Planner backtest", ""]
    if plan_bt and plan_bt.get("campaigns"):
        md += [(f"{plan_bt['campaigns']} campaigns from {plan_bt.get('starts')} start dates in the "
               f"test period. {plan_bt.get('note', '')}. “Hindsight pick” knows the real "
               "outcomes and picks greedily by views per rupee: a strong reference, not the "
               "true optimum, so the planner can beat it."), "",
               ("| Budget | Campaigns | Planner | Most followed | Most viewed | Random | "
               "Hindsight pick | Planner vs most followed | Share of hindsight |"),
               "|---|---|---|---|---|---|---|---|---|"]
        for k, v in plan_bt.items():
            if k.startswith("budget_") and isinstance(v, dict):
                t = v["total_views"]
                md.append(f"| {k.replace('budget_', '').replace('pct', '%')} | {v['campaigns']} | "
                          f"{t['planner']:,} | {t['most_followed']:,} | {t['most_viewed']:,} | "
                          f"{t['random']:,} | {t['oracle']:,} | "
                          f"{v['planner_vs_most_followed_pct']:+.1f}% | "
                          f"{_pct(v['planner_share_of_oracle'])} |")
        prom = [(k, v["promise"]) for k, v in plan_bt.items()
                if k.startswith("budget_") and isinstance(v, dict) and v.get("promise")]
        if prom:
            md += ["", ("Did the planner's own picks deliver what it promised? An optimizer picks "
                        "the creators whose forecasts look best, so those forecasts can be too "
                        "high (winner's curse). Real total ÷ the forecast it bought (sum of P50s), "
                        "against the same ratio over every candidate:"), "",
                   ("| Budget | Planner: real ÷ promised | Whole pool: real ÷ forecast "
                   "| Picked creators inside their 80% range |"), "|---|---|---|---|"]
            for k, pr in prom:
                md.append(f"| {k.replace('budget_', '').replace('pct', '%')} | "
                          f"{_f(pr['planner_real_vs_promised'], 2)} | "
                          f"{_f(pr['pool_real_vs_promised'], 2)} | "
                          f"{_pct(pr['planner_creators_in_80pct_range'])} "
                          f"(n={pr['planner_creators']}) |")
        if plan_bt["campaigns"] < 20:
            md += ["", (f"_Only {plan_bt['campaigns']} campaigns: read as indicative, not "
                   "significant. More collection days add campaigns._")]
        md += [""]
    else:
        md += [_missing("plan-backtest"), ""]
    md += ["### Mid-campaign reallocation backtest", ""]
    if realloc and realloc.get("campaigns"):
        md += [(f"{realloc['campaigns']} replayed campaigns: median gain "
               f"{realloc.get('median_gain_pct')}%, mean {realloc.get('mean_gain_pct')}%, "
               f"{_pct(realloc.get('share_campaigns_improved'))} improved, bad case (P10) "
               f"{realloc.get('p10_gain_pct')}%."), ""]
    else:
        md += [_missing("realloc-backtest"), ""]

    # ---- calibration
    md += ["## Are the ranges honest?", ""]
    if calib:
        est = calib.get("s_post_train_estimate", {})
        md += [(f"- Post-to-post noise around a creator's level (s_post), estimated on "
               f"**training** posts from {est.get('pairs')} same-window pairs: "
               f"{_f(est.get('s_post'))} (log scale; by format {json.dumps(est.get('by_format', {}))}). "
               f"Config default was {calib.get('s_post_config')}; the planner now uses the estimate."),
               (f"- Single test posts inside their 80% range, by s_post: "
               f"{json.dumps(calib.get('single_post_coverage_80', {}))}. "
               f"The s_post that would give exactly 80% on test is "
               f"{calib.get('s_post_for_80pct_on_test')} (shown, not used).")]
        pn = calib.get("post_noise") or calib.get("post_noise_train") or {}
        old = calib.get("post_noise_train_all_ages") or {}
        if pn:
            line = (f"- Shape of post noise for plan totals ({pn['n']} {pn.get('source', 'posts')}, "
                    "each against the median of the creator's other posts in the same window): "
                    f"summed in views it adds ×{pn['mean_multiplier_real']} on average; a normal "
                    f"curve with the same spread would add ×{pn['mean_multiplier_if_normal']}.")
            if old and not str(pn.get("source", "")).startswith("training"):
                line += (f" Training posts of all ages would add ×{old['mean_multiplier_real']}: "
                         "their views were read months after posting and scaled back to 30 days "
                         "with an average growth curve, which cannot undo a late viral run, so "
                         "they are not used for this.")
            md += [line]
        ch = calib.get("chosen_post_noise") or {}
        vp = calib.get("validation_portfolio") or {}
        if ch:
            line = f"- Post noise used for plan totals: **{ch['setting']}** ({ch['how']})."
            if vp.get("coverage_80"):
                line += " Validation portfolios: " + ", ".join(
                    f"{k} {_pct(v)}" for k, v in vp["coverage_80"].items()) + "."
            md += [line]
        md += [""]
        pf = calib.get("portfolio", {})
        if pf.get("coverage_80"):
            md += [(f"Plan totals: {pf['portfolios']} random portfolios of "
                   f"{pf['creators_each']} real test creators (their real posts, up to 3 each):"),
                   "", ("| Simulation | 80% range held the real total | Real total below P10 "
                        "| above P90 | Range width / P50 |"),
                   "|---|---|---|---|---|"]
            for k, v in pf["coverage_80"].items():
                md.append(f"| {k} | {_pct(v)} | {_pct(pf.get('below_p10', {}).get(k))} | "
                          f"{_pct(pf.get('above_p90', {}).get(k))} | "
                          f"{pf['range_width_vs_p50'][k]} |")
            b, a = pf.get("below_p10", {}).get(first0 := next(iter(pf["coverage_80"]))), \
                pf.get("above_p90", {}).get(first0)
            if b is not None and a is not None and max(a, b) > 2 * max(min(a, b), 0.02):
                low = b > a
                worst = (min if low else max)(pf.get("by_window") or [{}],
                                              key=lambda w: w.get("real_total_vs_p50_median", 1))
                ws = [w.get("real_total_vs_p50_median") for w in pf.get("by_window") or []]
                ws = [w for w in ws if w is not None]
                every = len(ws) >= 2 and (all(w < 0.8 for w in ws) if low else all(w > 1.25 for w in ws))
                if every:
                    why = (f"It happens in every start window ({len(ws)}), so this setting "
                           f"{'over' if low else 'under'}states plan totals: a systematic bias, "
                           "not one unlucky period.")
                elif worst.get("start"):
                    why = (f"Most of it is the window starting {worst['start']} (real total "
                           f"{worst['real_total_vs_p50_median']}× the P50), so it reads as a "
                           "period-wide shift the forecast did not see coming; more test "
                           "windows will show whether it repeats.")
                else:
                    why = ""
                md += ["", (f"Misses are one-sided: the real total fell {'below' if low else 'above'}"
                            f" the range {_pct(max(a, b))} of the time against "
                            f"{_pct(min(a, b))} on the other side. " + why)]
            if pf.get("by_window"):
                md += ["", "Real total ÷ simulated P50 by start window (1.0 is on target):", "",
                       "| Window | " + " | ".join(pf["coverage_80"]) + " |",
                       "|---|" + "---|" * len(pf["coverage_80"])]
                for w in pf["by_window"]:
                    bs = w.get("by_setting") or {}
                    md.append(f"| {w['start']} | " + " | ".join(
                        str(bs.get(k, w['real_total_vs_p50_median'] if i == 0 else '–'))
                        for i, k in enumerate(pf["coverage_80"])) + " |")
            rh = calib.get("chosen_post_noise", {}).get("rule_history")
            if rh:
                md += ["", f"_Rule change, disclosed: {rh}_"]
            first = next(iter(pf["coverage_80"]))
            md += ["", (f"Target is 80%. The planner's setting is "
                        f"{_coverage_words(pf['coverage_80'][first])}. The other rows show "
                        "what each part of the simulation adds: without post noise the range "
                        "of a plan total is narrower and misses more often."), ""]
    else:
        md += [_missing("plan-calibrate"), ""]

    # ---- leakage
    from sir.intel.evaluate import LEAKAGE_NOTE
    md += ["## Leakage disclosure", "", LEAKAGE_NOTE, "",
           ("- Features use only posts published 28+ days earlier; a test randomises every later "
           "outcome and checks the features do not move (`tests/test_features.py`)."),
           ("- Subscriber counts are not model features (the API only gives today's count). The "
           "most-followed backtest strategy uses counts as of collection, which slightly "
           "favours it."),
           ("- Topic clusters are fitted on training posts only; trend features use pageviews up "
           "to the day before a post."),
           ("- The text model's predictions for training posts come from folds that never saw "
           "that creator."),
           ("- Creator-level rows use only posts published before the forecast window starts "
           "(tested by scrambling the window's posts, `tests/test_model_v2.py`)."),
           ("- Model selection (tuning, ensemble, features) reads train and validation only; "
           "its winner is scored on validation's calibration half, which then also fits the "
           "conformal ranges."),
           ("- s_post comes from training posts; the creator model's ranges are calibrated on "
           "the validation split. The test split is used only to report."),
           ("- The LLM baseline sees post titles, so it may recognise famous channels; it is "
           "given the same information a planner would have, no more."),
           ("- Prices are an assumed rate card on usual views, the same for every strategy; real "
           "quotes replace it (`--quotes`)."), ""]

    if plan:
        md += ["## Example plan (₹{:,.0f})".format(plan.get("budget", 0)), "",
               (f"{plan.get('creators')} creators, {plan.get('posts')} posts, total views P10/P50/P90 "
               f"{', '.join(f'{v:,.0f}' for v in plan.get('total_views_p10_p50_p90', []))}, "
               f"₹{plan.get('cost_per_1000_views_p50')} per 1,000 views."), ""]

    data = {"intel": intel, "evaluation": evaluation, "creator": creator, "text": text,
            "trend": trend, "realloc_backtest": realloc, "plan_backtest": plan_bt,
            "calibration": calib, "content": content, "plan": plan, "selection": selection,
            "split": ({k: spec.get(k) for k in ("split_boundaries", "fingerprint")}
                      if spec else None),
            "dataset": _dataset_summary(features_dir),
            "audit": _audit_summary(audit)}
    return "\n".join(md) + "\n", data


def _dataset_summary(features_dir: Path) -> dict | None:
    """Counts only (no creator rows): what the PDF report says about the data."""
    p = features_dir / "dataset_v1.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p)
    who = next((c for c in ("channel_id", "anon_id") if c in d), None)
    out = {"videos": len(d), "channels": int(d[who].nunique()) if who else None}
    if "published_at" in d:
        t = pd.to_datetime(d["published_at"])
        out["published_from"], out["published_to"] = str(t.min())[:10], str(t.max())[:10]
    for c in ("split", "niche", "format_group"):
        if c in d:
            out[f"by_{c}"] = d[c].astype(str).value_counts().to_dict()
    return out


def _audit_summary(audit: pd.DataFrame | None) -> dict | None:
    if audit is None:
        return None
    col = next((c for c in ("review", "audit_review") if c in audit), None)
    return {"creators": len(audit),
            "review": audit[col].value_counts().to_dict() if col else {},
            "signals": {c: int(audit[c].sum()) for c in AUDIT_SIGNALS if c in audit},
            "content_mix": (audit["main_content_type"].value_counts().head(8).to_dict()
                            if "main_content_type" in audit else {})}


def write_report(models_dir: Path, features_dir: Path, out_dir: Path) -> dict:
    md, data = build_report(models_dir, features_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.md").write_text(md)
    (out_dir / "eval_report.json").write_text(json.dumps(data, indent=2, default=str))
    return {"written": [str(out_dir / "eval_report.md"), str(out_dir / "eval_report.json")]}
