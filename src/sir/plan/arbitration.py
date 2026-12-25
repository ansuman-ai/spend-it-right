"""Arbitration: when the agents disagree about a creator, decide with stated rules and
say why, using each agent's measured track record (never a language model's opinion).

Rules (configs/plan.yaml, `arbitration`):
1. Auditor "closer look advised" -> excluded unless the brand allows it; the forecast
   is not trusted over unexplained numbers.
2. Auditor "minor note" -> kept, but the forecast is cut by `minor_haircut` and its
   range widened by `minor_widen`, so the optimizer prefers clean alternatives.
3. Trend Scout vs Influencer Intel: the trend can only nudge the forecast, with a
   weight proportional to its measured link to creator views (creator_lift_check);
   when that link is weak the conflict is reported and the forecast wins.
4. Cold-start creators (niche prior, no own history) get a wider range.

Widening is mean-preserving. Views are log-normal, so a wider range around the same
median would RAISE expected views by exp((tau_new^2 - tau^2) / 2): +35% for a cold
start, more than undoing the minor-note haircut. Uncertainty would earn a bonus. The
median is lowered by that amount instead, so a wider range keeps the expected views
and only worsens the bad case, which the optimizer's risk term then charges for.
5. Brand rules: niches allowed, format, kids content, last post too old -> excluded.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

Z90 = 1.2815515655446004


def arbitrate(c: pd.DataFrame, cfg: dict, evidence: dict, brief: dict | None = None,
              now: pd.Timestamp | None = None) -> pd.DataFrame:
    a, brief = cfg["arbitration"], brief or {}
    out = c.copy()
    out["status"], out["m"], out["tau_adj"] = "eligible", out["log_views_p50"], out["tau"]
    decisions: list[list[dict]] = [[] for _ in range(len(out))]
    trend_rho = float(evidence.get("trend_creator_spearman") or 0.0)
    w_trend = a["trend_max_weight"] * max(0.0, trend_rho - a["trend_min_link"]) / \
        max(1e-9, 1 - a["trend_min_link"])
    now = now or pd.Timestamp.now(tz="UTC")

    for i, r in enumerate(out.itertuples()):
        d = decisions[i]
        if brief.get("niches") and r.niche not in brief["niches"]:
            out.iat[i, out.columns.get_loc("status")] = "excluded"
            d.append({"rule": "brief_niche", "says": f"niche {r.niche} not in the brief"})
            continue
        fmt = brief.get("format", "any")
        if fmt != "any" and r.main_format != fmt:
            out.iat[i, out.columns.get_loc("status")] = "excluded"
            d.append({"rule": "brief_format", "says": f"mostly posts {r.main_format} videos"})
            continue
        if not brief.get("allow_kids", False) and (getattr(r, "kids_share", 0) or 0) > 0.5:
            out.iat[i, out.columns.get_loc("status")] = "excluded"
            d.append({"rule": "kids_content", "says": "most videos are made for kids; "
                      "brand ads are restricted on those"})
            continue
        age = (now - pd.Timestamp(r.last_post)).days
        if age > a["max_days_since_post"]:
            out.iat[i, out.columns.get_loc("status")] = "excluded"
            d.append({"rule": "inactive", "says": f"last post {age} days ago"})
            continue
        if r.audit_review == "closer look advised" and not brief.get("allow_flagged", False):
            out.iat[i, out.columns.get_loc("status")] = "excluded"
            d.append({"rule": "audit_closer_look", "agents": ["Auditor", "Influencer Intel"],
                      "says": f"forecast {int(r.views_p50):,} views/post, but the auditor "
                              f"noted: {', '.join(json.loads(r.audit_notes))}",
                      "resolution": "excluded until a person reviews it",
                      "why": "the forecast assumes the counts are what they seem"})
            continue
        m, tau = r.log_views_p50, r.tau
        if r.audit_review == "minor note":
            m += np.log(1 - a["minor_haircut"])
            tau *= 1 + a["minor_widen"]
            d.append({"rule": "audit_minor", "agents": ["Auditor", "Influencer Intel"],
                      "says": ", ".join(json.loads(r.audit_notes)) or "unusual overall pattern",
                      "resolution": f"kept; expected views cut {a['minor_haircut']:.0%}, "
                                    f"range widened {a['minor_widen']:.0%}"})
        if r.forecast_source == "niche_prior":
            tau *= 1 + a["cold_start_widen"]
            d.append({"rule": "cold_start", "says": "too little history; using the niche "
                      "range, widened (expected views unchanged)"})
        tv = r.trend_vs_niches_pct
        if np.isfinite(tv) and abs(tv) >= a["trend_report_pct"]:
            nudge = w_trend * np.log1p(tv / 100)
            m += nudge
            disagree = (tv < 0) != (r.log_views_p50 - r.baseline < 0)
            d.append({"rule": "trend", "agents": ["Trend Scout", "Influencer Intel"],
                      "says": f"niche interest {tv:+.1f}% vs other niches over 4 weeks; "
                              f"forecast lift {np.expm1(r.log_views_p50 - r.baseline):+.0%}",
                      "conflict": bool(disagree),
                      "resolution": (f"forecast moved {np.expm1(nudge):+.1%}" if nudge
                                     else "forecast kept"),
                      "why": f"trend's measured link to creator views is "
                             f"{trend_rho:.2f} (Spearman), so its weight is {w_trend:.2f}"})
        m -= (tau**2 - r.tau**2) / 2   # mean-preserving: see the module docstring
        out.iat[i, out.columns.get_loc("m")] = m
        out.iat[i, out.columns.get_loc("tau_adj")] = tau
        if d:
            out.iat[i, out.columns.get_loc("status")] = "adjusted"
    out["decisions"] = [json.dumps(d) for d in decisions]
    out["adj_views_p10"] = np.expm1(out["m"] - Z90 * out["tau_adj"]).round()
    out["adj_views_p50"] = np.expm1(out["m"]).round()
    out["adj_views_p90"] = np.expm1(out["m"] + Z90 * out["tau_adj"]).round()
    return out
