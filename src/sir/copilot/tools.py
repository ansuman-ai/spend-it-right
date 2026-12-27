"""Tools the co-pilot can call. Each runs deterministic code (sir.plan, sir.audit,
sir.trend) and returns JSON; the language model never computes a number itself."""

from __future__ import annotations

import copy
import inspect
import json

import numpy as np
import pandas as pd

from sir.plan.service import Planner

TOOLS = [
    {"name": "make_plan",
     "description": "Build a creator spending plan for a budget in rupees. Returns the "
                    "allocation (creator pseudonyms, posts, spend, 80% view ranges), total "
                    "views P10/P50/P90, cost per 1,000 views, excluded/adjusted counts, "
                    "agent conflicts and the assumptions (prices are an assumed rate card).",
     "input_schema": {"type": "object", "properties": {
         "budget_inr": {"type": "number", "description": "total budget in rupees"},
         "niches": {"type": "array", "items": {"type": "string"},
                    "description": "niche keys to restrict to; omit for all"},
         "format": {"type": "string", "enum": ["any", "long", "short"]},
         "risk": {"type": "number", "description": "0 = maximise expected views, 1 = "
                  "protect the bad case; default 0.3"},
         "adopt": {"type": "boolean", "description": "true (default): this becomes the "
                   "current plan the user sees. false: a side calculation for comparison "
                   "(e.g. one niche at a time); the current plan stays as it was"}},
         "required": ["budget_inr"]}},
    {"name": "why_not",
     "description": "Explain why a creator is not in the current plan, what forcing them in "
                    "would cost, and the price or views that would get them in.",
     "input_schema": {"type": "object", "properties": {
         "creator": {"type": "string", "description": "pseudonym like cr_0123abcd4567"}},
         "required": ["creator"]}},
    {"name": "change_budget",
     "description": "Re-plan the current brief at a new budget and list what changes, with "
                    "the views change and cost per 1,000 views before and after.",
     "input_schema": {"type": "object", "properties": {
         "new_budget_inr": {"type": "number"}}, "required": ["new_budget_inr"]}},
    {"name": "budget_curve",
     "description": "Views (P10/P50/P90) at several budgets for the current brief, and the "
                    "extra views each extra 1,000 rupees buys.",
     "input_schema": {"type": "object", "properties": {
         "budgets_inr": {"type": "array", "items": {"type": "number"}}},
         "required": ["budgets_inr"]}},
    {"name": "price_sensitivity",
     "description": "How the current plan changes if the assumed prices are 20% off.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "creator_details",
     "description": "One creator's forecast, price, audit review notes, content profile and "
                    "every arbitration decision about them.",
     "input_schema": {"type": "object", "properties": {"creator": {"type": "string"}},
                      "required": ["creator"]}},
    {"name": "trend_outlook",
     "description": "Trend Scout's 4-week niche interest outlook (vs all niches, with 80% "
                    "range) and how strongly trends have related to creator views.",
     "input_schema": {"type": "object", "properties": {
         "niches": {"type": "array", "items": {"type": "string"}}}}},
    {"name": "mid_campaign_update",
     "description": "After posts go live: update each creator from early view counts and "
                    "move the unspent budget, with the chance the new plan beats the old.",
     "input_schema": {"type": "object", "properties": {
         "readings": {"type": "array", "items": {"type": "object", "properties": {
             "creator": {"type": "string"}, "age_days": {"type": "number"},
             "views": {"type": "number"}}, "required": ["creator", "age_days", "views"]}},
         "budget_left_inr": {"type": "number", "description": "unspent budget; default: "
                             "the cost of the booked posts not yet live"},
         "cancellable": {"type": "boolean", "description": "booked posts not yet live "
                         "can be cancelled (default true)"}},
         "required": ["readings"]}},
]


def _clean(o):
    """JSON-safe: numpy -> python, NaN -> None, drop internal keys."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


class Toolbox:
    """Per-conversation state (current brief and plan) over a shared Planner."""

    def __init__(self, planner: Planner, realloc_cfg: dict | None = None, curve=None):
        self.pl = copy.copy(planner)  # shares candidates; own plan state
        self.pl.plan_, self.pl.c = None, None
        self.realloc_cfg, self.curve = realloc_cfg, curve
        self.brief: dict = {}
        self.last_plan: dict | None = None

    def run(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            raise ValueError(f"unknown tool {name}")
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as e:   # wrong or missing arguments: the caller's mistake, not a crash
            raise ValueError(f"bad arguments for {name}: {e}") from None
        return _clean(fn(**args))

    # ------------------------------------------------------------------ tools
    def t_make_plan(self, budget_inr, niches=None, format="any", risk=None, adopt=True):
        if not adopt:
            saved = (self.pl.plan_, self.pl.c, self.brief, self.last_plan)
            try:
                return self.t_make_plan(budget_inr, niches, format, risk, adopt=True)
            finally:
                self.pl.plan_, self.pl.c, self.brief, self.last_plan = saved
        if budget_inr <= 0:
            raise ValueError("budget must be positive")
        known = set(self.pl.candidates["niche"])
        bad = [n for n in (niches or []) if n not in known]
        if bad:
            raise ValueError(f"unknown niches {bad}; known: {sorted(known)}")
        self.brief = {"niches": niches, "format": format}
        out = self.pl.plan(float(budget_inr), self.brief, risk)
        self.last_plan = _clean(out)          # full plan for the web app
        short = dict(out)
        short["allocation"] = out["allocation"][:25]   # the model sees the top 25
        return short

    def _need(self):
        if self.pl.plan_ is None:
            raise ValueError("no plan yet: call make_plan first")

    def t_why_not(self, creator):
        self._need()
        return self.pl.why_not(creator)

    def t_change_budget(self, new_budget_inr):
        self._need()
        out = self.pl.change_budget(float(new_budget_inr))
        out["plan"]["allocation"] = out["plan"]["allocation"][:15]
        return out

    def t_budget_curve(self, budgets_inr):
        self._need()
        return {"curve": self.pl.budget_curve(sorted(float(b) for b in budgets_inr)[:8])}

    def t_price_sensitivity(self):
        self._need()
        return self.pl.price_sensitivity()

    def t_creator_details(self, creator):
        c = self.pl.c if self.pl.c is not None else self.pl.candidates
        row = c[c["creator"] == creator]
        if row.empty:
            return {"creator": creator, "found": False}
        r = row.iloc[0].to_dict()
        keep = ["creator", "niche", "main_format", "shorts_share", "usual_views",
                "views_p10", "views_p50", "views_p90", "forecast_source", "cost",
                "price_source", "audit_review", "audit_notes", "kids_share",
                "sponsored_share", "trend_vs_niches_pct", "status", "adj_views_p10",
                "adj_views_p50", "adj_views_p90", "decisions"]
        out = {k: r[k] for k in keep if k in r}
        for k in ("audit_notes", "decisions"):
            if isinstance(out.get(k), str):
                out[k] = json.loads(out[k])
        if self.pl.plan_ is not None:
            out["in_current_plan"] = creator in {a["creator"]
                                                 for a in self.pl.plan_["allocation"]}
        return out

    def t_trend_outlook(self, niches=None):
        c = self.pl.candidates.drop_duplicates("niche").set_index("niche")
        rows = [{"niche": n, "vs_all_niches_pct": c.loc[n, "trend_vs_niches_pct"],
                 "direction": c.loc[n, "trend_direction"]}
                for n in c.index if not niches or n in niches]
        return {"outlook_4_weeks": rows,
                "trend_link_to_creator_views_spearman":
                    self.pl.evidence.get("trend_creator_spearman"),
                "note": "a weak link means trends are only a tie-breaker"}

    def t_mid_campaign_update(self, readings, budget_left_inr=None, cancellable=True):
        from sir.plan.realloc import reallocate

        self._need()
        for r in readings:
            if not (float(r["views"]) >= 0):
                raise ValueError(f"views must be 0 or more (got {r['views']} for {r['creator']})")
            if not (float(r["age_days"]) > 0):
                raise ValueError(f"post age must be more than 0 days (got {r['age_days']})")
        if budget_left_inr is not None and not (float(budget_left_inr) >= 0):
            raise ValueError("budget left must be 0 or more")
        plan = self.pl.plan_
        c = self.pl.c.set_index("creator")
        seen = {r["creator"] for r in readings}
        rows = []
        for a in plan["allocation"]:
            r = c.loc[a["creator"]]
            rows.append({"creator": a["creator"], "format": r["main_format"],
                         "prior_p10": np.log1p(r["adj_views_p10"]),
                         "prior_p50": np.log1p(r["adj_views_p50"]),
                         "prior_p90": np.log1p(r["adj_views_p90"]), "cost": a["cost"],
                         "delivered": 1 if a["creator"] in seen else 0, "booked": a["posts"],
                         "max_posts": self.pl.cfg["optimizer"]["max_posts_per_creator"],
                         "cancellable": bool(cancellable)})
        unknown = seen - {r["creator"] for r in rows}
        if unknown:
            raise ValueError(f"not in the current plan: {sorted(unknown)}")
        st = pd.DataFrame(rows)
        booked_left = float(((st["booked"] - st["delivered"]).clip(lower=0) * st["cost"]).sum())
        left = booked_left if budget_left_inr is None else float(budget_left_inr)
        cfg = self.realloc_cfg or {"s_post": self.pl.cfg["optimizer"]["s_post"]}
        out = reallocate(st, pd.DataFrame(readings), left, self.curve, cfg)
        out["booked_cost_left"] = booked_left
        if left < booked_left:
            out["warning"] = ("budget left is below the cost of the posts already booked, so "
                              "posts must be cut; compare with care")
        return out
