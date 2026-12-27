"""Planner: loads every agent's output once and answers planning questions.
Day 7's co-pilot calls these methods as tools; it never computes numbers itself."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sir import progress
from sir.plan.arbitration import arbitrate
from sir.plan.candidates import build_candidates
from sir.plan.counterfactual import budget_curve, change_budget, price_sensitivity, why_not
from sir.plan.optimizer import optimize, public


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


class Planner:
    def __init__(self, data_dir: Path, cfg: dict, subscribers: pd.DataFrame | None = None,
                 quotes: pd.DataFrame | None = None):
        fdir, mdir = data_dir / "features", data_dir / "models"
        self.cfg = json.loads(json.dumps(cfg))
        # same loader as training: adds topics and the out-of-fold text prediction,
        # which the creator model uses as features
        from sir.config import load_yaml
        from sir.intel.creator import CREATOR_VERSION, CreatorModel
        from sir.intel.data import load_frame

        use_topics = load_yaml("intel.yaml")["features"]["use_topics"]
        df, _ = load_frame(fdir, use_topics)
        self.now = df["published_at"].max()  # "today" = newest collected post
        model = CreatorModel(mdir / CREATOR_VERSION)
        audit_p = mdir / "audit_v1" / "creator_audit.parquet"
        outlook_p = mdir / "trend_v1" / "outlook.parquet"
        audit = pd.read_parquet(audit_p) if audit_p.exists() else None
        outlook = pd.read_parquet(outlook_p) if outlook_p.exists() else None
        trend = _read_json(mdir / "trend_v1" / "metrics.json")
        icc = model.meta.get("residual_icc")
        if icc:
            self.cfg["optimizer"]["rho"] = float(max(icc, 0.05))
        calib = _read_json(mdir / "plans" / "calibration.json")
        if calib.get("recommended_s_post") is not None:   # from `make plan-calibrate`
            self.cfg["optimizer"]["s_post"] = float(calib["recommended_s_post"])
        if calib.get("recommended_post_noise_quantiles"):   # real noise shape, training posts
            self.cfg["optimizer"]["post_noise_quantiles"] = calib["recommended_post_noise_quantiles"]
        self.evidence = {
            "trend_creator_spearman": (trend.get("creator_lift_check") or {}).get("spearman"),
            "niche_correlation_rho": self.cfg["optimizer"]["rho"],
            "s_post": self.cfg["optimizer"]["s_post"],
            "s_post_source": ("training posts" if calib.get("recommended_s_post") is not None
                              else "config"),
            "post_noise": (calib.get("chosen_post_noise") or {}).get("setting", "normal"),
            "audit_available": audit is not None, "trend_available": outlook is not None,
        }
        self.candidates = build_candidates(df, model, self.cfg, audit, outlook, subscribers,
                                           quotes)
        self.c = None
        self.plan_ = None

    # ---- demo bundle: what a deployed prototype needs, without the raw data
    BUNDLE_DROP = ("channel_id", "subscribers")   # real IDs and exact counts stay home

    def save_bundle(self, out: Path) -> dict:
        """Pseudonymised candidates + settings, enough to serve the planner and co-pilot.
        Drops the real channel ID and subscriber counts; creators stay cr_ pseudonyms."""
        out.mkdir(parents=True, exist_ok=True)
        c = self.candidates.drop(columns=[x for x in self.BUNDLE_DROP if x in self.candidates])
        if "last_post" in c:   # day, not the exact second: harder to match to a real upload
            c = c.assign(last_post=pd.to_datetime(c["last_post"]).dt.floor("D"))
        c.to_json(out / "candidates.json", orient="records", date_format="iso", indent=0)
        meta = {"now": str(self.now), "evidence": self.evidence,
                "optimizer": {k: self.cfg["optimizer"][k]
                              for k in ("rho", "s_post", "post_noise_quantiles")
                              if k in self.cfg["optimizer"]},
                "rate_card": self.cfg["rate_card"], "creators": len(c),
                "dropped_columns": [x for x in self.BUNDLE_DROP if x in self.candidates]}
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        return {"written": [str(out / "candidates.json"), str(out / "meta.json")],
                "creators": len(c)}

    @classmethod
    def from_bundle(cls, path: Path, cfg: dict) -> Planner:
        pl = cls.__new__(cls)
        meta = json.loads((path / "meta.json").read_text())
        pl.cfg = json.loads(json.dumps(cfg))
        pl.cfg["optimizer"].update(meta["optimizer"])
        pl.cfg["rate_card"] = meta["rate_card"]   # prices must match the bundled costs
        pl.now = pd.Timestamp(meta["now"])
        pl.evidence = meta["evidence"] | {"source": "demo bundle"}
        c = pd.read_json(path / "candidates.json", orient="records")
        if "last_post" in c:
            lp = pd.to_datetime(c["last_post"], utc=True)
            c["last_post"] = lp if pl.now.tzinfo is not None else lp.dt.tz_localize(None)
        pl.candidates, pl.c, pl.plan_ = c, None, None
        return pl

    def plan(self, budget: float, brief: dict | None = None, risk: float | None = None) -> dict:
        b = brief or {}
        progress.report("brief", "Reading the brief",
                        f"{progress.inr(budget)} · {', '.join(b.get('niches') or []) or 'all niches'}"
                        f" · {b.get('format') or 'any'} format · "
                        f"{len(self.candidates):,} creators to consider")
        self.c = arbitrate(self.candidates, self.cfg, self.evidence, brief, self.now)
        c = self.c
        rules: dict[str, int] = {}
        for ds in c["decisions"]:
            for d in json.loads(ds):
                rules[d["rule"]] = rules.get(d["rule"], 0) + 1
        held = int((c["audit_review"] == "closer look advised").sum()) if "audit_review" in c else 0
        minor = int((c["audit_review"] == "minor note").sum()) if "audit_review" in c else 0
        trend = sum(v for k, v in rules.items() if "trend" in k)
        progress.report("agents", "Three agents weigh in",
                        f"Influencer Intel: a calibrated 30-day forecast for each of "
                        f"{len(c):,} · Campaign Auditor: {held} held back, {minor} minor notes"
                        f" · Trend Scout: {trend} nudged · "
                        f"{int((c['status'] == 'excluded').sum()):,} outside the brief")
        self.plan_ = optimize(self.c, budget, self.cfg, risk)
        progress.report("done", "Plan ready",
                        f"{self.plan_['creators']} creators, {self.plan_['posts']} posts · "
                        f"{progress.views(self.plan_['total_views_p10_p50_p90'][1])} views expected")
        out = public(self.plan_)
        out["candidates"] = {"total": len(self.c),
                             "excluded": int((self.c["status"] == "excluded").sum()),
                             "adjusted": int((self.c["status"] == "adjusted").sum())}
        out["conflicts"] = [{"creator": r.creator, **d} for r in self.c.itertuples()
                            for d in json.loads(r.decisions) if d.get("conflict")
                            or d["rule"] == "audit_closer_look"][:20]
        out["assumptions"] = {
            "prices": "rate card: Rs " + ", ".join(
                f"{k} {v}/1000 views" for k, v in self.cfg["rate_card"]["cpm_inr"].items())
            + f", minimum Rs {self.cfg['rate_card']['min_fee_inr']}" ,
            "niche_correlation": self.cfg["optimizer"]["rho"],
            "views": "30-day views per post, 80% ranges from the calibrated creator forecast"}
        out["evidence"] = self.evidence
        rules: dict[str, int] = {}
        for ds in self.c["decisions"]:
            for d in json.loads(ds):
                rules[d["rule"]] = rules.get(d["rule"], 0) + 1
        out["rule_counts"] = rules
        return out

    def _need_plan(self):
        if self.plan_ is None:
            raise ValueError("make a plan first")

    def why_not(self, creator: str) -> dict:
        self._need_plan()
        return why_not(self.c, self.plan_, creator, self.cfg)

    def change_budget(self, new_budget: float) -> dict:
        self._need_plan()
        return change_budget(self.c, self.plan_, new_budget, self.cfg)

    def budget_curve(self, budgets) -> list[dict]:
        self._need_plan()
        return budget_curve(self.c, self.plan_, budgets, self.cfg)

    def price_sensitivity(self, pct: float = 0.2) -> dict:
        self._need_plan()
        return price_sensitivity(self.c, self.plan_, self.cfg, pct)
