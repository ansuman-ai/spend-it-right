"""FastAPI backend.

POST /chat            {session_id?, message}  -> answer, tool trace, number check, cost
POST /plan            direct plan without the language model (same tools)
POST /tool/{name}     run any co-pilot tool directly on a session (for the UI's buttons)
GET  /progress        ?session_id&run  -> live steps of a running request (header X-Run)
GET  /health

The planner loads once at start; each session has its own brief and plan.
Run: uvicorn sir.api.app:app --port 8000   (or `make api`)
"""

from __future__ import annotations

import math
import os
import re
import threading
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sir import progress
from sir.config import get_settings, load_yaml
from sir.copilot.tools import TOOLS, Toolbox

TOOL_NAMES = {t["name"] for t in TOOLS}
STATIC = Path(__file__).parent / "static"


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class PlanIn(BaseModel):
    budget_inr: float = Field(gt=0)
    niches: list[str] | None = None
    format: str = "any"
    risk: float | None = Field(default=None, ge=0, le=1)
    session_id: str | None = None


def create_app(planner=None, client_factory=None, realloc_cfg=None, curve=None,
               backup_factory=None) -> FastAPI:
    app = FastAPI(title="Spend It Right", version="0.9")
    app.add_middleware(GZipMiddleware, minimum_size=1000)   # the creator list is ~400 KB raw

    # optional shared password for a hosted demo (HTTP basic auth, any user name)
    password = os.getenv("SIR_DEMO_PASSWORD")
    if password:
        import base64
        import secrets

        from fastapi import Request
        from fastapi.responses import Response

        @app.middleware("http")
        async def demo_password(request: Request, call_next):
            if request.url.path != "/health":
                auth = request.headers.get("authorization", "")
                given = ""
                if auth.lower().startswith("basic "):
                    try:
                        given = base64.b64decode(auth[6:]).decode().split(":", 1)[-1]
                    except ValueError:
                        given = ""
                if not secrets.compare_digest(given, password):
                    return Response("Password required", status_code=401,
                                    headers={"WWW-Authenticate": 'Basic realm="Spend It Right"'})
            return await call_next(request)
    cfg = load_yaml("plan.yaml")
    sessions: dict[str, dict] = {}
    # a public demo shares one API key: stop chat for everyone past this total
    max_total = float(os.getenv("SIR_MAX_USD_TOTAL", "0") or 0)   # 0 = no global cap
    spent = {"usd": 0.0}

    @lru_cache(maxsize=1)
    def get_planner():
        if planner is not None:
            return planner
        from sir.plan.service import Planner

        # deployed prototype: a pseudonymised bundle instead of the raw data
        bundle = os.getenv("SIR_BUNDLE")
        if bundle:
            return Planner.from_bundle(Path(bundle), cfg)
        settings = get_settings()
        return Planner(settings.data_dir, cfg)

    def warm():
        """Plan the brief every visitor starts with, plus its budget curve and price
        check, so the first answer comes from the cache (the host CPU is small)."""
        try:
            tb = Toolbox(get_planner(), realloc_cfg, curve)
            b = 1_000_000
            tb.run("make_plan", {"budget_inr": b, "format": "any",
                                 "risk": cfg["optimizer"]["risk"]})
            tb.run("budget_curve", {"budgets_inr": [round(b * f / 1000) * 1000 for f in
                                                    (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2)]})
            tb.run("price_sensitivity", {})
        except Exception as e:   # noqa: BLE001  (warming is optional; never block start-up)
            print(f"warm-up skipped: {e}")

    if os.getenv("SIR_WARM", "1" if os.getenv("SIR_BUNDLE") else "0") == "1":
        threading.Thread(target=warm, daemon=True).start()

    def session(sid: str | None) -> tuple[str, dict]:
        if sid and sid in sessions:
            return sid, sessions[sid]
        if sid and not re.fullmatch(r"[A-Za-z0-9_-]{6,40}", sid):
            sid = None   # the UI may name its session up front (to watch progress)
        if len(sessions) > 200:  # keep memory bounded
            sessions.pop(next(iter(sessions)))
        sid = sid or uuid.uuid4().hex[:12]
        sessions[sid] = {"toolbox": Toolbox(get_planner(), realloc_cfg, curve),
                         "copilot": None, "runs": {}}
        return sid, sessions[sid]

    def watching(s: dict, run: str | None):
        """Record this request's steps under the UI's run id (see sir/progress.py)."""
        if not run or not re.fullmatch(r"[A-Za-z0-9_-]{4,40}", run):
            return progress.watch(None)
        runs = s.setdefault("runs", {})
        runs[run] = progress.new_run()
        while len(runs) > 8:
            runs.pop(next(iter(runs)))
        return progress.watch(runs[run])

    @app.get("/progress")
    def get_progress(session_id: str, run: str):
        s = sessions.get(session_id)
        r = (s or {}).get("runs", {}).get(run)
        if r is None:
            return {"steps": [], "done": False, "known": False}
        return {"steps": [dict(x) for x in r["steps"]], "done": r["done"],
                "elapsed": r.get("elapsed"), "known": True}

    def make_client():
        if client_factory is not None:
            return client_factory()
        if not os.environ.get("ANTHROPIC_API_KEY") and backup_factory is None \
                and os.environ.get("GEMINI_API_KEY"):
            return None      # only the backup is configured
        import anthropic

        return anthropic.Anthropic()

    def make_backup():
        if backup_factory is not None:
            return backup_factory()
        if not os.environ.get("GEMINI_API_KEY"):
            return None
        from sir.copilot.gemini import GeminiClient

        return GeminiClient(model=os.environ.get("GEMINI_MODEL") or cfg["copilot"].get("backup_model"))

    def llm_status():
        return {"claude": bool(os.environ.get("ANTHROPIC_API_KEY")) or client_factory is not None,
                "gemini_backup": bool(os.environ.get("GEMINI_API_KEY")) or backup_factory is not None}

    @app.get("/health")
    def health():
        return {"ok": True, "llm_key_set": any(llm_status().values()), "llm": llm_status(),
                "sessions": len(sessions)}

    @app.get("/meta")
    def meta():
        pl = get_planner()
        c = pl.candidates
        flagged = c[c["audit_review"].isin(["closer look advised", "minor note"])]
        return {
            "niches": sorted(c["niche"].unique().tolist()),
            "candidates": len(c),
            "rate_card": cfg["rate_card"], "risk_default": cfg["optimizer"]["risk"],
            # the smallest budget that can buy one post: the minimum fee may not exceed
            # one creator's share of the budget
            "min_budget_inr": math.ceil(cfg["rate_card"]["min_fee_inr"]
                                        / cfg["optimizer"]["max_budget_share"]),
            "max_budget_share": cfg["optimizer"]["max_budget_share"],
            "evidence": pl.evidence,
            "audit": [{"creator": r.creator, "niche": r.niche, "review": r.audit_review,
                       "notes": r.audit_notes} for r in flagged.itertuples()],
            "llm_key_set": any(llm_status().values()), "llm": llm_status(),
            "as_of": str(getattr(pl, "now", "") or "")[:10],   # the past date treated as today
        }

    @app.get("/candidates")
    def candidates(session_id: str | None = None, limit: int = 2000):
        sid, s = session(session_id)
        pl = s["toolbox"].pl
        c = pl.c if pl.c is not None else pl.candidates
        chosen = {a["creator"] for a in pl.plan_["allocation"]} if pl.plan_ else set()
        cols = [x for x in ("creator", "niche", "main_format", "cost", "status",
                            "adj_views_p10", "adj_views_p50", "adj_views_p90", "views_p50",
                            "usual_views", "audit_review", "forecast_source", "hist_n") if x in c]
        rows = c[cols].assign(in_plan=c["creator"].isin(chosen)).head(limit)
        rows = rows.astype(object).where(rows.notna(), None)
        return {"session_id": sid, "candidates": rows.to_dict(orient="records")}

    @app.post("/chat")
    def chat(body: ChatIn, run: str | None = Header(default=None, alias="X-Run")):
        from sir.copilot.agent import Copilot

        if max_total and spent["usd"] >= max_total:
            raise HTTPException(429, "The demo's chat budget is used up for now. Everything "
                                     "else (plans, what-ifs, why-not) still works.")
        sid, s = session(body.session_id)
        if s["copilot"] is None:
            s["copilot"] = Copilot(s["toolbox"], make_client(), cfg["copilot"], make_backup())
        try:
            with watching(s, run):
                t = s["copilot"].ask(body.message)
        except RuntimeError as e:
            raise HTTPException(429, str(e)) from e
        spent["usd"] += t.usd
        planned = any(c["tool"] == "make_plan" and not c.get("error")
                      and c["input"].get("adopt", True) for c in t.tool_calls)
        return {"session_id": sid, "answer": t.answer, "tool_calls": t.tool_calls,
                "plan": s["toolbox"].last_plan if planned else None,
                "unsupported_numbers": t.unsupported_numbers, "stop_reason": t.stop_reason,
                "usd": round(t.usd, 4), "usd_total": round(s["copilot"].cost.spent, 4),
                "models": t.models}

    @app.post("/plan")
    def plan(body: PlanIn, run: str | None = Header(default=None, alias="X-Run")):
        sid, s = session(body.session_id)
        try:
            with watching(s, run):
                s["toolbox"].run("make_plan", body.model_dump(exclude={"session_id"}))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"session_id": sid, "plan": s["toolbox"].last_plan}

    @app.post("/tool/{name}")
    def tool(name: str, args: dict, session_id: str | None = None,
             run: str | None = Header(default=None, alias="X-Run")):
        if name not in TOOL_NAMES:
            raise HTTPException(404, f"unknown tool {name}")
        args = dict(args)
        session_id = session_id or args.pop("session_id", None)   # accept it in the body too
        args.pop("session_id", None)
        sid, s = session(session_id)
        try:
            with watching(s, run):
                return {"session_id": sid, "result": s["toolbox"].run(name, args)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(STATIC / "index.html")

    return app


app = create_app()
