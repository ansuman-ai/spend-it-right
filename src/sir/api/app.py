"""FastAPI backend.

POST /chat            {session_id?, message}  -> answer, tool trace, number check, cost
POST /plan            direct plan without the language model (same tools)
POST /tool/{name}     run any co-pilot tool directly on a session (for the UI's buttons)
GET  /health

The planner loads once at start; each session has its own brief and plan.
Run: uvicorn sir.api.app:app --port 8000   (or `make api`)
"""

from __future__ import annotations

import os
import uuid
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sir.config import get_settings, load_yaml
from sir.copilot.tools import TOOLS, Toolbox

TOOL_NAMES = {t["name"] for t in TOOLS}


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class PlanIn(BaseModel):
    budget_inr: float = Field(gt=0)
    niches: list[str] | None = None
    format: str = "any"
    risk: float | None = Field(default=None, ge=0, le=1)
    session_id: str | None = None


def create_app(planner=None, client_factory=None, realloc_cfg=None, curve=None) -> FastAPI:
    app = FastAPI(title="Spend It Right", version="0.7")
    cfg = load_yaml("plan.yaml")
    sessions: dict[str, dict] = {}

    @lru_cache(maxsize=1)
    def get_planner():
        if planner is not None:
            return planner
        from sir.plan.service import Planner

        settings = get_settings()
        return Planner(settings.data_dir, cfg)

    def session(sid: str | None) -> tuple[str, dict]:
        if sid and sid in sessions:
            return sid, sessions[sid]
        if len(sessions) > 200:  # keep memory bounded
            sessions.pop(next(iter(sessions)))
        sid = sid or uuid.uuid4().hex[:12]
        sessions[sid] = {"toolbox": Toolbox(get_planner(), realloc_cfg, curve),
                         "copilot": None}
        return sid, sessions[sid]

    def make_client():
        if client_factory is not None:
            return client_factory()
        import anthropic

        return anthropic.Anthropic()

    @app.get("/health")
    def health():
        return {"ok": True, "llm_key_set": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "sessions": len(sessions)}

    @app.post("/chat")
    def chat(body: ChatIn):
        from sir.copilot.agent import Copilot

        sid, s = session(body.session_id)
        if s["copilot"] is None:
            s["copilot"] = Copilot(s["toolbox"], make_client(), cfg["copilot"])
        try:
            t = s["copilot"].ask(body.message)
        except RuntimeError as e:
            raise HTTPException(429, str(e)) from e
        return {"session_id": sid, "answer": t.answer, "tool_calls": t.tool_calls,
                "unsupported_numbers": t.unsupported_numbers, "stop_reason": t.stop_reason,
                "usd": round(t.usd, 4), "usd_total": round(s["copilot"].cost.spent, 4)}

    @app.post("/plan")
    def plan(body: PlanIn):
        sid, s = session(body.session_id)
        try:
            out = s["toolbox"].run("make_plan", body.model_dump(exclude={"session_id"}))
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"session_id": sid, "plan": out}

    @app.post("/tool/{name}")
    def tool(name: str, args: dict, session_id: str | None = None):
        if name not in TOOL_NAMES:
            raise HTTPException(404, f"unknown tool {name}")
        sid, s = session(session_id)
        try:
            return {"session_id": sid, "result": s["toolbox"].run(name, args)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    return app


app = create_app()
