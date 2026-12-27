import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sir.config import load_yaml
from sir.copilot.agent import SYSTEM, Copilot
from sir.copilot.numbers import check, collect, extract
from sir.copilot.tools import TOOLS, Toolbox
from sir.plan.service import Planner

from .test_day6 import NOW, candidates


def planner():
    pl = Planner.__new__(Planner)
    pl.cfg = load_yaml("plan.yaml")
    pl.cfg["optimizer"]["scenarios"] = 500
    pl.candidates = candidates(40).assign(usual_views=lambda d: np.expm1(d["baseline"]))
    pl.evidence = {"trend_creator_spearman": 0.06}
    pl.now, pl.c, pl.plan_ = NOW, None, None
    return pl


# ---------------------------------------------------------------------- number guard
def test_extract_units():
    vals = dict(extract("45 lakh views, Rs 2.2 crore, 4.5M, 12k, 81% and 1,000,000"))
    assert vals["45 lakh"] == 4.5e6 and vals["2.2 crore"] == 2.2e7
    assert vals["4.5M"] == 4.5e6 and vals["12k"] == 12000 and vals["1,000,000"] == 1e6
    assert extract("creator cr_00b8ec1fd787 is fine") == []
    assert [v for _, v in extract("33-65 lakh, 10 to 20%")] == [3.3e6, 6.5e6, 10, 20]


def test_check_allows_rounding_and_units_but_not_inventions():
    allowed = collect({"views": [3285584, 4545622, 6472239], "share": 0.846,
                       "pct": -37.9, "note": "costs Rs 120500"})
    ok = ("About 45 lakh views (33-65 lakh), 85% stay the same, views fall 37.9%, "
          "4,545,622 exactly, Rs 1.2 lakh per post, top 5 creators")
    assert check(ok, allowed) == []
    assert check("You will get 52 lakh views", allowed) == ["52 lakh"]
    assert check("an uplift of 23%", allowed) == ["23%"]


# -------------------------------------------------------------------------- toolbox
def test_toolbox_plan_whynot_budget_and_errors():
    tb = Toolbox(planner())
    with pytest.raises(ValueError, match="make_plan first"):
        tb.run("why_not", {"creator": "cr_000"})
    p = tb.run("make_plan", {"budget_inr": 300000})
    json.dumps(p)  # JSON-safe
    assert p["spent"] <= 300000 and "rate card" in p["assumptions"]["prices"]
    chosen = {a["creator"] for a in p["allocation"]}
    other = next(c for c in tb.pl.candidates["creator"] if c not in chosen)
    assert "answer" in tb.run("why_not", {"creator": other})
    cut = tb.run("change_budget", {"new_budget_inr": 180000})
    assert cut["budget_change_pct"] == -40.0
    d = tb.run("creator_details", {"creator": other})
    assert d["in_current_plan"] is False and isinstance(d["decisions"], list)
    with pytest.raises(ValueError, match="unknown niches"):
        tb.run("make_plan", {"budget_inr": 1e5, "niches": ["space_travel"]})


def test_toolbox_mid_campaign_update():
    tb = Toolbox(planner())
    p = tb.run("make_plan", {"budget_inr": 400000})
    a = p["allocation"]
    good, bad = a[0]["creator"], a[1]["creator"]
    readings = [{"creator": good, "age_days": 7, "views": 50 * a[0]["adj_views_p50"]},
                {"creator": bad, "age_days": 7, "views": a[1]["adj_views_p50"] / 50}]
    r = tb.run("mid_campaign_update", {"readings": readings})
    assert r["budget_left"] == r["booked_cost_left"] and "warning" not in r
    ch = {x["creator"]: x["change"] for x in r["creators"]}
    assert ch[bad] <= 0 <= ch[good]
    assert 0 <= r["simulation"]["p_new_beats_old"] <= 1


def test_sessions_do_not_share_plans():
    pl = planner()
    a, b = Toolbox(pl), Toolbox(pl)
    a.run("make_plan", {"budget_inr": 300000})
    assert b.pl.plan_ is None and pl.plan_ is None


# --------------------------------------------------------------------- agent (fake)
def block_text(t):
    return NS(type="text", text=t)


def block_tool(name, inp, i="t1"):
    return NS(type="tool_use", name=name, input=inp, id=i)


def resp(blocks, stop):
    return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=1000, output_tokens=200))


class FakeClient:
    """Plays a script; the callable steps see the conversation so far."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})  # snapshot
        step = self.script.pop(0)
        return step(kw["messages"]) if callable(step) else step


def last_tool_json(messages):
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], list):
            return json.loads(m["content"][0]["content"])
    raise AssertionError


def cfg():
    return load_yaml("plan.yaml")["copilot"]


def test_agent_uses_tool_numbers_and_passes_guard():
    def answer(messages):
        v = last_tool_json(messages)["total_views_p10_p50_p90"]
        return resp([block_text(f"Plan ready: {v[1]:,} views (range {v[0]:,} to {v[2]:,}).")],
                    "end_turn")
    fc = FakeClient([resp([block_tool("make_plan", {"budget_inr": 300000})], "tool_use"),
                     answer])
    t = Copilot(Toolbox(planner()), fc, cfg()).ask("Plan Rs 3 lakh for my brand")
    assert t.unsupported_numbers == [] and t.tool_calls[0]["tool"] == "make_plan"
    assert "Plan ready" in t.answer and t.usd > 0
    kw = fc.calls[0]
    assert kw["model"] == "claude-opus-5-6" and kw["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in kw["betas"]


def test_agent_invented_number_gets_one_correction_then_a_warning():
    fc = FakeClient([
        resp([block_tool("make_plan", {"budget_inr": 300000})], "tool_use"),
        resp([block_text("You will get 98,765,432 views.")], "end_turn"),
        resp([block_text("Still 98,765,432 views.")], "end_turn")])
    t = Copilot(Toolbox(planner()), fc, cfg()).ask("plan 3 lakh")
    assert t.unsupported_numbers == ["98,765,432"]
    assert "could not be traced" in t.answer
    assert "[number check]" in fc.calls[2]["messages"][-1]["content"]


def test_agent_tool_error_is_returned_to_model_and_refusal_is_handled():
    fc = FakeClient([resp([block_tool("why_not", {"creator": "cr_x"})], "tool_use"),
                     resp([block_text("Please make a plan first.")], "end_turn"),
                     resp([], "refusal")])
    bot = Copilot(Toolbox(planner()), fc, cfg())
    t = bot.ask("why not cr_x?")
    assert t.tool_calls[0]["error"] is True
    tr = fc.calls[1]["messages"][-1]["content"][0]
    assert tr["is_error"] and "make_plan first" in tr["content"]
    assert bot.ask("something bad").stop_reason == "refusal"


def test_agent_cost_cap():
    c = cfg() | {"max_usd_per_conversation": 0.001}
    fc = FakeClient([resp([block_text("hi")], "end_turn")])
    bot = Copilot(Toolbox(planner()), fc, c)
    bot.ask("hello")
    with pytest.raises(RuntimeError, match="cost cap"):
        bot.ask("again")


# ------------------------------------------------------------------------------ API
def test_api_plan_tool_and_chat():
    from fastapi.testclient import TestClient

    from sir.api.app import create_app

    fc = FakeClient([resp([block_text("hello")], "end_turn")])
    app = create_app(planner=planner(), client_factory=lambda: fc)
    c = TestClient(app)
    assert c.get("/health").json()["ok"]
    r = c.post("/plan", json={"budget_inr": 300000}).json()
    sid = r["session_id"]
    assert r["plan"]["spent"] <= 300000
    w = c.post(f"/tool/budget_curve?session_id={sid}",
               json={"budgets_inr": [100000, 300000]}).json()
    assert len(w["result"]["curve"]) == 2
    assert c.post("/tool/nope", json={}).status_code == 404
    assert c.post("/plan", json={"budget_inr": -5}).status_code == 422
    m = c.get("/meta").json()
    assert m["niches"] == ["beauty", "food", "tech"] and "rate_card" in m and "as_of" in m
    cands = c.get(f"/candidates?session_id={sid}").json()["candidates"]
    assert sum(x["in_plan"] for x in cands) == r["plan"]["creators"]
    page = c.get("/")
    assert page.status_code == 200 and "Spend It Right" in page.text
    assert 'id="approve"' in page.text and 'id="ap-csv"' in page.text   # goal -> approved plan
    assert c.get("/static/app.js").status_code == 200
    ch = c.post("/chat", json={"message": "hi", "session_id": sid}).json()
    assert ch["answer"] == "hello" and ch["session_id"] == sid


def test_api_failure_is_a_readable_turn():
    class Boom(Exception):
        status_code = 400
        message = "Your credit balance is too low (request_id: req_1)"

    def fail(_messages):
        raise Boom()

    bot = Copilot(Toolbox(planner()), FakeClient([fail]), cfg())
    t = bot.ask("plan 10 lakh")
    assert t.stop_reason == "api_error" and "credit balance is too low" in t.answer
    assert "request_id" not in t.answer and bot.messages == []


def test_side_plan_keeps_current_plan():
    tb = Toolbox(planner())
    tb.run("make_plan", {"budget_inr": 1000000})
    before = (tb.last_plan["budget"], tb.pl.plan_["spent"])
    side = tb.run("make_plan", {"budget_inr": 300000, "niches": ["tech"], "adopt": False})
    assert side["budget"] == 300000
    assert (tb.last_plan["budget"], tb.pl.plan_["spent"]) == before
    assert tb.run("why_not", {"creator": "cr_001"})["creator"] == "cr_001"


def test_app_serves_a_demo_bundle_and_caps_total_chat_spend(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from sir.api.app import create_app

    pl = planner()
    pl.save_bundle(tmp_path / "bundle")
    assert "UC1" not in (tmp_path / "bundle" / "candidates.json").read_text()
    monkeypatch.setenv("SIR_BUNDLE", str(tmp_path / "bundle"))
    monkeypatch.setenv("SIR_MAX_USD_TOTAL", "0.0001")
    replies = [resp([block_text("Hello.")], "end_turn")] * 3
    c = TestClient(create_app(client_factory=lambda: FakeClient(list(replies))))
    r = c.post("/plan", json={"budget_inr": 500000}).json()
    assert r["plan"]["creators"] > 0
    sid = r["session_id"]
    assert c.post("/chat", json={"message": "hi", "session_id": sid}).status_code == 200
    capped = c.post("/chat", json={"message": "again", "session_id": sid})
    assert capped.status_code == 429 and "budget" in capped.json()["detail"]


def test_demo_password_protects_everything_but_health(monkeypatch):
    from fastapi.testclient import TestClient

    from sir.api.app import create_app

    monkeypatch.setenv("SIR_DEMO_PASSWORD", "s3cret")
    c = TestClient(create_app(planner=planner()))
    assert c.get("/health").status_code == 200
    assert c.get("/").status_code == 401
    assert c.get("/meta", auth=("judge", "wrong")).status_code == 401
    assert c.get("/meta", auth=("judge", "s3cret")).status_code == 200


# ------------------------------------------------------------------------- live progress
def test_progress_shows_the_real_steps_of_a_plan_and_a_chat():
    from fastapi.testclient import TestClient

    from sir.api.app import create_app
    from sir.plan.optimizer import clear_caches

    clear_caches()                      # a plan cached by another test would skip the search
    fc = FakeClient([resp([block_tool("make_plan", {"budget_inr": 200000})], "tool_use"),
                     resp([block_text("done")], "end_turn")])
    c = TestClient(create_app(planner=planner(), client_factory=lambda: fc))
    sid = "ui-made-session1"           # the UI names its session up front
    r = c.post("/plan", json={"budget_inr": 300000, "session_id": sid}, headers={"X-Run": "run-a"})
    assert r.json()["session_id"] == sid
    p = c.get("/progress", params={"session_id": sid, "run": "run-a"}).json()
    keys = [s["key"] for s in p["steps"]]
    assert p["done"] and keys[:3] == ["brief", "agents", "simulate"] and keys[-1] == "done"
    assert "greedy" in keys and all(s["state"] == "done" for s in p["steps"])
    assert "posts from" in next(s for s in p["steps"] if s["key"] == "greedy")["detail"]
    # what-ifs narrate their own step, not the inner re-plans
    c.post(f"/tool/budget_curve?session_id={sid}", json={"budgets_inr": [100000, 300000]},
           headers={"X-Run": "run-b"})
    keys = [s["key"] for s in c.get("/progress", params={"session_id": sid, "run": "run-b"}).json()["steps"]]
    assert keys == ["curve"]
    # the co-pilot: thinking, a tool call (with the planner's own steps), the number check
    c.post("/chat", json={"message": "plan 2 lakh", "session_id": sid}, headers={"X-Run": "run-c"})
    labels = [s["label"] for s in c.get("/progress", params={"session_id": sid, "run": "run-c"}).json()["steps"]]
    assert labels[0] == "Co-pilot is thinking" and "Co-pilot calls a planner tool" in labels
    assert "Three agents weigh in" in labels and labels[-1] == "Checking every number in the answer"
    # unknown runs and no header: nothing recorded, nothing breaks
    assert c.get("/progress", params={"session_id": sid, "run": "nope"}).json()["known"] is False
    assert c.post("/plan", json={"budget_inr": 300000, "session_id": sid}).status_code == 200


def test_progress_is_silent_without_a_watcher_and_when_muted():
    from sir import progress

    progress.report("x", "nobody watching")           # no error, no effect
    sink = progress.new_run()
    with progress.watch(sink):
        progress.report("a", "A", "1")
        progress.report("a", "A", "2")                 # same key: detail updated
        with progress.muted():
            progress.report("b", "hidden")
        progress.report("c", "C")
    assert [s["key"] for s in sink["steps"]] == ["a", "c"] and sink["steps"][0]["detail"] == "2"
    assert sink["done"] and sink["steps"][-1]["state"] == "done"


# ------------------------------------------------------------------------- Gemini backup
def _gemini(replies):
    """A GeminiClient whose HTTP calls are answered by `replies` (dicts), recording bodies."""
    import httpx

    from sir.copilot.gemini import GeminiClient

    sent = []

    def handler(request):
        sent.append({"body": json.loads(request.content), "key": request.headers.get("x-goog-api-key"),
                     "url": str(request.url)})
        r = replies.pop(0)
        r = r() if callable(r) else r
        return httpx.Response(r.get("status", 200), json=r.get("json", r))

    return GeminiClient(api_key="test-key", model="gemini-test",
                        transport=httpx.MockTransport(handler)), sent


def _fc(name, args, sig="sig-1"):
    return {"candidates": [{"content": {"parts": [{"functionCall": {"name": name, "args": args},
                                                   "thoughtSignature": sig}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 50}}


def _txt(t):
    return {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                                  {"text": t}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 80}}


def test_claude_failure_falls_back_to_gemini_with_the_same_tools_and_number_guard():
    class Down(Exception):
        status_code = 529
        message = "Overloaded"

    def fail(_m):
        raise Down()

    tb = Toolbox(planner())
    # the second reply is written after the tool ran, quoting a figure the plan returned
    gem, sent = _gemini([_fc("make_plan", {"budget_inr": 300000}),
                         lambda: _txt(f"The plan uses {tb.last_plan['creators']} creators.")])
    bot = Copilot(tb, FakeClient([fail]), cfg(), backup=gem)
    t = bot.ask("plan 3 lakh")
    assert t.stop_reason == "end_turn" and t.models == ["gemini (backup)"]
    assert t.answer == f"The plan uses {tb.last_plan['creators']} creators."
    assert t.unsupported_numbers == [] and [c["tool"] for c in t.tool_calls] == ["make_plan"]
    first = sent[0]
    assert first["key"] == "test-key" and "key=" not in first["url"]           # key in a header
    names = [f["name"] for f in first["body"]["tools"][0]["functionDeclarations"]]
    assert "make_plan" in names and "why_not" in names
    assert first["body"]["systemInstruction"]["parts"][0]["text"] == SYSTEM
    # history stays valid for Claude: plain blocks, no Gemini-only fields
    tu = bot.messages[1]["content"][0]
    assert dict(tu) == {"type": "tool_use", "id": tu["id"], "name": "make_plan",
                        "input": {"budget_inr": 300000}}
    assert gem.signatures[tu["id"]] == "sig-1"
    assert 0 < t.usd < 0.01                                                    # Gemini prices
    # Claude is not retried on every round while it is down
    assert bot.claude_down_until > 0


def test_gemini_request_carries_tool_results_and_signatures():
    gem, sent = _gemini([_txt("ok")])
    msgs = [{"role": "user", "content": "plan"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "x"},
                                              {"type": "tool_use", "id": "toolu_1", "name": "make_plan",
                                               "input": {"budget_inr": 5}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                          "content": "{\"spent\": 5}", "is_error": False}]}]
    gem.signatures["toolu_1"] = "sig-9"
    r = gem.create(max_tokens=100, system="s", tools=TOOLS, messages=msgs)
    c = sent[0]["body"]["contents"]
    assert [x["role"] for x in c] == ["user", "model", "user"]
    assert c[1]["parts"] == [{"functionCall": {"name": "make_plan", "args": {"budget_inr": 5}},
                              "thoughtSignature": "sig-9"}]                    # thinking dropped
    assert c[2]["parts"][0]["functionResponse"] == {"name": "make_plan",
                                                    "response": {"result": "{\"spent\": 5}"}}
    assert r.stop_reason == "end_turn" and r.content[0].text == "ok"           # thought part skipped


def test_both_models_down_is_one_readable_turn():
    class Boom(Exception):
        status_code = 400
        message = "Your credit balance is too low"

    def fail(_m):
        raise Boom()

    gem, _ = _gemini([{"status": 429, "json": {"error": {"message": "Quota exceeded"}}}])
    bot = Copilot(Toolbox(planner()), FakeClient([fail]), cfg(), backup=gem)
    t = bot.ask("plan 10 lakh")
    assert t.stop_reason == "api_error"
    assert "Claude API error 400" in t.answer and "Gemini API error 429: Quota exceeded" in t.answer
    assert bot.messages == []


def test_api_uses_the_backup_and_says_so():
    from fastapi.testclient import TestClient

    from sir.api.app import create_app

    def fail(_m):
        raise RuntimeError("no credit")

    gem, _ = _gemini([_txt("hello from the backup")])
    c = TestClient(create_app(planner=planner(), client_factory=lambda: FakeClient([fail]),
                              backup_factory=lambda: gem))
    assert c.get("/meta").json()["llm"] == {"claude": True, "gemini_backup": True}
    ch = c.post("/chat", json={"message": "hi"}).json()
    assert ch["answer"] == "hello from the backup" and ch["models"] == ["gemini (backup)"]


def test_api_rejects_bad_tool_input_cleanly():
    """Bug-hunt fixes: a wrong argument or a session_id in the body is a 400 or works, never a 500."""
    from fastapi.testclient import TestClient

    from sir.api.app import create_app

    c = TestClient(create_app(planner=planner()))
    m = c.get("/meta").json()
    assert m["min_budget_inr"] == m["rate_card"]["min_fee_inr"] / m["max_budget_share"]
    r = c.post("/plan", json={"budget_inr": 300000}).json()
    sid, who = r["session_id"], r["plan"]["allocation"][0]["creator"]
    # session_id in the body is accepted like the query parameter
    ok = c.post("/tool/budget_curve", json={"session_id": sid, "budgets_inr": [300000]})
    assert ok.status_code == 200 and ok.json()["session_id"] == sid
    assert c.post(f"/tool/why_not?session_id={sid}", json={"wrong": 1}).status_code == 400
    bad = [{"creator": who, "views": -5, "age_days": 3}, {"creator": who, "views": 100, "age_days": 0}]
    for reading in bad:
        res = c.post(f"/tool/mid_campaign_update?session_id={sid}", json={"readings": [reading]})
        assert res.status_code == 400, reading
