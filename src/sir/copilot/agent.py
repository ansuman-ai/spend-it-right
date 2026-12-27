"""The co-pilot loop: Claude chooses tools, tools compute, Claude explains.

Guarantees, enforced in code rather than by asking nicely:
- numbers: every number in the answer must appear in a tool result or the user's
  message (sir.copilot.numbers). One correction round, then a visible warning.
- cost: a per-conversation spending cap from real token usage.
- loop: at most `max_tool_rounds` tool rounds per question.
- stop reasons: refusal / max_tokens / schema failures end the turn with a message
  and never run tool calls from that response.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

from sir import progress
from sir.copilot.numbers import check, collect
from sir.copilot.tools import TOOLS, Toolbox

log = logging.getLogger(__name__)

SYSTEM = """You are the Spend It Right co-pilot for Indian brand marketers. You turn a \
campaign goal and budget into a creator spending plan and answer follow-up questions.

How you work:
- Every number you state (views, rupees, percentages, ranges, counts above 12) must come \
from a tool result in this conversation. Never estimate, compute or recall numbers \
yourself; if a number is needed, call the tool that returns it. Rounding and writing \
rupees in lakh/crore is fine.
- Views are ranges: give the P50 with the 80% range (P10-P90), not a single number.
- Prices come from an assumed rate card unless a quote was given; say so once per plan.
- Creators are pseudonyms (cr_...). Never guess who they are.
- Auditor notes are reasons to look closer, never accusations. Do not say fake, fraud, \
bot or bought; say what the numbers show and that a person should review it.
- When agents disagree (auditor vs forecast, trend vs forecast), say what each said, \
what was decided and why, using the tool's own reasons.
- For "why not X", use why_not. For live campaign numbers, use mid_campaign_update.
- "What if the budget were X" is a comparison: use change_budget. When the user asks to \
set or change the budget or the brief ("6 lakh kar do", "make it safer"), call make_plan \
with the new settings so it becomes the current plan; change_budget can give the before/after.
- Side calculations (one niche at a time, other risk levels, to compare) use make_plan \
with adopt=false, so the user's current plan is not replaced.
- Answer in the user's language (English or Hinglish). Be brief: lead with the decision, \
then the key numbers, then caveats."""


TOOL_WORDS = {
    "make_plan": "make a plan", "why_not": "why (not) this creator",
    "change_budget": "change the budget", "budget_curve": "views at other budgets",
    "price_sensitivity": "what if prices are off", "creator_details": "look up a creator",
    "trend_outlook": "niche trends", "mid_campaign_update": "update with early views",
}


class ApiError(RuntimeError):
    """The Claude API could not be reached or refused the request (billing, auth, ...)."""


@dataclass
class Cost:
    max_usd: float
    price_in: float  # USD per million tokens
    price_out: float
    spent: float = 0.0

    def add(self, usage, price_in: float | None = None, price_out: float | None = None) -> None:
        pi = self.price_in if price_in is None else price_in
        po = self.price_out if price_out is None else price_out
        self.spent += (usage.input_tokens * pi + usage.output_tokens * po) / 1e6


@dataclass
class Turn:
    answer: str
    tool_calls: list = field(default_factory=list)
    unsupported_numbers: list = field(default_factory=list)
    stop_reason: str = ""
    usd: float = 0.0
    models: list = field(default_factory=list)   # who answered: "claude", "gemini (backup)"


class Copilot:
    def __init__(self, toolbox: Toolbox, client, cfg: dict, backup=None):
        """client: the Anthropic client (may be None); backup: a GeminiClient (or None)
        used when Claude cannot answer. Both see the same tools and number guard."""
        self.tb, self.client, self.cfg, self.backup = toolbox, client, cfg, backup
        self.claude_down_until = 0.0
        self.used: list[str] = []
        self.messages: list = []
        self.allowed: set[float] = set()
        self.cost = Cost(cfg["max_usd_per_conversation"], cfg["price_in"], cfg["price_out"])

    @staticmethod
    def _why(name: str, e: Exception) -> str:
        status = getattr(e, "status_code", None)
        msg = str(getattr(e, "message", e)).split("(request_id")[0].strip()
        return f"{name} API error{f' {status}' if status else ''}: {msg}"

    def _call(self):
        if self.cost.spent >= self.cost.max_usd:
            raise RuntimeError(f"conversation cost cap ${self.cost.max_usd} reached")
        errors = []
        if self.client is not None and time.time() >= self.claude_down_until:
            try:
                resp = self._create()
                self.cost.add(resp.usage)
                self._mark("claude")
                return resp
            except Exception as e:  # noqa: BLE001  any API failure: try the backup, else a readable turn
                errors.append(self._why("Claude", e))
                self.claude_down_until = time.time() + self.cfg.get("claude_retry_after_s", 120)
        if self.backup is not None:
            progress.report("backup", "Claude is unavailable: answering with the backup",
                            "Gemini · same tools, same rule that every number comes from a tool")
            try:
                resp = self.backup.beta.messages.create(
                    model=self.cfg.get("backup_model"), max_tokens=self.cfg["max_tokens"],
                    system=SYSTEM, tools=TOOLS, messages=self.messages)
                self.cost.add(resp.usage, self.cfg.get("backup_price_in", 0.3),
                              self.cfg.get("backup_price_out", 2.5))
                self._mark("gemini (backup)")
                return resp
            except Exception as e:  # noqa: BLE001
                errors.append(self._why("Gemini", e))
        if not errors:
            errors.append("no language model is configured (ANTHROPIC_API_KEY or GEMINI_API_KEY)")
        raise ApiError(" · ".join(errors))

    def _mark(self, who: str) -> None:
        if who not in self.used:
            self.used.append(who)

    def _create(self):
        return self.client.beta.messages.create(
            model=self.cfg["model"], max_tokens=self.cfg["max_tokens"], system=SYSTEM,
            tools=TOOLS, messages=self.messages,
            output_config={"effort": self.cfg["effort"]},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )

    def _run_tools(self, resp, trace: list) -> list[dict]:
        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            progress.report(f"tool:{b.id}", "Co-pilot calls a planner tool",
                            TOOL_WORDS.get(b.name, b.name.replace("_", " ")))
            try:
                out = self.tb.run(b.name, dict(b.input))
                content, err = json.dumps(out, ensure_ascii=False, default=str), False
                collect(out, self.allowed)
            except (ValueError, KeyError, TypeError) as e:
                content, err = f"Error: {e}", True
            trace.append({"tool": b.name, "input": dict(b.input), "error": err,
                          "output": content[:4000]})
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": content,
                            "is_error": err})
        return results

    @staticmethod
    def _text(resp) -> str:
        return "\n".join(b.text for b in resp.content if b.type == "text").strip()

    def ask(self, question: str) -> Turn:
        t = self._ask(question)
        t.models = list(self.used)
        return t

    def _ask(self, question: str) -> Turn:
        start = self.cost.spent
        self.used = []
        collect(question, self.allowed)
        self.messages.append({"role": "user", "content": question})
        trace: list = []
        fixed = False
        for rnd in range(self.cfg["max_tool_rounds"] + 2):
            progress.report(f"think:{rnd}", "Co-pilot is thinking",
                            "reading your message" if rnd == 0 else
                            "reading what the tools returned")
            try:
                resp = self._call()
            except ApiError as e:
                if self.messages and self.messages[-1].get("content") == question:
                    self.messages.pop()  # unanswered: keep the history valid for a retry
                return Turn(str(e), trace, [], "api_error", self.cost.spent - start)
            self.messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "tool_use":
                self.messages.append({"role": "user", "content": self._run_tools(resp, trace)})
                if len(trace) > 3 * self.cfg["max_tool_rounds"]:
                    break
                continue
            if resp.stop_reason == "pause_turn":
                continue
            if resp.stop_reason != "end_turn":
                msg = {"refusal": "I can't help with that request.",
                       "max_tokens": "The answer was cut off; please ask a narrower question."
                       }.get(resp.stop_reason, f"Stopped early ({resp.stop_reason}).")
                return Turn(msg, trace, [], resp.stop_reason, self.cost.spent - start)
            answer = self._text(resp)
            progress.report("numbers", "Checking every number in the answer",
                            "each figure must appear in a tool result or in your message")
            bad = check(answer, self.allowed)
            if bad and not fixed:
                fixed = True
                self.messages.append({"role": "user", "content": (
                    "[number check] These numbers in your answer are not in any tool result: "
                    + ", ".join(bad) + ". Rewrite the answer using only numbers from tool "
                    "results (call a tool if you need one).")})
                continue
            if bad:
                answer += ("\n\n_Note: these figures could not be traced to a tool result and "
                           "should be ignored: " + ", ".join(bad) + "._")
            return Turn(answer, trace, bad, resp.stop_reason, self.cost.spent - start)
        return Turn("I could not finish this within the tool-call limit; please narrow the "
                    "question.", trace, [], "tool_limit", self.cost.spent - start)
