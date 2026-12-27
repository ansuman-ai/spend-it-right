"""Gemini as the co-pilot's backup model.

When the Claude API cannot answer (credit, rate limit, overload, no key), the same
conversation continues on Gemini through this adapter. It speaks the shape the co-pilot
already uses: messages in the Claude format in, a response with .content blocks
(text / tool_use), .stop_reason and .usage out. So the tools, the arbitration and the
number guard are exactly the same whichever model answers.

The key is read from GEMINI_API_KEY and sent in a header, never in the URL.
Gemini's thought signatures (needed to continue a function-calling turn) are kept in
this object, not in the shared message history, so the history stays valid for Claude.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import httpx

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_SCHEMA_KEYS = {"type", "description", "properties", "items", "enum", "required",
                "nullable", "format", "minimum", "maximum"}
_REFUSAL = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION",
            "IMAGE_SAFETY", "LANGUAGE"}


class GeminiError(RuntimeError):
    def __init__(self, status_code: int | None, message: str):
        super().__init__(message)
        self.status_code, self.message = status_code, message


class Block(dict):
    """A content block that is a plain dict (valid in Claude's message history) with
    attribute access like the Anthropic SDK's blocks (b.type, b.text, b.name...)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def _get(b, k, default=None):
    return b.get(k, default) if isinstance(b, dict) else getattr(b, k, default)


def _schema(s):
    if isinstance(s, dict):
        out = {k: _schema(v) for k, v in s.items() if k in _SCHEMA_KEYS}
        if "properties" in s:
            out["properties"] = {k: _schema(v) for k, v in s["properties"].items()}
        return out
    if isinstance(s, list):
        return [_schema(x) for x in s]
    return s


class GeminiClient:
    """Duck-types `client.beta.messages.create(...)` of the Anthropic SDK."""

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 timeout: float = 90.0, transport=None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("GEMINI_MODEL", "")
        self.http = httpx.Client(timeout=timeout, transport=transport)
        self.signatures: dict[str, str] = {}    # tool_use id -> Gemini thought signature
        self._n = 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))
        self.messages = self.beta.messages

    # ----------------------------------------------------------------- request
    def _contents(self, messages: list) -> list[dict]:
        names: dict[str, str] = {}
        out = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            content = m["content"]
            parts = []
            if isinstance(content, str):
                parts.append({"text": content})
            else:
                for b in content:
                    t = _get(b, "type")
                    if t == "text" and _get(b, "text"):
                        parts.append({"text": _get(b, "text")})
                    elif t == "tool_use":
                        names[_get(b, "id")] = _get(b, "name")
                        p = {"functionCall": {"name": _get(b, "name"),
                                              "args": dict(_get(b, "input") or {})}}
                        sig = self.signatures.get(_get(b, "id"))
                        if sig:
                            p["thoughtSignature"] = sig
                        elif self.model.startswith("gemini-3"):
                            # a call made by Claude has no Gemini signature
                            p["thoughtSignature"] = "skip_thought_signature_validator"
                        parts.append(p)
                    elif t == "tool_result":
                        body = _get(b, "content")
                        if not isinstance(body, str):
                            body = json.dumps(body, ensure_ascii=False, default=str)
                        key = "error" if _get(b, "is_error") else "result"
                        parts.append({"functionResponse": {
                            "name": names.get(_get(b, "tool_use_id"), "tool"),
                            "response": {key: body}}})
                    # thinking blocks and anything else Claude-specific: not for Gemini
            if parts:
                out.append({"role": role, "parts": parts})
        return out

    def create(self, *, max_tokens: int = 8000, system: str = "", tools=None, messages=(),
               model: str | None = None, **_ignored):
        model = model or self.model or "gemini-2.5-flash"
        if not self.api_key:
            raise GeminiError(None, "GEMINI_API_KEY is not set")
        body = {"contents": self._contents(list(messages)),
                "generationConfig": {"maxOutputTokens": int(max_tokens)}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [{"functionDeclarations": [
                {"name": t["name"], "description": t.get("description", ""),
                 "parameters": _schema(t.get("input_schema", {"type": "object"}))}
                for t in tools]}]
            body["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
        try:
            r = self.http.post(URL.format(model=model), json=body,
                               headers={"x-goog-api-key": self.api_key})
        except httpx.HTTPError as e:
            raise GeminiError(None, f"could not reach Gemini ({type(e).__name__})") from e
        if r.status_code != 200:
            try:
                msg = r.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                msg = r.text[:200]
            raise GeminiError(r.status_code, msg)
        return self._response(r.json(), model)

    # ---------------------------------------------------------------- response
    def _response(self, j: dict, model: str):
        u = j.get("usageMetadata", {})
        usage = SimpleNamespace(
            input_tokens=int(u.get("promptTokenCount", 0)),
            output_tokens=int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0)))
        cands = j.get("candidates") or []
        if not cands:
            reason = (j.get("promptFeedback") or {}).get("blockReason", "no answer")
            return SimpleNamespace(content=[], stop_reason="refusal", usage=usage,
                                   model=model, stop_details=reason)
        c = cands[0]
        blocks, calls = [], False
        for p in (c.get("content") or {}).get("parts", []):
            if p.get("thought"):
                continue
            if "functionCall" in p:
                fc = p["functionCall"]
                self._n += 1
                tid = "toolu_gm" + str(fc.get("id") or self._n).replace("-", "")[:24]
                if p.get("thoughtSignature"):
                    self.signatures[tid] = p["thoughtSignature"]
                blocks.append(Block(type="tool_use", id=tid, name=fc["name"],
                                    input=dict(fc.get("args") or {})))
                calls = True
            elif p.get("text"):
                blocks.append(Block(type="text", text=p["text"]))
        fr = c.get("finishReason", "STOP")
        stop = ("tool_use" if calls else "max_tokens" if fr == "MAX_TOKENS"
                else "refusal" if fr in _REFUSAL else "end_turn")
        return SimpleNamespace(content=blocks, stop_reason=stop, usage=usage, model=model)
