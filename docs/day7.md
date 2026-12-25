# Day 7: the co-pilot and the API

## Who does what

- **Tools (`sir/copilot/tools.py`)** wrap the planner, the auditor, the Trend Scout and the reallocation code. They return JSON.
- **The model** decides which tool answers the question and writes the explanation. It never computes a number.
- **Per-conversation state:** each conversation has its own brief and plan (`Toolbox`) on top of one shared, preloaded `Planner`.

## The loop (`sir/copilot/agent.py`)

- **API call:** a manual tool-use loop on `client.beta.messages.create` with `claude-opus-5-6`, effort `medium`, and the server-side refusal fallback (`fallbacks="default"`). Every response is appended unchanged, so its thinking blocks are passed back.
- **Tool calls:** they run only when `stop_reason == "tool_use"`. Tool errors go back to the model as `is_error` results, so it can recover (for example, by calling `make_plan` first).
- **Other stop reasons:** `refusal`, `max_tokens` and others end the turn with a plain message. No tool call from that response runs.
- **Limits:** at most 6 tool rounds per question, and a cost cap per conversation from real token usage.

## Number guard (`sir/copilot/numbers.py`)

Every number in the answer is extracted, with units applied: lakh, crore, k, M, %, and ranges like "33–65 lakh". Each one must match a number from a tool result or the user's message. These are allowed:
- exact values
- values within 0.5%
- the same value rounded to 1–3 significant figures
- percent forms of shares (0.846 → 85%)
- small counts up to 12

Anything else gets one correction message ("these numbers are not in any tool result"). If the model repeats it, the answer carries a visible note telling the reader to ignore that figure. Tests show that an invented "98,765,432 views" is caught, and that "45 lakh (33–65 lakh)" from a tool result passes.

## API (`sir/api/app.py`)

| Endpoint | Purpose |
|---|---|
| `POST /chat {message, session_id?}` | answer, tool trace, unsupported numbers, cost |
| `POST /plan {budget_inr, niches?, format?, risk?}` | plan without the language model |
| `POST /tool/{name}?session_id=` | run any tool directly (the UI's buttons) |
| `GET /health` | status, and whether a key is set |

Sessions live in memory, up to 200.
