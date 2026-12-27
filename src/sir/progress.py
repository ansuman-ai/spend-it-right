"""Live progress of a long request, so the screen can say what is happening.

The planner and the co-pilot call report(key, label, detail) at real milestones (the
agents' verdicts, posts bought so far, swaps tried...). Nothing is invented: if no
request is being watched, report() does nothing. The API stores the steps per session
and run; the UI polls GET /progress while a request runs.

    with progress.watch(sink):          # sink: a dict the API exposes
        ...
        progress.report("greedy", "Buying posts", "54 posts · Rs 7.2 L of Rs 10 L")
    with progress.muted():              # inner work that would only add noise
        ...
"""

from __future__ import annotations

import contextlib
import contextvars
import time

_SINK: contextvars.ContextVar[dict | None] = contextvars.ContextVar("sir_progress", default=None)
_MUTED: contextvars.ContextVar[bool] = contextvars.ContextVar("sir_progress_muted", default=False)


def new_run() -> dict:
    return {"started": time.time(), "steps": [], "done": False}


@contextlib.contextmanager
def watch(sink: dict | None):
    tok = _SINK.set(sink)
    try:
        yield sink
    finally:
        if sink is not None:
            finish(sink)
        _SINK.reset(tok)


@contextlib.contextmanager
def muted():
    tok = _MUTED.set(True)
    try:
        yield
    finally:
        _MUTED.reset(tok)


def active() -> bool:
    return _SINK.get() is not None and not _MUTED.get()


def report(key: str, label: str, detail: str | None = None) -> None:
    """Start step `key` (closing the previous one) or update its detail line."""
    sink = _SINK.get()
    if sink is None or _MUTED.get():
        return
    now = round(time.time() - sink["started"], 2)
    steps = sink["steps"]
    if steps and steps[-1]["key"] == key:
        steps[-1]["label"], steps[-1]["detail"] = label, detail
        return
    if steps:
        steps[-1]["state"], steps[-1]["end"] = "done", now
    steps.append({"key": key, "label": label, "detail": detail, "state": "active",
                  "start": now, "end": None})
    del steps[:-40]                       # bounded


def finish(sink: dict) -> None:
    now = round(time.time() - sink["started"], 2)
    if sink["steps"] and sink["steps"][-1]["state"] == "active":
        sink["steps"][-1]["state"], sink["steps"][-1]["end"] = "done", now
    sink["done"], sink["elapsed"] = True, now


def inr(x: float) -> str:
    """Rs in lakh / crore for progress lines (the UI formats real results itself)."""
    x = float(x)
    def short(v: float, digits: int) -> str:
        return f"{v:.{digits}f}".rstrip("0").rstrip(".")

    # pick the unit after rounding, so ₹99,99,800 reads "₹1 Cr", not "₹100 L"
    if round(x / 1e5, 1) >= 100:
        return f"₹{short(x / 1e7, 2)} Cr"
    if round(x / 1e3) >= 100:
        return f"₹{short(x / 1e5, 1)} L"
    return f"₹{x / 1e3:.0f}k"


def views(x: float) -> str:
    x = float(x)
    if x >= 1e7:
        return f"{x / 1e7:.2f} Cr"
    if x >= 1e5:
        return f"{x / 1e5:.1f} L"
    return f"{x / 1e3:.0f}k"
