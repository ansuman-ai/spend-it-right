"""Number guard: every number in the co-pilot's answer must come from a tool result
(or the user's own message), allowing only rounding and unit changes
(lakh / crore / k / M / %). Anything else is flagged, so the language model cannot
invent a forecast, a price or a percentage."""

from __future__ import annotations

import json
import math
import re

UNITS = {"crore": 1e7, "cr": 1e7, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "l": 1e5,
         "k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9,
         "billion": 1e9}
NUM_RE = re.compile(
    r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*(crore|cr|lakhs?|lac|thousand|million|billion|mn|[lkmb])?"
    r"(?![\w])(%?)", re.IGNORECASE)
RANGE_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d[\d,]*(?:\.\d+)?)\s*"
    r"(crore|cr|lakhs?|lac|thousand|million|billion|mn|[lkmb]|%)(?![\w])", re.IGNORECASE)
FREE_UP_TO = 12  # small counts ("top 5", "2 posts") are not checked


def extract(text: str) -> list[tuple[str, float]]:
    """(matched text, value) for each number in text, with units applied."""
    text = re.sub(r"\bcr_[0-9a-f]+\b", " ", text)  # pseudonyms are ids, not numbers
    # "33-65 lakh" / "10 to 20%": the unit belongs to both ends
    text = RANGE_RE.sub(lambda m: f"{m.group(1)} {m.group(3)} - {m.group(2)} {m.group(3)}"
                        .replace(" %", "%"), text)
    out = []
    for m in NUM_RE.finditer(text):
        raw, unit, _pct = m.group(1), (m.group(2) or "").lower(), m.group(3)
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        v *= UNITS.get(unit, 1.0)
        out.append((m.group(0).strip(), v))
    return out


def collect(obj, acc: set | None = None) -> set[float]:
    """All numbers in a tool result (nested dicts/lists/strings), plus percent forms
    of shares (0.81 -> 81)."""
    acc = set() if acc is None else acc
    if isinstance(obj, bool) or obj is None:
        return acc
    if isinstance(obj, int | float):
        if math.isfinite(obj):
            acc.add(float(obj))
            if -1.5 <= obj <= 1.5:
                acc.add(round(100 * float(obj), 6))
        return acc
    if isinstance(obj, dict):
        for v in obj.values():
            collect(v, acc)
        return acc
    if isinstance(obj, list | tuple):
        for v in obj:
            collect(v, acc)
        return acc
    if isinstance(obj, str):
        s = obj.strip()
        if s[:1] in "[{":
            try:
                return collect(json.loads(s), acc)
            except ValueError:
                pass
        for _, v in extract(s):
            acc.add(v)
    return acc


def _round_sig(x: float, k: int) -> float:
    if x == 0:
        return 0.0
    return round(x, -math.floor(math.log10(abs(x))) + (k - 1))


def supported(v: float, allowed: set[float]) -> bool:
    if abs(v) <= FREE_UP_TO and float(v).is_integer():
        return True
    for a in allowed:
        if a == v or (a and abs(v - a) / abs(a) < 0.005):
            return True
        if any(_round_sig(a, k) == _round_sig(v, k) == v for k in (1, 2, 3)):
            return True
        if any(abs(v) == abs(_round_sig(a, k)) for k in (1, 2, 3)):  # sign shown in words
            return True
    return False


def check(answer: str, allowed: set[float]) -> list[str]:
    """Numbers in the answer that no tool result supports."""
    return [t for t, v in extract(answer) if not supported(v, allowed)]
