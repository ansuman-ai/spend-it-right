"""Features from a video's own metadata: all known at the moment it goes live."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

# Disclosure patterns in titles/descriptions. Undisclosed sponsorships are missed (see data card).
SPONSOR_RE = re.compile(
    r"(?:#ad\b|#sponsored|#paidpartnership|\bsponsored by\b|\bsponsor(?:ed)?\b.{0,20}\bvideo\b"
    r"|paid partnership|paid promotion|\bthis video is sponsored\b|\bthanks to .{1,40} for sponsoring"
    r"|\bin (?:association|partnership|collaboration) with\b"
    r"|\b(?:use|apply) (?:my |the )?(?:code|coupon)\b|\b(?:coupon|discount|promo) code\b)",
    re.IGNORECASE,
)
AFFILIATE_RE = re.compile(r"(?:\baffiliate\b|amzn\.to/|\bfktr\.in/|\bbit\.ly/)", re.IGNORECASE)
SHORTS_RE = re.compile(r"#shorts?\b", re.IGNORECASE)
LINK_RE = re.compile(r"https?://", re.IGNORECASE)

# Content type from title cues, first match wins. English/Hinglish with word boundaries;
# Devanagari matched without \b (combining vowel signs break word boundaries).
CONTENT_TYPES: list[tuple[str, re.Pattern]] = [
    ("unboxing", re.compile(r"\bunboxing\b|अनबॉक्सिंग", re.IGNORECASE)),
    ("comparison", re.compile(r"\bvs\.?\b|\bversus\b|\bcomparison\b|\bcompared\b", re.IGNORECASE)),
    ("review", re.compile(r"\breview\b|\bworth it\b|\bhonest opinion\b|रिव्यू", re.IGNORECASE)),
    ("tutorial", re.compile(
        r"\bhow to\b|\btutorial\b|\bstep by step\b|\bguide\b|\bkaise\b|\btips\b|\bhacks?\b"
        r"|कैसे|सीखें|टिप्स", re.IGNORECASE)),
    ("recipe", re.compile(r"\brecipe\b|\bbanane ka tarika\b|रेसिपी|रेसिपि", re.IGNORECASE)),
    ("haul", re.compile(r"\bhaul\b", re.IGNORECASE)),
    ("vlog", re.compile(r"\bvlog\b|\bday in (?:my|the) life\b|\bdaily routine\b|व्लॉग", re.IGNORECASE)),
    ("gameplay", re.compile(r"\bgameplay\b|\blive ?stream\b|\bwalkthrough\b|\bgaming\b", re.IGNORECASE)),
    ("challenge", re.compile(r"\bchallenge\b", re.IGNORECASE)),
    ("reaction", re.compile(r"\breact(?:ion|ing|s)?\b", re.IGNORECASE)),
    ("listicle", re.compile(r"\btop \d+\b|\b\d+ (?:best|tips|things|ways|mistakes)\b", re.IGNORECASE)),
    ("news", re.compile(r"\bnews\b|\bbreaking\b|\blatest update\b|समाचार|खबर", re.IGNORECASE)),
    ("comedy", re.compile(r"\bcomedy\b|\bfunny\b|\bprank\b|\bsketch\b", re.IGNORECASE)),
]

SCRIPTS = {
    "latin": [(0x0041, 0x005A), (0x0061, 0x007A)],
    "devanagari": [(0x0900, 0x097F)],
    "bengali": [(0x0980, 0x09FF)],
    "gurmukhi": [(0x0A00, 0x0A7F)],
    "gujarati": [(0x0A80, 0x0AFF)],
    "tamil": [(0x0B80, 0x0BFF)],
    "telugu": [(0x0C00, 0x0C7F)],
    "kannada": [(0x0C80, 0x0CFF)],
    "malayalam": [(0x0D00, 0x0D7F)],
}


SCRIPT_RE = {
    name: re.compile("[" + "".join(f"\\u{lo:04x}-\\u{hi:04x}" for lo, hi in ranges) + "]")
    for name, ranges in SCRIPTS.items()
}


def script_shares(text: pd.Series) -> pd.DataFrame:
    """Share of letters in each script (vectorised with regex counts)."""
    counts = pd.DataFrame({name: text.str.count(rx) for name, rx in SCRIPT_RE.items()})
    total = counts.sum(axis=1)
    return counts.div(total.where(total > 0, 1), axis=0)


def content_type(title: str) -> str:
    for name, pattern in CONTENT_TYPES:
        if pattern.search(title):
            return name
    return "other"


def _emoji_count(text: str) -> int:
    return sum(1 for ch in text if ord(ch) >= 0x1F300 or 0x2600 <= ord(ch) <= 0x27BF)


def _caps_ratio(text: str) -> float:
    letters = [c for c in text if "a" <= c.lower() <= "z"]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def _flag(series: pd.Series) -> pd.Series:
    """0/1 column that may arrive as object dtype with NULLs from SQLite."""
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)


def video_text_features(
    v: pd.DataFrame, max_short_s: int = 180, always_short_below_s: int = 61
) -> pd.DataFrame:
    title = v["title"].fillna("").astype(str)
    desc = v["description"].fillna("").astype(str)
    tags = v["tags_json"].fillna("[]").map(lambda s: json.loads(s) if s else [])
    both = title + "\n" + desc
    duration = v["duration_s"].astype(float)

    shorts_tag = both.str.contains(SHORTS_RE)
    is_short = (duration < always_short_below_s) | ((duration <= max_short_s) & shorts_tag)
    sponsored_text = both.str.contains(SPONSOR_RE)
    sponsored_api = _flag(v["has_paid_placement"]) == 1

    scripts = script_shares(title + " " + tags.map(" ".join))
    out = pd.DataFrame(index=v.index)
    out["is_short"] = is_short.astype(int)
    out["format_group"] = np.where(is_short, "short", "long")
    out["content_type"] = title.map(content_type)
    out["sponsored_api"] = sponsored_api.astype(int)
    out["sponsored_text"] = sponsored_text.astype(int)
    out["sponsored"] = (sponsored_api | sponsored_text).astype(int)
    out["affiliate"] = both.str.contains(AFFILIATE_RE).astype(int)
    out["duration_log"] = np.log1p(duration)
    out["title_len"] = title.str.len()
    out["title_words"] = title.str.split().str.len().fillna(0)
    out["title_has_digit"] = title.str.contains(r"\d").astype(int)
    out["title_question"] = title.str.contains(r"\?").astype(int)
    out["title_exclaim"] = title.str.contains("!").astype(int)
    out["title_caps_ratio"] = title.map(_caps_ratio)
    out["title_emoji"] = title.map(_emoji_count)
    out["title_hashtags"] = title.str.count("#")
    out["desc_len_log"] = np.log1p(desc.str.len())
    out["desc_links"] = desc.str.count(LINK_RE)
    out["tags_n"] = tags.map(len)
    for name in SCRIPTS:
        out[f"script_{name}"] = scripts[name]
    out["dominant_script"] = scripts.idxmax(axis=1).where(scripts.sum(axis=1) > 0, "none")
    out["caption"] = _flag(v["caption"])
    out["hd"] = (v["definition"] == "hd").astype(int)
    out["made_for_kids"] = _flag(v["made_for_kids"])
    out["was_live"] = _flag(v["was_live"])
    return out
