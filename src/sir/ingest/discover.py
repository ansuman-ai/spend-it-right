"""Creator discovery and selection.

1. discover: search recent videos per niche query (100 units per call) and
   record which channels posted them. Searching videos, not channels, finds
   creators who are actually active.
2. select: fetch channel details (1 unit per 50), assign each channel its
   dominant niche, filter (India, size, activity) and keep a balanced mix of
   micro / mid / macro creators per niche.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

from sir.db import utcnow
from sir.privacy import anon_id
from sir.youtube.client import YouTubeClient
from sir.youtube.parse import parse_channel
from sir.youtube.quota import QuotaExhausted

log = logging.getLogger(__name__)


def iter_queries(cfg: dict[str, Any]):
    for niche, spec in cfg["niches"].items():
        for q in spec["queries"]:
            yield niche, q["q"], q.get("lang", "en")


def run_discovery(
    con: sqlite3.Connection,
    client: YouTubeClient,
    cfg: dict[str, Any],
    *,
    max_calls: int,
    pages_per_query: int | None = None,
) -> dict[str, int]:
    search_cfg = cfg["search"]
    pages = pages_per_query or search_cfg.get("pages_per_query", 1)
    after = (
        datetime.now(UTC) - timedelta(days=search_cfg.get("published_within_days", 365))
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    calls = 0
    before = _candidate_count(con)

    def summary() -> dict[str, int]:
        return {"calls": calls, "new_candidates": _candidate_count(con) - before}

    # Go page by page across all queries, so a partial run still covers every niche.
    for page in range(pages):
        for niche, query, lang in iter_queries(cfg):
            if calls >= max_calls:
                return summary()
            done = con.execute(
                "SELECT 1 FROM search_log WHERE niche=? AND query=? AND language=? AND page=?",
                (niche, query, lang, page),
            ).fetchone()
            if done:
                continue
            token = None
            if page > 0:
                prev = con.execute(
                    "SELECT next_page_token FROM search_log "
                    "WHERE niche=? AND query=? AND language=? AND page=?",
                    (niche, query, lang, page - 1),
                ).fetchone()
                if not prev or not prev["next_page_token"]:
                    continue
                token = prev["next_page_token"]
            try:
                data = client.search_videos(
                    query,
                    region_code=search_cfg.get("region_code", "IN"),
                    language=lang,
                    published_after=after,
                    page_token=token,
                )
            except QuotaExhausted as exc:
                log.warning("stopping discovery: %s", exc)
                return summary()
            calls += 1
            items = data.get("items", [])
            for it in items:
                channel_id = it.get("snippet", {}).get("channelId")
                if not channel_id:
                    continue
                con.execute(
                    "INSERT INTO channel_candidates "
                    "(channel_id, niche, language_hint, hits, first_query, found_at) "
                    "VALUES (?, ?, ?, 1, ?, ?) "
                    "ON CONFLICT(channel_id, niche) DO UPDATE SET hits = hits + 1",
                    (channel_id, niche, lang, query, utcnow()),
                )
            con.execute(
                "INSERT OR REPLACE INTO search_log "
                "(niche, query, language, page, page_token, next_page_token, results, ran_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (niche, query, lang, page, token, data.get("nextPageToken"), len(items), utcnow()),
            )
            con.commit()
            log.info("search [%s] %r (%s) page %d -> %d videos", niche, query, lang, page, len(items))
    return summary()


def _candidate_count(con: sqlite3.Connection) -> int:
    return con.execute("SELECT COUNT(DISTINCT channel_id) FROM channel_candidates").fetchone()[0]


def fetch_candidate_channels(
    con: sqlite3.Connection, client: YouTubeClient, salt: str
) -> int:
    """Fetch details for every candidate channel not yet in `channels`."""
    rows = con.execute(
        """
        SELECT c.channel_id, c.niche, c.language_hint
        FROM channel_candidates c
        WHERE c.channel_id NOT IN (SELECT channel_id FROM channels)
        ORDER BY c.channel_id, c.hits DESC
        """
    ).fetchall()
    # dominant niche per channel = the niche with the most search hits
    dominant: dict[str, tuple[str, str]] = {}
    for r in rows:
        dominant.setdefault(r["channel_id"], (r["niche"], r["language_hint"]))
    ids = list(dominant)
    if not ids:
        return 0
    items = client.channels(ids)
    now = utcnow()
    for it in items:
        row = parse_channel(it)
        niche, lang = dominant[row["channel_id"]]
        con.execute(
            """
            INSERT OR IGNORE INTO channels (
                channel_id, anon_id, niche, language_hint, title, country, default_language,
                channel_published_at, subscriber_count, hidden_subscriber_count, view_count,
                video_count, uploads_playlist_id, topic_categories, tier, stats_fetched_at)
            VALUES (:channel_id, :anon_id, :niche, :lang, :title, :country, :default_language,
                :channel_published_at, :subscriber_count, :hidden_subscriber_count, :view_count,
                :video_count, :uploads_playlist_id, :topic_categories, :tier, :now)
            """,
            {**row, "anon_id": anon_id(row["channel_id"], salt), "niche": niche, "lang": lang,
             "now": now},
        )
    con.commit()
    return len(items)


def eligible(row: sqlite3.Row | dict[str, Any], rules: dict[str, Any]) -> bool:
    subs = row["subscriber_count"]
    if subs is None or row["hidden_subscriber_count"]:
        return False
    if not rules["min_subscribers"] <= subs <= rules["max_subscribers"]:
        return False
    if (row["video_count"] or 0) < rules["min_video_count"]:
        return False
    if not row["uploads_playlist_id"]:
        return False
    country = row["country"]
    want = rules.get("require_country")
    if want and country != want:
        allowed_langs = set(rules.get("allow_missing_country_for_langs", []))
        if not (country is None and row["language_hint"] in allowed_langs):
            return False
    return True


def select_channels(con: sqlite3.Connection, cfg: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Mark a balanced set of eligible channels as selected (idempotent)."""
    rules = cfg["selection"]
    caps: dict[str, int] = rules["per_niche_tier_caps"]
    rows = con.execute(
        """
        SELECT ch.*, COALESCE(SUM(cc.hits), 0) AS relevance
        FROM channels ch
        LEFT JOIN channel_candidates cc ON cc.channel_id = ch.channel_id
        GROUP BY ch.channel_id
        ORDER BY ch.niche, relevance DESC, ch.anon_id
        """
    ).fetchall()

    counts: dict[str, dict[str, int]] = {}
    keep: list[str] = []
    for r in rows:
        if not eligible(r, rules):
            continue
        tier = r["tier"]
        if tier not in caps:
            continue
        per = counts.setdefault(r["niche"], {})
        if per.get(tier, 0) >= caps[tier]:
            continue
        per[tier] = per.get(tier, 0) + 1
        keep.append(r["channel_id"])

    con.execute("UPDATE channels SET selected = 0")
    con.executemany("UPDATE channels SET selected = 1 WHERE channel_id = ?", [(c,) for c in keep])
    con.commit()
    return counts
