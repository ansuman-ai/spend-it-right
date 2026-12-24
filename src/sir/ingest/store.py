"""Upserts shared by the ingest jobs."""

from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path
from typing import Any

from sir.db import utcnow
from sir.youtube.parse import parse_stats, parse_video

_VIDEO_COLS = [
    "video_id", "channel_id", "published_at", "title", "description", "tags_json",
    "category_id", "duration_s", "default_language", "default_audio_language",
    "live_broadcast_content", "was_live", "made_for_kids", "has_paid_placement",
    "licensed_content", "caption", "definition", "topic_categories", "thumbnail_url",
    "view_count", "like_count", "comment_count",
]


def upsert_videos(con: sqlite3.Connection, items: list[dict[str, Any]]) -> int:
    """Insert/refresh full video rows and record a stats snapshot for each."""
    now = utcnow()
    rows = [parse_video(it) for it in items]
    rows = [r for r in rows if r["published_at"] and r["channel_id"]]
    cols = ", ".join(_VIDEO_COLS)
    marks = ", ".join(f":{c}" for c in _VIDEO_COLS)
    updates = ", ".join(f"{c} = excluded.{c}" for c in _VIDEO_COLS if c != "video_id")
    con.executemany(
        f"INSERT INTO videos ({cols}, first_seen_at, stats_fetched_at) "
        f"VALUES ({marks}, :now, :now) "
        f"ON CONFLICT(video_id) DO UPDATE SET {updates}, stats_fetched_at = excluded.stats_fetched_at",
        [{**r, "now": now} for r in rows],
    )
    _insert_snapshots(con, rows, now)
    con.commit()
    return len(rows)


def record_stats(con: sqlite3.Connection, items: list[dict[str, Any]]) -> int:
    """Statistics-only refresh: update current counts and append a snapshot."""
    now = utcnow()
    rows = [parse_stats(it) for it in items]
    con.executemany(
        "UPDATE videos SET view_count = :view_count, like_count = :like_count, "
        "comment_count = :comment_count, stats_fetched_at = :now WHERE video_id = :video_id",
        [{**r, "now": now} for r in rows],
    )
    _insert_snapshots(con, rows, now)
    con.commit()
    return len(rows)


def _insert_snapshots(con: sqlite3.Connection, rows: list[dict[str, Any]], now: str) -> None:
    con.executemany(
        "INSERT OR IGNORE INTO video_snapshots "
        "(video_id, captured_at, view_count, like_count, comment_count) "
        "VALUES (:video_id, :now, :view_count, :like_count, :comment_count)",
        [{**r, "now": now} for r in rows],
    )


def save_raw(raw_dir: Path, kind: str, key: str, payload: Any) -> None:
    """Keep raw API responses so the warehouse can be rebuilt without re-spending quota."""
    path = raw_dir / kind / f"{key}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
