"""Bulk video ingest for selected channels (resumable).

Cost per channel: ceil(N/50) playlistItems + ceil(N/50) videos calls, so the
latest 250 videos cost 10 units. Channels are processed round-robin across
niches, so if quota runs out mid-way the data is still balanced.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from sir.db import utcnow
from sir.ingest.store import save_raw, upsert_videos
from sir.youtube.client import YouTubeAPIError, YouTubeClient
from sir.youtube.quota import QuotaExhausted

log = logging.getLogger(__name__)


def pending_channels(con: sqlite3.Connection, limit: int | None = None) -> list[sqlite3.Row]:
    sql = """
        SELECT ch.channel_id, ch.anon_id, ch.niche, ch.uploads_playlist_id
        FROM channels ch
        LEFT JOIN ingest_state s ON s.channel_id = ch.channel_id
        WHERE ch.selected = 1 AND (s.status IS NULL OR s.status NOT IN ('done', 'failed'))
        ORDER BY ROW_NUMBER() OVER (PARTITION BY ch.niche ORDER BY ch.anon_id), ch.niche
    """
    if limit:
        sql += f" LIMIT {int(limit)}"
    return con.execute(sql).fetchall()


def _set_state(con, channel_id: str, status: str, n: int = 0, error: str | None = None) -> None:
    con.execute(
        "INSERT INTO ingest_state (channel_id, status, videos_fetched, updated_at, error) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT(channel_id) DO UPDATE SET status=excluded.status, "
        "videos_fetched=excluded.videos_fetched, updated_at=excluded.updated_at, error=excluded.error",
        (channel_id, status, n, utcnow(), error),
    )
    con.commit()


def ingest_channel(
    con: sqlite3.Connection, client: YouTubeClient, row: sqlite3.Row, max_videos: int, raw_dir: Path
) -> int:
    ids = client.playlist_video_ids(row["uploads_playlist_id"], max_videos)
    items = client.videos(ids) if ids else []
    save_raw(raw_dir, "videos", row["channel_id"], items)
    return upsert_videos(con, items)


def run_ingest(
    con: sqlite3.Connection,
    client: YouTubeClient,
    raw_dir: Path,
    *,
    max_videos: int = 250,
    limit: int | None = None,
) -> dict[str, int]:
    todo = pending_channels(con, limit)
    log.info("%d channels pending; quota left today: %d", len(todo), client.quota.remaining())
    done = videos = failed = 0
    for i, row in enumerate(todo, 1):
        # stop before a channel would be cut off half-way by the budget
        if client.quota.remaining() < 2 * (max_videos // 50 + 1):
            log.warning("quota nearly used for today; stopping (resume tomorrow)")
            break
        try:
            n = ingest_channel(con, client, row, max_videos, raw_dir)
        except QuotaExhausted as exc:
            log.warning("stopping ingest: %s", exc)
            _set_state(con, row["channel_id"], "pending", error=str(exc))
            break
        except YouTubeAPIError as exc:
            status = "failed" if exc.status in (400, 403, 404) else "error"
            log.error("[%s] %s: %s", row["niche"], row["anon_id"], exc)
            _set_state(con, row["channel_id"], status, error=str(exc))
            failed += 1
            continue
        _set_state(con, row["channel_id"], "done", n)
        done += 1
        videos += n
        log.info("[%d/%d] %s %s: %d videos", i, len(todo), row["niche"], row["anon_id"], n)
    return {"channels_done": done, "videos": videos, "failed": failed}
