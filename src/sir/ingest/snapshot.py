"""Scheduled snapshot job (run every few hours by Windows Task Scheduler).

1. Find new uploads of selected channels through their RSS feeds (free).
2. Fetch full details for new videos (1 unit per 50).
3. Re-read statistics of every video published in the last `window_days`
   (1 unit per 50) and append them to `video_snapshots`.
4. Once a day, record channel subscriber/view counts in `channel_snapshots`.

This builds real time series of views by video age, collected point-in-time,
which is what the later growth-curve and leakage-free features rely on.
The client is created with use_reserve=True, so bulk ingest can never use
up the units this job needs.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime, timedelta

from sir.ingest.rss import recent_uploads
from sir.ingest.store import record_stats, upsert_videos
from sir.youtube.client import YouTubeClient
from sir.youtube.quota import QuotaExhausted

log = logging.getLogger(__name__)


def run_snapshot(
    con: sqlite3.Connection,
    client: YouTubeClient,
    *,
    window_days: int = 21,
    max_videos: int = 8000,
    refresh_feeds: bool = True,
) -> dict[str, int]:
    summary = {"new_videos": 0, "snapshotted": 0, "channel_snapshots": 0}
    channels = [
        r["channel_id"] for r in con.execute("SELECT channel_id FROM channels WHERE selected = 1")
    ]
    if not channels:
        log.warning("no selected channels yet; run discover + select first")
        return summary

    try:
        if refresh_feeds:
            summary["new_videos"] = _add_new_uploads(con, client, channels)

        cutoff = (datetime.now(UTC) - timedelta(days=window_days)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        targets = [
            r["video_id"]
            for r in con.execute(
                "SELECT v.video_id FROM videos v JOIN channels c ON c.channel_id = v.channel_id "
                "WHERE c.selected = 1 AND v.published_at >= ? "
                "ORDER BY v.published_at DESC LIMIT ?",
                (cutoff, max_videos),
            )
        ]
        if targets:
            summary["snapshotted"] = record_stats(con, client.videos(targets, stats_only=True))

        summary["channel_snapshots"] = _channel_snapshot(con, client, channels)
    except QuotaExhausted as exc:
        log.warning("snapshot stopped early: %s", exc)
    return summary


def _add_new_uploads(con: sqlite3.Connection, client: YouTubeClient, channels: list[str]) -> int:
    feeds = recent_uploads(channels)
    known = {r[0] for r in con.execute("SELECT video_id FROM videos")}
    new_ids = sorted({vid for items in feeds.values() for vid, _ in items if vid not in known})
    log.info("feeds checked for %d channels: %d new uploads", len(feeds), len(new_ids))
    if not new_ids:
        return 0
    return upsert_videos(con, client.videos(new_ids))


def _channel_snapshot(con: sqlite3.Connection, client: YouTubeClient, channels: list[str]) -> int:
    today = datetime.now(UTC).date().isoformat()
    done = con.execute(
        "SELECT COUNT(*) FROM channel_snapshots WHERE captured_date = ?", (today,)
    ).fetchone()[0]
    if done:
        return 0
    items = client.channel_statistics(channels)
    rows = []
    for it in items:
        st = it.get("statistics", {})
        rows.append(
            (
                it["id"],
                today,
                None if st.get("hiddenSubscriberCount") else int(st.get("subscriberCount", 0)),
                int(st.get("viewCount", 0)),
                int(st.get("videoCount", 0)),
            )
        )
    con.executemany(
        "INSERT OR REPLACE INTO channel_snapshots "
        "(channel_id, captured_date, subscriber_count, view_count, video_count) "
        "VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    con.commit()
    return len(rows)
