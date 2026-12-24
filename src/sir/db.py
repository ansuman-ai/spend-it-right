"""SQLite warehouse for raw collected data.

SQLite (WAL mode) is used for collection because several processes write at
once: the long-running ingest and the scheduled snapshot job. Analytics and
feature building read it later through DuckDB / Parquet exports.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS channel_candidates (
    channel_id     TEXT NOT NULL,
    niche          TEXT NOT NULL,
    language_hint  TEXT,
    hits           INTEGER NOT NULL DEFAULT 1,
    first_query    TEXT,
    found_at       TEXT,
    PRIMARY KEY (channel_id, niche)
);

CREATE TABLE IF NOT EXISTS channels (
    channel_id              TEXT PRIMARY KEY,
    anon_id                 TEXT NOT NULL UNIQUE,
    niche                   TEXT NOT NULL,
    language_hint           TEXT,
    title                   TEXT,
    country                 TEXT,
    default_language        TEXT,
    channel_published_at    TEXT,
    subscriber_count        INTEGER,
    hidden_subscriber_count INTEGER,
    view_count              INTEGER,
    video_count             INTEGER,
    uploads_playlist_id     TEXT,
    topic_categories        TEXT,
    tier                    TEXT,
    selected                INTEGER NOT NULL DEFAULT 0,
    stats_fetched_at        TEXT
);

CREATE TABLE IF NOT EXISTS videos (
    video_id               TEXT PRIMARY KEY,
    channel_id             TEXT NOT NULL,
    published_at           TEXT NOT NULL,
    title                  TEXT,
    description            TEXT,
    tags_json              TEXT,
    category_id            TEXT,
    duration_s             INTEGER,
    default_language       TEXT,
    default_audio_language TEXT,
    live_broadcast_content TEXT,
    was_live               INTEGER,
    made_for_kids          INTEGER,
    has_paid_placement     INTEGER,
    licensed_content       INTEGER,
    caption                INTEGER,
    definition             TEXT,
    topic_categories       TEXT,
    thumbnail_url          TEXT,
    view_count             INTEGER,
    like_count             INTEGER,
    comment_count          INTEGER,
    first_seen_at          TEXT NOT NULL,
    stats_fetched_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_videos_channel ON videos (channel_id, published_at);
CREATE INDEX IF NOT EXISTS idx_videos_published ON videos (published_at);

-- Every statistics read is kept, so each video has views at several ages.
CREATE TABLE IF NOT EXISTS video_snapshots (
    video_id      TEXT NOT NULL,
    captured_at   TEXT NOT NULL,
    view_count    INTEGER,
    like_count    INTEGER,
    comment_count INTEGER,
    PRIMARY KEY (video_id, captured_at)
);

CREATE TABLE IF NOT EXISTS channel_snapshots (
    channel_id       TEXT NOT NULL,
    captured_date    TEXT NOT NULL,
    subscriber_count INTEGER,
    view_count       INTEGER,
    video_count      INTEGER,
    PRIMARY KEY (channel_id, captured_date)
);

CREATE TABLE IF NOT EXISTS ingest_state (
    channel_id     TEXT PRIMARY KEY,
    status         TEXT NOT NULL,
    videos_fetched INTEGER NOT NULL DEFAULT 0,
    updated_at     TEXT,
    error          TEXT
);

CREATE TABLE IF NOT EXISTS search_log (
    niche           TEXT NOT NULL,
    query           TEXT NOT NULL,
    language        TEXT NOT NULL,
    page            INTEGER NOT NULL,
    page_token      TEXT,
    next_page_token TEXT,
    results         INTEGER,
    ran_at          TEXT,
    PRIMARY KEY (niche, query, language, page)
);

CREATE TABLE IF NOT EXISTS quota_log (
    pacific_date TEXT PRIMARY KEY,
    units        INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS wiki_pageviews (
    project TEXT NOT NULL,
    article TEXT NOT NULL,
    niche   TEXT,
    date    TEXT NOT NULL,
    views   INTEGER NOT NULL,
    PRIMARY KEY (project, article, date)
);
"""


def utcnow() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=60000")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    return con
