"""Load warehouse tables into DataFrames."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import pandas as pd

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, format="ISO8601")


def to_seconds(series: pd.Series) -> pd.Series:
    """Datetime -> float seconds since epoch (independent of pandas' time resolution)."""
    return (series - EPOCH).dt.total_seconds()


@dataclass
class Tables:
    videos: pd.DataFrame
    snapshots: pd.DataFrame
    wiki: pd.DataFrame


def load_tables(con: sqlite3.Connection) -> Tables:
    videos = pd.read_sql_query(
        """
        SELECT v.video_id, v.channel_id, v.published_at, v.title, v.description, v.tags_json,
               v.category_id, v.duration_s, v.default_language, v.default_audio_language,
               v.live_broadcast_content, v.was_live, v.made_for_kids, v.has_paid_placement,
               v.caption, v.definition, v.view_count, v.like_count, v.comment_count,
               v.stats_fetched_at,
               c.anon_id, c.niche, c.language_hint, c.channel_published_at
        FROM videos v JOIN channels c ON c.channel_id = v.channel_id
        WHERE c.selected = 1
        """,
        con,
    )
    snapshots = pd.read_sql_query(
        """
        SELECT s.video_id, s.captured_at, s.view_count
        FROM video_snapshots s
        JOIN videos v ON v.video_id = s.video_id
        JOIN channels c ON c.channel_id = v.channel_id
        WHERE c.selected = 1 AND s.view_count IS NOT NULL
        """,
        con,
    )
    wiki = pd.read_sql_query("SELECT project, article, niche, date, views FROM wiki_pageviews", con)

    for col in ("published_at", "stats_fetched_at", "channel_published_at"):
        videos[col] = to_utc(videos[col])
    snapshots["captured_at"] = to_utc(snapshots["captured_at"])
    wiki["date"] = pd.to_datetime(wiki["date"])
    return Tables(videos=videos, snapshots=snapshots, wiki=wiki)
