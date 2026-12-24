"""Command-line entry point: `python -m sir.cli <command>` (or `sir <command>`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date

from sir import db
from sir.config import get_settings, load_yaml
from sir.privacy import get_salt
from sir.youtube.client import YouTubeClient
from sir.youtube.quota import QuotaTracker


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _client(con, settings, *, use_reserve: bool = False) -> YouTubeClient:
    quota = QuotaTracker(con, settings.daily_quota, settings.quota_reserve)
    return YouTubeClient(settings.youtube_api_key or "", quota, use_reserve=use_reserve)


def cmd_init(args, settings, con) -> dict:
    get_salt(settings.data_dir)
    return {"db": str(settings.db_path), "data_dir": str(settings.data_dir),
            "api_key_set": bool(settings.youtube_api_key)}


def cmd_discover(args, settings, con) -> dict:
    from sir.ingest.discover import run_discovery

    cfg = load_yaml("niches.yaml")
    return run_discovery(con, _client(con, settings), cfg, max_calls=args.max_calls,
                         pages_per_query=args.pages)


def cmd_select(args, settings, con) -> dict:
    from sir.ingest.discover import fetch_candidate_channels, select_channels

    cfg = load_yaml("niches.yaml")
    fetched = fetch_candidate_channels(con, _client(con, settings), get_salt(settings.data_dir))
    counts = select_channels(con, cfg)
    total = sum(sum(t.values()) for t in counts.values())
    return {"channels_fetched": fetched, "selected": total, "by_niche": counts}


def cmd_ingest(args, settings, con) -> dict:
    from sir.ingest.videos import run_ingest

    return run_ingest(con, _client(con, settings), settings.raw_dir,
                      max_videos=args.max_videos, limit=args.limit)


def cmd_snapshot(args, settings, con) -> dict:
    from sir.ingest.snapshot import run_snapshot

    return run_snapshot(con, _client(con, settings, use_reserve=True),
                        window_days=args.window_days, max_videos=args.max_videos,
                        refresh_feeds=not args.no_feeds)


def cmd_wiki(args, settings, con) -> dict:
    from sir.ingest.wiki import run_wiki

    return run_wiki(con, load_yaml("trend_topics.yaml"), settings.wiki_user_agent,
                    date.fromisoformat(args.start))


def cmd_status(args, settings, con) -> dict:
    q = lambda sql: con.execute(sql).fetchone()[0]
    quota = QuotaTracker(con, settings.daily_quota, settings.quota_reserve)
    by_niche = {
        r["niche"]: {"selected": r["n"], "ingested": r["done"]}
        for r in con.execute(
            "SELECT c.niche, COUNT(*) n, SUM(CASE WHEN s.status='done' THEN 1 ELSE 0 END) done "
            "FROM channels c LEFT JOIN ingest_state s ON s.channel_id = c.channel_id "
            "WHERE c.selected = 1 GROUP BY c.niche ORDER BY c.niche"
        )
    }
    return {
        "quota_used_today": quota.used(),
        "quota_limit": settings.daily_quota,
        "search_calls": q("SELECT COUNT(*) FROM search_log"),
        "candidate_channels": q("SELECT COUNT(DISTINCT channel_id) FROM channel_candidates"),
        "channels_fetched": q("SELECT COUNT(*) FROM channels"),
        "channels_selected": q("SELECT COUNT(*) FROM channels WHERE selected = 1"),
        "channels_ingested": q("SELECT COUNT(*) FROM ingest_state WHERE status = 'done'"),
        "channels_failed": q("SELECT COUNT(*) FROM ingest_state WHERE status IN ('failed','error')"),
        "videos": q("SELECT COUNT(*) FROM videos"),
        "video_snapshots": q("SELECT COUNT(*) FROM video_snapshots"),
        "snapshot_runs": q("SELECT COUNT(DISTINCT captured_at) FROM video_snapshots"),
        "channel_snapshot_days": q("SELECT COUNT(DISTINCT captured_date) FROM channel_snapshots"),
        "wiki_articles": q("SELECT COUNT(DISTINCT article) FROM wiki_pageviews"),
        "by_niche": by_niche,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sir", description="Spend It Right data pipeline")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create the warehouse and anonymisation salt")

    d = sub.add_parser("discover", help="search niche queries for active creators (100 units/call)")
    d.add_argument("--max-calls", type=int, default=80)
    d.add_argument("--pages", type=int, default=None, help="pages per query (default: config)")

    sub.add_parser("select", help="fetch candidate channel details and pick a balanced set")

    i = sub.add_parser("ingest", help="fetch recent videos of selected channels (resumable)")
    i.add_argument("--max-videos", type=int, default=250)
    i.add_argument("--limit", type=int, default=None, help="max channels this run")

    s = sub.add_parser("snapshot", help="RSS new uploads + stats snapshot of recent videos")
    s.add_argument("--window-days", type=int, default=21)
    s.add_argument("--max-videos", type=int, default=6000)
    s.add_argument("--no-feeds", action="store_true")

    w = sub.add_parser("wiki", help="Wikipedia daily pageviews for trend topics")
    w.add_argument("--start", default="2022-01-01")

    sub.add_parser("status", help="show collection progress and today's quota")
    return p


COMMANDS = {
    "init": cmd_init, "discover": cmd_discover, "select": cmd_select, "ingest": cmd_ingest,
    "snapshot": cmd_snapshot, "wiki": cmd_wiki, "status": cmd_status,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    settings = get_settings()
    con = db.connect(settings.db_path)
    try:
        result = COMMANDS[args.command](args, settings, con)
    except ValueError as exc:
        logging.getLogger("sir").error("%s", exc)
        return 2
    finally:
        con.close()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
