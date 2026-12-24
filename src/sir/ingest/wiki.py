"""Daily Wikipedia pageviews per topic: a public, official signal of interest
over time for Trend Scout. Source: Wikimedia REST API (per-article metrics).
"""

from __future__ import annotations

import logging
import sqlite3
import time
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"


def iter_topics(cfg: dict[str, Any]):
    for niche, spec in cfg["topics"].items():
        for item in spec:
            if isinstance(item, str):
                yield niche, "en.wikipedia", item
            else:
                yield niche, item.get("project", "en.wikipedia"), item["article"]


def fetch_article(
    http: httpx.Client, project: str, article: str, start: date, end: date
) -> list[tuple[str, int]]:
    title = quote(article.replace(" ", "_"), safe="")
    url = (
        f"{API}/{project}/all-access/user/{title}/daily/"
        f"{start.strftime('%Y%m%d')}00/{end.strftime('%Y%m%d')}00"
    )
    resp = http.get(url)
    if resp.status_code == 404:
        log.warning("no pageview data for %s:%s (check the article title)", project, article)
        return []
    resp.raise_for_status()
    out = []
    for item in resp.json().get("items", []):
        day = datetime.strptime(item["timestamp"][:8], "%Y%m%d").date().isoformat()
        out.append((day, int(item["views"])))
    return out


def run_wiki(
    con: sqlite3.Connection, cfg: dict[str, Any], user_agent: str, start: date
) -> dict[str, int]:
    end = datetime.now(UTC).date() - timedelta(days=1)
    articles = rows = 0
    with httpx.Client(timeout=30.0, headers={"User-Agent": user_agent}) as http:
        for niche, project, article in iter_topics(cfg):
            last = con.execute(
                "SELECT MAX(date) FROM wiki_pageviews WHERE project=? AND article=?",
                (project, article),
            ).fetchone()[0]
            since = max(start, date.fromisoformat(last) + timedelta(days=1)) if last else start
            if since > end:
                continue
            try:
                data = fetch_article(http, project, article, since, end)
            except httpx.HTTPError as exc:
                log.error("%s:%s failed: %r", project, article, exc)
                continue
            con.executemany(
                "INSERT OR REPLACE INTO wiki_pageviews (project, article, niche, date, views) "
                "VALUES (?, ?, ?, ?, ?)",
                [(project, article, niche, d, v) for d, v in data],
            )
            con.commit()
            articles += 1
            rows += len(data)
            time.sleep(0.1)  # stay well under Wikimedia's rate limits
    return {"articles": articles, "rows": rows}
