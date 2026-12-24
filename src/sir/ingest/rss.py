"""New-upload discovery through YouTube's public channel feeds.

Each channel's Atom feed lists its ~15 latest uploads and costs no API quota.
Checking feeds every few hours catches videos within hours of going live, so
snapshots record their early growth, which is what the growth curves and
the "kill criteria" are built from.
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

log = logging.getLogger(__name__)

FEED_URL = "https://www.youtube.com/feeds/videos.xml"
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
}


def parse_feed(xml_text: str) -> list[tuple[str, str]]:
    """Return (video_id, published_iso) pairs from a channel feed."""
    root = ET.fromstring(xml_text)
    out = []
    for entry in root.findall("atom:entry", NS):
        vid = entry.findtext("yt:videoId", default=None, namespaces=NS)
        published = entry.findtext("atom:published", default=None, namespaces=NS)
        if vid and published:
            out.append((vid, published))
    return out


def fetch_feed(http: httpx.Client, channel_id: str, retries: int = 2) -> list[tuple[str, str]]:
    for attempt in range(retries + 1):
        try:
            resp = http.get(FEED_URL, params={"channel_id": channel_id})
            if resp.status_code == 200:
                return parse_feed(resp.text)
            if resp.status_code == 404:
                return []
        except (httpx.TransportError, ET.ParseError) as exc:
            log.debug("feed %s attempt %d failed: %r", channel_id, attempt, exc)
        time.sleep(1 + attempt)
    return []


def recent_uploads(channel_ids: list[str], workers: int = 8) -> dict[str, list[tuple[str, str]]]:
    results: dict[str, list[tuple[str, str]]] = {}
    with (
        httpx.Client(timeout=20.0, follow_redirects=True) as http,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = {pool.submit(fetch_feed, http, cid): cid for cid in channel_ids}
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()
    return results
