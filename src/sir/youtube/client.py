"""Thin, quota-aware YouTube Data API v3 client.

Uses plain HTTPS (httpx) instead of the Google SDK so every request goes
through one place that charges quota, retries transient errors with backoff
and stops cleanly when the daily quota is gone.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Iterable
from typing import Any

import httpx

from sir.youtube.quota import QuotaExhausted, QuotaTracker

log = logging.getLogger(__name__)

BASE_URL = "https://www.googleapis.com/youtube/v3"

VIDEO_PARTS = [
    "snippet",
    "statistics",
    "contentDetails",
    "status",
    "liveStreamingDetails",
    "topicDetails",
    "paidProductPlacementDetails",
]
CHANNEL_PARTS = ["snippet", "statistics", "contentDetails", "topicDetails", "brandingSettings"]

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
RETRYABLE_REASONS = {"rateLimitExceeded", "userRateLimitExceeded", "backendError", "internalError"}
QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded"}


class YouTubeAPIError(RuntimeError):
    def __init__(self, status: int, reason: str, message: str):
        super().__init__(f"HTTP {status} {reason}: {message}")
        self.status = status
        self.reason = reason


def _error_reason(resp: httpx.Response) -> tuple[str, str]:
    try:
        err = resp.json().get("error", {})
        errors = err.get("errors") or [{}]
        return errors[0].get("reason", "unknown"), err.get("message", resp.text[:200])
    except ValueError:
        return "unknown", resp.text[:200]


def chunks(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


class YouTubeClient:
    def __init__(
        self,
        api_key: str,
        quota: QuotaTracker,
        *,
        use_reserve: bool = False,
        http: httpx.Client | None = None,
        max_retries: int = 5,
        backoff_base: float = 2.0,
    ):
        if not api_key:
            raise ValueError("YOUTUBE_API_KEY is not set (put it in .env)")
        self.api_key = api_key
        self.quota = quota
        self.use_reserve = use_reserve
        self.http = http or httpx.Client(timeout=httpx.Timeout(30.0, connect=15.0))
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._video_parts = list(VIDEO_PARTS)

    # -- core -------------------------------------------------------------
    def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            self.quota.charge(endpoint, allow_reserve=self.use_reserve)
            try:
                resp = self.http.get(
                    f"{BASE_URL}/{endpoint}", params={**params, "key": self.api_key}
                )
            except httpx.TransportError as exc:
                last_error = exc
                self._sleep(attempt, f"{endpoint}: network error {exc!r}")
                continue

            if resp.status_code == 200:
                return resp.json()

            reason, message = _error_reason(resp)
            if resp.status_code == 403 and reason in QUOTA_REASONS:
                self.quota.mark_exhausted()
                raise QuotaExhausted(f"API reports {reason}: {message}")
            if resp.status_code in RETRYABLE_STATUS or reason in RETRYABLE_REASONS:
                last_error = YouTubeAPIError(resp.status_code, reason, message)
                self._sleep(attempt, f"{endpoint}: {last_error}")
                continue
            raise YouTubeAPIError(resp.status_code, reason, message)

        raise YouTubeAPIError(0, "retries_exhausted", repr(last_error))

    def _sleep(self, attempt: int, why: str) -> None:
        delay = self.backoff_base**attempt + random.uniform(0, 1)
        log.warning("retry %d in %.1fs (%s)", attempt + 1, delay, why)
        time.sleep(delay)

    # -- endpoints --------------------------------------------------------
    def search_videos(
        self,
        query: str,
        *,
        region_code: str = "IN",
        language: str | None = None,
        published_after: str | None = None,
        page_token: str | None = None,
        order: str = "relevance",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "part": "snippet",
            "type": "video",
            "q": query,
            "regionCode": region_code,
            "maxResults": 50,
            "order": order,
        }
        if language:
            params["relevanceLanguage"] = language
        if published_after:
            params["publishedAfter"] = published_after
        if page_token:
            params["pageToken"] = page_token
        return self._get("search", params)

    def channels(self, channel_ids: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for batch in chunks(channel_ids, 50):
            data = self._get(
                "channels",
                {"part": ",".join(CHANNEL_PARTS), "id": ",".join(batch), "maxResults": 50},
            )
            out.extend(data.get("items", []))
        return out

    def channel_statistics(self, channel_ids: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for batch in chunks(channel_ids, 50):
            data = self._get(
                "channels", {"part": "statistics", "id": ",".join(batch), "maxResults": 50}
            )
            out.extend(data.get("items", []))
        return out

    def playlist_video_ids(self, playlist_id: str, max_videos: int) -> list[str]:
        ids: list[str] = []
        token: str | None = None
        while len(ids) < max_videos:
            params: dict[str, Any] = {
                "part": "contentDetails",
                "playlistId": playlist_id,
                "maxResults": 50,
            }
            if token:
                params["pageToken"] = token
            data = self._get("playlistItems", params)
            ids.extend(it["contentDetails"]["videoId"] for it in data.get("items", []))
            token = data.get("nextPageToken")
            if not token:
                break
        return ids[:max_videos]

    def videos(self, video_ids: list[str], *, stats_only: bool = False) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for batch in chunks(video_ids, 50):
            out.extend(self._videos_batch(batch, stats_only))
        return out

    def _videos_batch(self, batch: list[str], stats_only: bool) -> list[dict[str, Any]]:
        parts = ["statistics"] if stats_only else self._video_parts
        try:
            data = self._get("videos", {"part": ",".join(parts), "id": ",".join(batch)})
        except YouTubeAPIError as exc:
            # Some API keys/regions reject newer parts; drop it once and go on.
            if (
                not stats_only
                and exc.status == 400
                and "paidProductPlacementDetails" in self._video_parts
            ):
                log.warning("API rejected paidProductPlacementDetails; continuing without it")
                self._video_parts.remove("paidProductPlacementDetails")
                return self._videos_batch(batch, stats_only)
            raise
        return data.get("items", [])
