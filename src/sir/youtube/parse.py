"""Turn raw API items into flat rows for the warehouse."""

from __future__ import annotations

import json
import re
from typing import Any

_DURATION = re.compile(
    r"^P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+(?:\.\d+)?)S)?)?$"
)

TIERS = [  # (name, min subscribers inclusive)
    ("macro", 1_000_000),
    ("mid", 100_000),
    ("micro", 10_000),
    ("nano", 0),
]


def parse_duration(value: str | None) -> int | None:
    """ISO-8601 duration (e.g. PT1H2M3S) to whole seconds."""
    if not value:
        return None
    m = _DURATION.match(value)
    if not m:
        return None
    d, h, mi, s = (float(m.group(k) or 0) for k in ("d", "h", "m", "s"))
    return int(d * 86400 + h * 3600 + mi * 60 + s)


def tier_for(subscribers: int | None) -> str | None:
    if subscribers is None:
        return None
    for name, floor in TIERS:
        if subscribers >= floor:
            return name
    return None


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bool(value: Any) -> int | None:
    if value is None:
        return None
    return 1 if value in (True, "true", "True") else 0


def best_thumbnail(thumbnails: dict[str, Any]) -> str | None:
    for key in ("maxres", "standard", "high", "medium", "default"):
        if key in thumbnails:
            return thumbnails[key].get("url")
    return None


def parse_channel(item: dict[str, Any]) -> dict[str, Any]:
    sn = item.get("snippet", {})
    st = item.get("statistics", {})
    cd = item.get("contentDetails", {})
    br = item.get("brandingSettings", {}).get("channel", {})
    subs = None if st.get("hiddenSubscriberCount") else _int(st.get("subscriberCount"))
    return {
        "channel_id": item["id"],
        "title": sn.get("title"),
        "country": sn.get("country") or br.get("country"),
        "default_language": sn.get("defaultLanguage") or br.get("defaultLanguage"),
        "channel_published_at": sn.get("publishedAt"),
        "subscriber_count": subs,
        "hidden_subscriber_count": _bool(st.get("hiddenSubscriberCount")),
        "view_count": _int(st.get("viewCount")),
        "video_count": _int(st.get("videoCount")),
        "uploads_playlist_id": cd.get("relatedPlaylists", {}).get("uploads"),
        "topic_categories": json.dumps(item.get("topicDetails", {}).get("topicCategories", [])),
        "tier": tier_for(subs),
    }


def parse_video(item: dict[str, Any]) -> dict[str, Any]:
    sn = item.get("snippet", {})
    st = item.get("statistics", {})
    cd = item.get("contentDetails", {})
    status = item.get("status", {})
    paid = item.get("paidProductPlacementDetails")
    return {
        "video_id": item["id"],
        "channel_id": sn.get("channelId"),
        "published_at": sn.get("publishedAt"),
        "title": sn.get("title"),
        "description": sn.get("description"),
        "tags_json": json.dumps(sn.get("tags", []), ensure_ascii=False),
        "category_id": sn.get("categoryId"),
        "duration_s": parse_duration(cd.get("duration")),
        "default_language": sn.get("defaultLanguage"),
        "default_audio_language": sn.get("defaultAudioLanguage"),
        "live_broadcast_content": sn.get("liveBroadcastContent"),
        "was_live": 1 if "liveStreamingDetails" in item else 0,
        "made_for_kids": _bool(status.get("madeForKids")),
        "has_paid_placement": None if paid is None else _bool(paid.get("hasPaidProductPlacement")),
        "licensed_content": _bool(cd.get("licensedContent")),
        "caption": _bool(cd.get("caption")),
        "definition": cd.get("definition"),
        "topic_categories": json.dumps(item.get("topicDetails", {}).get("topicCategories", [])),
        "thumbnail_url": best_thumbnail(sn.get("thumbnails", {})),
        "view_count": _int(st.get("viewCount")),
        "like_count": _int(st.get("likeCount")),
        "comment_count": _int(st.get("commentCount")),
    }


def parse_stats(item: dict[str, Any]) -> dict[str, Any]:
    st = item.get("statistics", {})
    return {
        "video_id": item["id"],
        "view_count": _int(st.get("viewCount")),
        "like_count": _int(st.get("likeCount")),
        "comment_count": _int(st.get("commentCount")),
    }
