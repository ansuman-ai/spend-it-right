import json

import pytest

from sir.privacy import anon_id
from sir.youtube.parse import parse_channel, parse_duration, parse_video, tier_for


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PT12M5S", 725),
        ("PT58S", 58),
        ("PT1H", 3600),
        ("PT1H2M3S", 3723),
        ("P1DT1S", 86401),
        ("P0D", 0),
        ("", None),
        (None, None),
        ("garbage", None),
    ],
)
def test_parse_duration(raw, expected):
    assert parse_duration(raw) == expected


@pytest.mark.parametrize(
    "subs,tier",
    [(None, None), (5_000, "nano"), (10_000, "micro"), (99_999, "micro"), (100_000, "mid"),
     (2_500_000, "macro")],
)
def test_tier_for(subs, tier):
    assert tier_for(subs) == tier


def test_parse_video_full(fixture_json):
    item = fixture_json("videos_response.json")["items"][0]
    row = parse_video(item)
    assert row["video_id"] == "vid_aaa"
    assert row["duration_s"] == 725
    assert row["view_count"] == 152340
    assert row["has_paid_placement"] == 1
    assert row["was_live"] == 0
    assert row["caption"] == 0
    assert row["thumbnail_url"].endswith("maxresdefault.jpg")
    assert json.loads(row["tags_json"]) == ["sunscreen", "skincare"]


def test_parse_video_sparse(fixture_json):
    row = parse_video(fixture_json("videos_response.json")["items"][1])
    assert row["like_count"] is None  # hidden likes stay unknown, never 0
    assert row["has_paid_placement"] is None  # part missing = unknown
    assert row["was_live"] == 1
    assert row["duration_s"] == 58


def test_parse_channel_hidden_subscribers():
    row = parse_channel(
        {
            "id": "UC1",
            "snippet": {"title": "x"},
            "statistics": {"hiddenSubscriberCount": True, "subscriberCount": "0",
                           "videoCount": "50"},
            "contentDetails": {"relatedPlaylists": {"uploads": "UU1"}},
            "brandingSettings": {"channel": {"country": "IN"}},
        }
    )
    assert row["subscriber_count"] is None
    assert row["tier"] is None
    assert row["country"] == "IN"
    assert row["uploads_playlist_id"] == "UU1"


def test_anon_id_stable_and_salted():
    a = anon_id("UC_x", "salt1")
    assert a == anon_id("UC_x", "salt1")
    assert a != anon_id("UC_x", "salt2")
    assert a.startswith("cr_") and len(a) == 15
