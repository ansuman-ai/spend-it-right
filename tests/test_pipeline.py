"""End-to-end pipeline tests against a fake YouTube API (no network, no quota)."""

import httpx

from sir.ingest import snapshot as snapshot_mod
from sir.ingest.discover import eligible, fetch_candidate_channels, run_discovery, select_channels
from sir.ingest.rss import parse_feed
from sir.ingest.videos import run_ingest
from sir.youtube.client import YouTubeClient
from sir.youtube.quota import QuotaTracker

CFG = {
    "search": {"region_code": "IN", "published_within_days": 365, "pages_per_query": 2},
    "selection": {
        "min_subscribers": 10_000,
        "max_subscribers": 30_000_000,
        "min_video_count": 40,
        "require_country": "IN",
        "allow_missing_country_for_langs": ["hi"],
        "per_niche_tier_caps": {"micro": 1, "mid": 1, "macro": 1},
    },
    "niches": {
        "skincare": {"queries": [{"q": "sunscreen", "lang": "en"}, {"q": "skin hindi", "lang": "hi"}]},
    },
}

CHANNELS = {
    # id: (subs, country, videos)
    "UC_micro_a": (20_000, "IN", 100),
    "UC_micro_b": (30_000, "IN", 100),
    "UC_mid": (300_000, None, 200),   # no country, but found via a Hindi query -> allowed
    "UC_us": (500_000, "US", 200),    # foreign -> excluded
    "UC_tiny": (2_000, "IN", 100),    # below min subscribers
}


def fake_api(request: httpx.Request) -> httpx.Response:
    path = request.url.path.rsplit("/", 1)[-1]
    p = request.url.params
    if path == "search":
        page = p.get("pageToken")
        ids = list(CHANNELS) if p["q"] == "skin hindi" else ["UC_micro_a", "UC_us", "UC_tiny"]
        body = {"items": [{"snippet": {"channelId": c}} for c in ids]}
        if page is None:
            body["nextPageToken"] = "P2"
        return httpx.Response(200, json=body)
    if path == "channels":
        items = []
        for cid in p["id"].split(","):
            subs, country, nvid = CHANNELS[cid]
            items.append({
                "id": cid,
                "snippet": {"title": cid, **({"country": country} if country else {})},
                "statistics": {"subscriberCount": str(subs), "videoCount": str(nvid),
                               "viewCount": "1"},
                "contentDetails": {"relatedPlaylists": {"uploads": "UU" + cid[2:]}},
            })
        return httpx.Response(200, json={"items": items})
    if path == "playlistItems":
        cid = "UC" + p["playlistId"][2:]
        return httpx.Response(200, json={"items": [
            {"contentDetails": {"videoId": f"{cid}_v{i}"}} for i in range(3)]})
    if path == "videos":
        items = []
        for vid in p["id"].split(","):
            cid = vid.rsplit("_v", 1)[0] if "_v" in vid else "UC_micro_a"
            items.append({
                "id": vid,
                "snippet": {"publishedAt": "2099-01-01T00:00:00Z", "channelId": cid,
                            "title": "t"},
                "contentDetails": {"duration": "PT5M"},
                "statistics": {"viewCount": "100", "likeCount": "5", "commentCount": "1"},
            })
        return httpx.Response(200, json={"items": items})
    return httpx.Response(404, json={"error": {"errors": [{"reason": "notFound"}]}})


def client_for(con, use_reserve=False):
    quota = QuotaTracker(con, daily_limit=100_000, reserve=0)
    http = httpx.Client(transport=httpx.MockTransport(fake_api))
    return YouTubeClient("k", quota, use_reserve=use_reserve, http=http, backoff_base=0.0)


def test_discovery_is_resumable(con):
    client = client_for(con)
    first = run_discovery(con, client, CFG, max_calls=1)
    assert first["calls"] == 1
    rest = run_discovery(con, client, CFG, max_calls=100)
    assert rest["calls"] == 3  # 2 queries x 2 pages = 4 total, 1 already done
    again = run_discovery(con, client, CFG, max_calls=100)
    assert again["calls"] == 0
    hits = con.execute(
        "SELECT hits FROM channel_candidates WHERE channel_id='UC_micro_a'").fetchone()[0]
    assert hits == 4


def test_select_balances_and_filters(con, tmp_path):
    client = client_for(con)
    run_discovery(con, client, CFG, max_calls=100)
    assert fetch_candidate_channels(con, client, "salt") == len(CHANNELS)
    counts = select_channels(con, CFG)
    selected = {r[0] for r in con.execute("SELECT channel_id FROM channels WHERE selected=1")}
    # micro cap is 1: the more relevant micro channel (more search hits) wins
    assert selected == {"UC_micro_a", "UC_mid"}
    assert counts == {"skincare": {"micro": 1, "mid": 1}}
    names = {r[0] for r in con.execute("SELECT anon_id FROM channels")}
    assert all(n.startswith("cr_") for n in names)


def test_ingest_then_snapshot(con, tmp_path, monkeypatch):
    client = client_for(con)
    run_discovery(con, client, CFG, max_calls=100)
    fetch_candidate_channels(con, client, "salt")
    select_channels(con, CFG)

    result = run_ingest(con, client, tmp_path, max_videos=250)
    assert result == {"channels_done": 2, "videos": 6, "failed": 0}
    assert run_ingest(con, client, tmp_path)["channels_done"] == 0  # resumable: nothing left
    assert (tmp_path / "videos" / "UC_mid.json.gz").exists()

    # RSS reports one brand-new upload for UC_mid
    monkeypatch.setattr(
        snapshot_mod, "recent_uploads",
        lambda ids: {"UC_mid": [("UC_mid_v99", "2099-01-02T00:00:00+00:00")]},
    )
    snap = snapshot_mod.run_snapshot(con, client_for(con, use_reserve=True), window_days=100000)
    assert snap["new_videos"] == 1
    assert snap["snapshotted"] == 7
    assert snap["channel_snapshots"] == 2
    # ingest + new-upload fetch + snapshot = 2 snapshot rows for old videos, 2 for the new one
    n = con.execute("SELECT COUNT(*) FROM video_snapshots WHERE video_id='UC_mid_v0'").fetchone()[0]
    assert n >= 1
    # channel snapshot runs once per day only
    again = snapshot_mod.run_snapshot(con, client_for(con, use_reserve=True), refresh_feeds=False)
    assert again["channel_snapshots"] == 0


def test_eligible_rules():
    rules = CFG["selection"]
    base = {"subscriber_count": 50_000, "hidden_subscriber_count": 0, "video_count": 100,
            "uploads_playlist_id": "UU1", "country": "IN", "language_hint": "en"}
    assert eligible(base, rules)
    assert not eligible({**base, "country": None}, rules)  # English query, no country
    assert eligible({**base, "country": None, "language_hint": "hi"}, rules)
    assert not eligible({**base, "video_count": 10}, rules)
    assert not eligible({**base, "hidden_subscriber_count": 1}, rules)


def test_parse_feed(fixture_json):
    from pathlib import Path

    xml = (Path(__file__).parent / "fixtures" / "feed.xml").read_text()
    assert parse_feed(xml) == [
        ("vid_new1", "2026-12-23T10:00:00+00:00"),
        ("vid_aaa", "2026-10-01T12:30:00+00:00"),
    ]
