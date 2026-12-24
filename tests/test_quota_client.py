import httpx
import pytest

from sir.youtube.client import YouTubeAPIError, YouTubeClient
from sir.youtube.quota import QuotaExhausted, QuotaTracker


def make_client(con, handler, limit=1000, reserve=100, use_reserve=False):
    quota = QuotaTracker(con, limit, reserve)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return YouTubeClient("k", quota, use_reserve=use_reserve, http=http, backoff_base=0.0)


def test_quota_charges_and_reserve(con):
    q = QuotaTracker(con, daily_limit=250, reserve=50)
    q.charge("search")
    q.charge("search")
    assert q.used() == 200
    with pytest.raises(QuotaExhausted):
        q.charge("videos")  # 200 + 1 > 250 - 50
    q.charge("videos", allow_reserve=True)  # snapshot job may dip into the reserve
    assert q.used() == 201


def test_mark_exhausted_blocks_rest_of_day(con):
    q = QuotaTracker(con, daily_limit=500, reserve=0)
    q.mark_exhausted()
    assert q.remaining() == 0


def test_retries_transient_then_succeeds(con):
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={"error": {"errors": [{"reason": "backendError"}]}})
        return httpx.Response(200, json={"items": [{"id": "v1"}]})

    client = make_client(con, handler)
    assert client.videos(["v1"], stats_only=True) == [{"id": "v1"}]
    assert calls["n"] == 3
    assert client.quota.used() == 3  # every attempt is charged


def test_quota_exceeded_from_api_stops(con):
    def handler(request):
        return httpx.Response(403, json={"error": {"errors": [{"reason": "quotaExceeded"}],
                                                   "message": "quota"}})

    client = make_client(con, handler)
    with pytest.raises(QuotaExhausted):
        client.videos(["v1"])
    assert client.quota.remaining() == 0


def test_non_retryable_error_raises(con):
    def handler(request):
        return httpx.Response(404, json={"error": {"errors": [{"reason": "playlistNotFound"}],
                                                   "message": "nope"}})

    client = make_client(con, handler)
    with pytest.raises(YouTubeAPIError) as info:
        client.playlist_video_ids("UUx", 100)
    assert info.value.status == 404


def test_drops_unsupported_part_once(con):
    seen = []

    def handler(request):
        part = request.url.params["part"]
        seen.append(part)
        if "paidProductPlacementDetails" in part:
            return httpx.Response(400, json={"error": {"errors": [{"reason": "unknownPart"}],
                                                       "message": "bad part"}})
        return httpx.Response(200, json={"items": [{"id": "v1"}]})

    client = make_client(con, handler)
    client.videos(["v1"])
    client.videos(["v2"])
    assert "paidProductPlacementDetails" in seen[0]
    assert all("paidProductPlacementDetails" not in p for p in seen[1:])
    assert len(seen) == 3


def test_playlist_pagination_and_cap(con):
    def handler(request):
        token = request.url.params.get("pageToken")
        page = int(token) if token else 0
        items = [{"contentDetails": {"videoId": f"v{page}_{i}"}} for i in range(50)]
        body = {"items": items}
        if page < 5:
            body["nextPageToken"] = str(page + 1)
        return httpx.Response(200, json=body)

    client = make_client(con, handler)
    ids = client.playlist_video_ids("UU1", 120)
    assert len(ids) == 120
    assert client.quota.used() == 3
