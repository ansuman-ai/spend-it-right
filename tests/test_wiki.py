from datetime import date

import httpx

from sir.ingest import wiki


def test_wiki_retries_429_and_resumes(con, monkeypatch):
    monkeypatch.setattr(wiki.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1"})
        if "Missing" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, json={"items": [
            {"timestamp": "2026010100", "views": 10}, {"timestamp": "2026010200", "views": 12}]})

    real_client = httpx.Client
    monkeypatch.setattr(
        wiki.httpx, "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    cfg = {"topics": {"skincare": ["Sunscreen", "Missing article"]}}
    out = wiki.run_wiki(con, cfg, "test-agent", date(2026, 1, 1))
    assert out == {"articles": 2, "rows": 2}
    n = con.execute("SELECT COUNT(*) FROM wiki_pageviews WHERE article='Sunscreen'").fetchone()[0]
    assert n == 2
