"""Deterministic synthetic warehouse for feature/leakage tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from sir import db

FETCH = datetime(2026, 12, 20, tzinfo=UTC)
TITLES = ["How to apply sunscreen", "Honest review of new phone", "My daily vlog",
          "Top 5 tips for oily skin", "Funny prank #shorts", "सनस्क्रीन कैसे लगाएं",
          "Unboxing the new laptop", "Recipe: masala oats"]


def make_warehouse(n_creators: int = 4, n_videos: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    con = db.connect(":memory:")
    niches = ["beauty_skincare", "tech_gadgets"]
    for c in range(n_creators):
        cid = f"UC_{c}"
        niche = niches[c % 2]
        con.execute(
            "INSERT INTO channels (channel_id, anon_id, niche, language_hint, country, "
            "channel_published_at, subscriber_count, video_count, uploads_playlist_id, tier, "
            "selected) VALUES (?, ?, ?, 'en', 'IN', '2018-01-01T00:00:00Z', 100000, ?, ?, "
            "'mid', 1)",
            (cid, f"cr_{c:012d}", niche, n_videos, "UU" + cid),
        )
        base = rng.uniform(8, 12)
        growth = rng.uniform(-0.002, 0.004)
        start = FETCH - timedelta(days=500)
        times = sorted(start + timedelta(days=float(d))
                       for d in rng.uniform(0, 495, size=n_videos))
        for i, t in enumerate(times):
            title = TITLES[(i + c) % len(TITLES)]
            sponsored = rng.random() < 0.15
            lv = base + growth * (t - start).days + rng.normal(0, 0.6) - (0.3 if sponsored else 0)
            views = int(np.expm1(max(lv, 1)))
            con.execute(
                "INSERT INTO videos (video_id, channel_id, published_at, title, description, "
                "tags_json, category_id, duration_s, has_paid_placement, caption, definition, "
                "view_count, like_count, comment_count, first_seen_at, stats_fetched_at) "
                "VALUES (?, ?, ?, ?, ?, '[\"tag\"]', '26', ?, ?, 0, 'hd', ?, ?, ?, ?, ?)",
                (
                    f"{cid}_v{i}", cid, t.strftime("%Y-%m-%dT%H:%M:%SZ"), title,
                    "Use code SAVE10" if sponsored else "Thanks for watching",
                    45 if "#shorts" in title else int(rng.integers(300, 1500)),
                    1 if sponsored else 0, views, int(views * 0.04), int(views * 0.002),
                    FETCH.isoformat(), FETCH.isoformat(),
                ),
            )
    # a few snapshots for the most recent videos (exact-age labels)
    recent = con.execute(
        "SELECT video_id, published_at FROM videos ORDER BY published_at DESC LIMIT 10"
    ).fetchall()
    for r in recent:
        pub = datetime.fromisoformat(r["published_at"])
        for age in (0.5, 2.0, 4.0, 8.0):
            con.execute(
                "INSERT INTO video_snapshots (video_id, captured_at, view_count) VALUES (?, ?, ?)",
                (r["video_id"], (pub + timedelta(days=age)).isoformat(), int(1000 * age)),
            )
    # wiki pageviews for both niches
    day0 = FETCH.date() - timedelta(days=600)
    for niche, article in (("beauty_skincare", "Sunscreen"), ("tech_gadgets", "iPhone")):
        for d in range(600):
            day = day0 + timedelta(days=d)
            views = int(1000 + 300 * np.sin(d / 30) + rng.normal(0, 30))
            con.execute(
                "INSERT INTO wiki_pageviews (project, article, niche, date, views) "
                "VALUES ('en.wikipedia', ?, ?, ?, ?)", (article, niche, day.isoformat(), views),
            )
    con.commit()
    return con
