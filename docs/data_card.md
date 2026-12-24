# Data card

## Sources

| Source | What | Access | Terms |
|---|---|---|---|
| YouTube Data API v3 | public channel and video metadata and statistics | API key, 10,000 units/day | YouTube API Services Terms of Service |
| YouTube channel RSS feeds | latest ~15 uploads per channel | public, no key | public feed provided by YouTube |
| Wikimedia Pageviews REST API | daily views per Wikipedia article | public, no key | CC0 data; descriptive User-Agent sent |

Live2.ai provided no data. Creator prices, brands and campaigns are **simulated** and labelled as such wherever they appear.

## Coverage

16 niches (beauty & skincare, fashion, fitness, food, tech, personal finance, gaming, education & college life, travel, lifestyle, health, parenting, auto, home & DIY, comedy, sports), searched in English, Hindi and regional languages (Tamil, Telugu, Bengali, Marathi), region India. Target: ~2,400 creators (up to 60 micro, 60 mid, 30 macro per niche) and their latest 250 videos each.

## Known limits (reported honestly)

- **Subscriber counts are only available as of collection time**, not as of each post's date. They are not used as a feature for past posts; the creator's rolling median views of earlier posts is used instead. Daily `channel_snapshots` give true point-in-time subscriber counts from day 1 of collection onwards.
- **Views of older videos are read once, at collection time**, so videos have different ages. Targets use a fixed age where snapshots allow it, and otherwise only videos old enough for views to have levelled off (30+ days), with age as a control.
- **Sponsored-post labels** come from the API's paid-placement flag where available and from disclosure patterns in descriptions ("#ad", "paid partnership", discount codes). Both under-count undisclosed sponsorships.
- Like counts can be hidden by creators; hidden values stay missing, never zero.
- Search results reflect YouTube's ranking, so the sample leans towards creators YouTube surfaces for these queries.

## Privacy

Creator IDs are replaced by salted SHA-256 pseudonyms (`cr_` + 12 hex) in every output. The salt and raw data stay on the local machine and are never committed. No creator is contacted. Anomalies are described as "needs verification", not as fraud.
