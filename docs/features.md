# Dataset v1: features, labels and leakage policy

One row per video of a selected creator. Built by `sir features` from the warehouse into
`data/features/dataset_v1.parquet`, with `spec_v1.json` (feature lists, config, split
boundaries, data fingerprint) and `report_v1.json` (counts and distributions).

## The prediction task

> How will this creator's next post do **compared with their usual posts**?

- **Label `y_lift`** = `log1p(views at collection)` − `baseline`
- **`baseline`** = median `log1p(views)` of the creator's last 15 *history* posts (below)
- Only videos aged **28–400 days at collection** get a label: by 28 days most of a video's views
  have arrived, so views at collection stand in for "final" views.
- `log_age_at_fetch` is a **measurement control**, not a property of the post. At prediction
  time it is set to the planning horizon.

Exact-age labels (`y_lift_d1`, `y_lift_d3`, `y_lift_d7`) are interpolated from the 6-hourly
snapshots for videos published while collection runs. They are the cleanest test of
short-horizon predictions and feed the growth curves behind the plan's kill criteria.

### Growth curves: every label at 30 days (`target.mode: age_adjusted`)

Views at collection depend on how old the video was. Per-format growth curves
(`src/sir/features/growth.py`) convert every label to **log views at 30 days**:

- posts aged **3–27 days** are scaled up ("adjusted" labels, weight 0.5 → 1 as they age),
  so recent posts, the ones closest to the test period, can be trained on;
- posts aged **28–400 days** ("matured") are scaled down to remove views gathered after
  month one.

The curve comes from the same video seen at two ages (snapshots, interpolated in log age
only between nearby observations), with a monotone cross-sectional fit where snapshots
do not reach yet. Each age interval records its source in `spec_v1.json`, and the dataset
falls back to matured-only labels if less than 60% of the curve has data behind it.

## Leakage policy

Every feature must be known at the moment the post goes live.

| Rule | Why |
|---|---|
| A post's **history** = the creator's posts published **≥ 28 days before it** | Their views were read at collection time, i.e. later. A post that was already 28+ days old by then had mostly stopped growing, so its views at collection are close to what was visible at the time. This is disclosed as a "recorded later" field. |
| Posts inside the 28-day gap only contribute **publish times** (cadence) | Publish times are public immediately; their views are not used. |
| **Subscriber counts are not features** | The API only gives today's count. Daily `channel_snapshots` give true point-in-time counts from collection day 1 onwards. |
| Trend features use pageviews **up to the day before** the post | `shift(1)` before every rolling window. |
| Topic clusters are **fitted on the training split only** | Test-period text never shapes the topics. |
| **Time split with 28-day embargo** between train / val / test | No training label overlaps the evaluation period. |

These rules are enforced by tests (`tests/test_features.py`):

- `test_features_ignore_outcomes_inside_gap_and_future`: randomises views and likes of every
  post published after *t − 28 days* and checks the features of the post at *t* do not change.
  Shortening the gap to zero makes this test fail, so it does catch leaks.
- `test_trend_ignores_same_day_and_future`, `test_splits_are_ordered_with_embargo`,
  `test_no_post_time_fields_in_features`.

## Features

### Creator history (point-in-time, views of history posts only)
| Feature | Meaning |
|---|---|
| `hist_n` | number of history posts (cold start if < 5) |
| `hist_median`, `hist_mean`, `hist_std`, `hist_p25`, `hist_p75`, `hist_max` | distribution of log views over the last 15 history posts |
| `hist_trend` | median of last 5 − median of last 15: momentum, catches rising creators |
| `hist_like_rate`, `hist_comment_rate` | typical engagement per view |
| `fmt_hist_n`, `fmt_hist_median`, `fmt_advantage` | same for the post's format (Short vs long) and its edge over the creator's overall median |
| `type_hist_n`, `type_hist_median`, `type_advantage` | same for the content type (tutorial, review, …): *"her tutorials do better than her usual content, but she has posted only six"* |
| `spons_hist_n`, `spons_hist_share`, `spons_hist_lift` | how often the creator does sponsored posts and how those do vs organic ones |
| `days_since_hist_last` | how stale the history is |

### Cadence (all earlier posts)
`days_since_prev`, `posts_7d`, `posts_30d`, `posts_90d`

### The post itself
- **Format and type**: `is_short` (under 61 s, or up to 180 s with #shorts), `content_type`
  (13 title-cue classes in English, Hinglish and Hindi; replaced by a trained classifier on day 5)
- **Sponsorship**: `sponsored_api` (YouTube paid-placement flag), `sponsored_text` (disclosure
  patterns: #ad, paid partnership, discount codes…), `sponsored` (either), `affiliate`
- **Text**: title length, words, digits, `?`, `!`, caps ratio, emoji, hashtags; description length
  and links; tag count
- **Language**: share of each script in title + tags (Latin, Devanagari, Bengali, Gurmukhi,
  Gujarati, Tamil, Telugu, Kannada, Malayalam) and `dominant_script`
- **Production**: duration, captions, HD, made for kids, was live
- **Time**: hour and weekday in IST, month, channel age at posting
- **Category**: `niche`, YouTube `category_id`, discovery `language_hint`

### Topic momentum (Trend Scout v0)
`trend_short` (last 7 days vs the 28 before), `trend_long` (last 28 vs the 90 before): mean change
in log Wikipedia pageviews across the niche's articles, using days before the post only.

### Text embeddings and topics
`sir embed` encodes `title | tags` with `intfloat/multilingual-e5-base` on the GPU (float16,
incremental). `sir topics` clusters them (MiniBatchKMeans, k = 120, fitted on train) and labels
each topic with class-TF-IDF keywords.

## Known limits

- History views are read later than the post (mitigated by the 28-day gap, disclosed).
- Only each creator's latest 250 videos are collected, so the oldest of them have short histories;
  they fall under the cold-start rule rather than being trained on with a biased baseline.
- `sponsored` misses undisclosed sponsorships; `content_type` cues miss untagged formats.
