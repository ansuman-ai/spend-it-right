# Day 5: Trend Scout, Campaign Auditor, mid-campaign reallocation

## Trend Scout (`src/sir/trend/scout.py`)

**Question:** will public interest in a niche rise or fall over the next 1–4 weeks?

- **Signal:** weekly mean log Wikipedia pageviews for each niche's articles (`configs/trend_topics.yaml`). Only complete weeks are used.
- **Target:** the change in the niche index from week t to t+h, averaged over articles in log space. Per-article levels cancel out, so one big article cannot dominate.
- **Features, known at the end of week t:**
  - momentum over 1–26 weeks
  - change from a year ago
  - **last year's change over the same weeks**, which captures seasonality (exam season, Diwali, IPL)
  - 8-week volatility
  - level against the 52-week mean
  - week of year
  - horizon
- **Model:** one global LightGBM quantile model (P10/P50/P90) for all niches and horizons, with conformal calibration per horizon.
- **Time split:** train | gap | calibration (26 weeks) | gap | test (26 weeks). Each gap is 4 weeks, so no target window crosses into the next part.
- **Baselines:** T0 random walk (no change) and T0b seasonal naive (last year's change).
- **Honesty check:** `creator_lift_check` gives the Spearman correlation between forecast interest change and the change in the niche's median creator lift. It shows how far Wikipedia interest actually relates to creator views. If it is near 0, the planner should use trends only as a tie-breaker.
- **Labels:** the outlook says "rising" or "falling" only when the whole 80% range is on one side of zero. Otherwise it says "no clear change".

## Campaign Auditor (`src/sir/audit/auditor.py`)

Every signal is a robust z-score (median/MAD). It compares each creator with similar channels (same niche and size band) or with their own history. A MAD floor stops near-identical peers from turning small differences into large scores.

| Signal | Compared with | Needs |
|---|---|---|
| low / high engagement (likes per view) | niche × size peers | video counts |
| comment-to-like ratio | niche × size peers | video counts |
| views per subscriber | niche peers | visible subscriber count |
| hit dependence (view share of the top 10% of videos) | niche peers | video counts |
| late view jumps (videos older than 30 days growing >10%/day) | growth physics | repeated video snapshots |
| subscriber jumps | the creator's own daily changes | daily channel snapshots |

An Isolation Forest over the z-scores gives a combined unusualness percentile.

The output is `no notes`, `minor note` or `closer look advised`, with plain-language notes. **The wording never claims fraud.** A viral video, a giveaway or a platform clean-up can explain any one of these signals. A test checks that the output contains no accusing words and only `cr_` pseudonyms.

The **content profile** for each creator covers:
- Shorts share
- disclosed sponsorship share (YouTube flag and text), and affiliate links
- made-for-kids share, which matters for ad rules
- main content types

## Mid-campaign reallocation (`src/sir/plan/realloc.py`)

The model works in log 30-day views per post:

```
creator level   c ~ N(m0, tau0²)      prior from the creator forecast (P10/P50/P90)
one post        y = c + e,  e ~ N(0, s_post²)
early reading   z = log1p(views at age t) − growth_offset(t) = y + n,  n ~ N(0, sigma(t)²)
```

- **Update:** a conjugate normal update gives the creator posterior. A noisy day-1 reading moves the estimate less than a day-7 reading.
- **Measuring sigma(t):** `calibrate_sigma` measures sigma(t) on posts that have both a snapshot reading at 1, 3 or 7 days and a measured 30-day label. Until enough snapshots exist, conservative defaults are used.
- **Reallocation:** the unspent budget is filled greedily by value per rupee. By default a post's value is its posterior *median* views, so a lucky first post is not over-trusted. Each repeat post by the same creator is worth 15% less. Posts that cannot be cancelled are kept.
- **Decision:** Monte Carlo draws from the posteriors give `p_new_beats_old`. The old plan is kept unless that chance is at least 70%.

**Backtest (`make realloc-backtest`).** Each simulated campaign uses creators from one niche, priced in proportion to their usual views, so the starting plan is fair. The first post's early reading is its real views plus noise at the measured projection error. The rest of the budget is reallocated and scored on the creators' real later posts. The backtest reports:
- the median gain
- the share of campaigns that improved
- the 10th-percentile gain (the downside)
- an oracle that knows each creator's true later average (the ceiling)

The early reading is simulated, and the report says so.
