# Influencer Intel v1

Predicts how a creator's next post will do **compared with their usual post** (lift, in log
views), as a range: P10 / P50 / P90. The plan shows P50 and the 80% range, converted back
to views with the creator's baseline.

## Models

| Name | What it is |
|---|---|
| `M1_lgbm_raw` | Three LightGBM quantile regressors (α = 0.1, 0.5, 0.9) on the point-in-time features of `docs/features.md`, plus the topic cluster. Predictions sorted per row so P10 ≤ P50 ≤ P90. |
| `M2_lgbm_cqr` | M1 with **conformalised quantile regression**: the P10–P90 range is widened or narrowed by the finite-sample quantile of the misses on a calibration set, separately for each format (Short / long) × creator size group (typical views < 10k, 10k–100k, > 100k). This is the model the app uses. |
| `ranker` | LightGBM **LambdaRank**: orders posts of the same niche published in the same week (relevance = lift quintile inside the group). Used to order candidates in the plan. |
| `B1_recent_median` | **Brief's baseline 1**: the creator's recent median, i.e. lift = 0. Range = training spread of lifts. |
| `B1b_recent_mean`, `B1c_creator_spread` | Stronger simple variants: recent mean; median ± the creator's own spread. |
| `B2_llm` | **Brief's baseline 2**: Claude guesses P10/P50/P90 views from the same facts a planner sees (creator's typical views, spread, momentum, the post's niche, format, type, timing, title). Never sees the answer. |

## Data use

- **Train**: oldest posts. **Validation** is cut in time: its first half stops boosting early,
  its second half calibrates the ranges. **Test**: the newest 15%, after a 28-day embargo.
  No step that fits anything sees the test period.
- Categories (niche, content type, topic…) use levels seen ≥ 5 times in train only.
- At planning time `log_age_at_fetch` is set to a 30-day horizon, so predictions are
  "views after about a month".

## Metrics (`make evaluate`)

| Metric | Question it answers |
|---|---|
| MAE / RMSE of lift | How far off is P50, in log views? (0.3 ≈ off by a factor 1.35) |
| Spearman | Does a higher prediction mean a better post? |
| Within-group Spearman | Same, inside one niche and week: the choice a planner actually makes |
| Top-10% precision | Of the posts we rate best, how many really are in the top 10%? (random = 0.10) |
| 80% range coverage, width | Does the range contain the truth ~80% of the time, and how wide is it? |
| Pinball loss | Quality of all three quantiles together |

Every metric is also reported by format (Short / long), creator size (typical views
< 10k, 10k–100k, > 100k) and niche. When the LLM baseline has run, all models are also
scored on exactly the posts the LLM answered, so the comparison is like for like.

## LLM baseline cost control

`configs/intel.yaml → llm_baseline`: a fixed sample of `n_posts` test posts (300), 20 posts per
request, low effort, and `max_usd` (3.0): before each request the running cost (from real
token usage) plus a cautious estimate of the next request must stay under the cap. Answers
are saved after every request, so a re-run only asks about posts not answered yet.
`make llm-estimate` prints the expected cost without calling the API.

## Leakage disclosure

Printed in every metrics file: history views are read at collection time, not at the post's
publish time; the 28-day gap keeps this small. See `docs/features.md`.

## Ablations

`sir train --drop topic` (or any feature names) retrains without those features; the
dropped list is saved in `metrics.json`. Training warns when a quantile model stops in under
30 trees, which means it barely moved from a constant prediction.
