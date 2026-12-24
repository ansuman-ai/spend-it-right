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

## Creator-level forecast (`make train-creator`)

A brand buys a creator's next few posts, not one post. One row per creator every 14 days
(anchor T): features of their first post at or after T (all point-in-time), target = median
30-day log views of their posts in [T, T+30 days) minus the baseline. Windows are clipped at
the end of their split. Same LightGBM quantiles + conformal ranges; baseline `C0` = "the
creator keeps doing what they do". Cold-start creators get their niche's training
distribution as a prior. An average over several posts is much more predictable than one
post, which is why the optimizer works at this level.

## Text model (`make text-model`)

Fine-tuned `microsoft/mdeberta-v3-base` (multilingual) predicts lift from
`niche | format | content type | title | tags`. Folds are grouped by creator: a training
post's prediction comes from models that never saw that creator, so LightGBM cannot learn
to trust a memorised value (tested with a memorising learner). Val/test posts get the
average of the fold models. The result joins the post-level model as `text_pred`.
`make text-quick` does the same with a character TF-IDF ridge on the CPU.

## Explanations

`IntelModel.explain()` and `IntelModel.compare(a, b)` use LightGBM's exact TreeSHAP
contributions: a post's P50 lift equals the sum of its feature contributions plus a bias, so
"why this creator" and "why not that one" come from the model's own numbers. The LLM only
words them.
