# Spend It Right: evaluation report

Generated 2026-12-27 06:22 UTC by `make report` from saved results. Creators are cr_ pseudonyms.

## Headline

- **Creator forecast** (what the planner buys): MAE 0.700 vs 0.740 for “recent typical post” (5.4% lower error); 80% ranges hold 83.0% of test outcomes.
- **Single-post forecast**: 7.7% lower error than the creator's recent median; ranges hold 81.3%.
- **vs an LLM guess** (same 299 posts): model MAE 1.001, LLM 1.040 (difference -0.039, 95% interval -0.100 to +0.027: no clear difference in typical error); model ranges hold 84.6%, the LLM's 67.2%.
- **Plan backtest (5% of pool cost)**: planner +90.7% views vs most-followed, +111.0% vs random, 46.8% of a hindsight pick (5 campaigns).
- **Plan backtest (10% of pool cost)**: planner +16.9% views vs most-followed, +33.2% vs random, 41.0% of a hindsight pick (5 campaigns).
- **Plan backtest (25% of pool cost)**: planner +30.9% views vs most-followed, +40.6% vs random, 66.5% of a hindsight pick (5 campaigns).
- **Plan-total range**: the 80% range of a plan's total views held the real total in 64.7% of 300 test portfolios: too narrow: real totals fall outside more often than promised.

## Data and split

- Time split with embargo: train before 2026-08-10, validation 2026-09-07 to 2026-10-05, test from 2026-11-02 to 2026-11-29.
- Dataset fingerprint `819b1fc068173cc8`.
- Rows: {"train": 92097, "early_stop": 11998, "calibration": 11998, "test": 28943, "test_recent": 32430}

## Influencer Intel: post-level forecast

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| M1_lgbm_raw | 1.084 | 0.330 | 0.268 | 74.4% | 3.07 | LightGBM quantiles, no conformal step |
| M2_lgbm_cqr | 1.084 | 0.330 | 0.268 | 81.3% | 3.62 | LightGBM quantiles + conformal ranges (the model the planner uses) |
| B1_recent_median | 1.174 | nan | 0.100 | 76.3% | 3.39 | baseline 1: the creator's recent typical (median) post |
| B1c_creator_spread | 1.174 | nan | 0.100 | 63.8% | 2.76 | baseline 1c: recent median with the creator's own spread |
| B1b_recent_mean | 1.179 | 0.150 | 0.208 | 75.8% | 3.39 | baseline 1b: the creator's recent average post |

Newest posts (labels scaled by growth curves, less reliable; n=32430):

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| M1_lgbm_raw | 1.114 | 0.320 | 0.248 | 74.2% | 3.13 | LightGBM quantiles, no conformal step |
| M2_lgbm_cqr | 1.114 | 0.320 | 0.248 | 80.9% | 3.71 | LightGBM quantiles + conformal ranges (the model the planner uses) |
| B1b_recent_mean | 1.194 | 0.172 | 0.212 | 75.4% | 3.39 | baseline 1b: the creator's recent average post |
| B1_recent_median | 1.196 | nan | 0.100 | 75.3% | 3.39 | baseline 1: the creator's recent typical (median) post |
| B1c_creator_spread | 1.196 | nan | 0.100 | 63.4% | 2.80 | baseline 1c: recent median with the creator's own spread |

### Baseline 2: LLM guess

All models scored on the 299 test posts the LLM answered:

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| M1_lgbm_raw | 1.001 | 0.295 | 0.233 | 78.6% | 3.10 | LightGBM quantiles, no conformal step |
| M2_lgbm_cqr | 1.001 | 0.295 | 0.233 | 84.6% | 3.70 | LightGBM quantiles + conformal ranges (the model the planner uses) |
| B2_llm | 1.040 | 0.118 | 0.200 | 67.2% | 2.52 | baseline 2: an LLM's guess from what a planner would see |
| B1_recent_median | 1.048 | nan | 0.100 | 82.6% | 3.39 | baseline 1: the creator's recent typical (median) post |
| B1c_creator_spread | 1.048 | nan | 0.100 | 70.6% | 2.69 | baseline 1c: recent median with the creator's own spread |
| B1b_recent_mean | 1.089 | 0.039 | 0.200 | 79.9% | 3.39 | baseline 1b: the creator's recent average post |

Paired difference in error (same posts; the 95% interval resamples whole creators):

| Comparison | MAE difference | 95% interval | Reading |
|---|---|---|---|
| M2_lgbm_cqr − B2_llm | -0.039 | -0.100 to +0.027 | no clear difference |
| M2_lgbm_cqr − B1_recent_median | -0.047 | -0.114 to +0.023 | no clear difference |

Negative means the model's error is lower. On typical error the model and an LLM can be close; the difference that matters for planning is the range: a plan built on ranges that hold less often than promised takes risk it does not show. The LLM's answers also cannot be reproduced exactly or traced to data, which is why the co-pilot never lets the language model produce numbers.

## Influencer Intel: creator-level forecast (the planner's input)

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| C1_lgbm_cqr | 0.700 | 0.266 | 0.306 | 83.0% | 2.38 | creator forecast: LightGBM quantiles + conformal ranges |
| C0_recent_median | 0.740 | nan | 0.100 | 76.6% | 2.08 | baseline: the creator keeps doing what they do |

| Creator size | n | C1 MAE | C0 MAE | C1 coverage |
|---|---|---|---|---|
| <10k views | 456 | 0.890 | 0.931 | 76.5% |
| 10k-100k | 892 | 0.667 | 0.702 | 85.2% |
| >100k | 613 | 0.607 | 0.654 | 84.7% |

Residual correlation of creators in the same niche and week (ICC): 0.019. The optimizer uses it so a plan cannot hide risk by stacking one niche.

## Trend Scout

| Horizon (weeks) | n | MAE | Error vs random walk | vs seasonal naive | Direction accuracy | 80% coverage |
|---|---|---|---|---|---|---|
| 1 | 416 | 0.075 | +3.2% | -21.4% | 54.8% | 79.1% |
| 2 | 400 | 0.096 | -1.6% | -24.8% | 55.0% | 78.2% |
| 3 | 384 | 0.110 | -4.5% | -24.6% | 56.0% | 76.6% |
| 4 | 368 | 0.119 | -4.2% | -24.6% | 55.4% | 76.1% |

Link from niche trend to creator views: Spearman 0.061 (n=320). Weak, so the planner uses trends only as a tie-breaker.

_Wikipedia interest is a public proxy for demand, not campaign results; the creator_lift_check shows how far it relates to creator views._

## Campaign Auditor

1506 creators reviewed: 1424 no notes, 80 minor note, 2 closer look advised.

Main content type per creator (content classification): tutorial_howto 413, vlog 196, comedy_sketch 152, gameplay 108, review 104, recipe 90.

Signals raised (creators): low engagement 20, high engagement 6, comment like ratio 24, views per sub 14, hit dependence 0, late view jumps 0, subscriber jumps 0.

### Content classification

A classifier on the multilingual e5 embeddings of title and tags (logistic regression, trained on rule labels and LLM gold labels; 381 creators held out, never trained on). Answers below confidence 0.2 stay “other”.

Held-out creators' videos with a content type: rules alone 61.7%, rules then model 94.4%.

Against gold labels on held-out creators (n=154; labels made by an LLM from title, tags and description; spot-check advised):

| Method | Accuracy | Macro F1 | Labelled (not other) |
|---|---|---|---|
| rules only | 50.6% | 0.510 | 64.9% |
| model only | 61.7% | 0.581 | 92.2% |
| rules then model (used) | 57.1% | 0.534 | 92.9% |

On rule-labelled videos of held-out creators the model agrees with the rule 80.6% of the time (macro F1 0.750): it learnt what the rules mean, not one channel's words.

Notes are reasons for a person to look closer before booking, never evidence of wrongdoing. There is no ground truth for unusual activity in public data, so this agent is reported by what it flags, not by accuracy.

## Planner backtest

15 campaigns from 5 start dates in the test period. same rate-card prices for every strategy; subscriber counts are as of collection (slightly favours most_followed); start windows are shorter than the 30-day outcome, so neighbouring campaigns share some posts and are not independent. “Hindsight pick” knows the real outcomes and picks greedily by views per rupee: a strong reference, not the true optimum, so the planner can beat it.

| Budget | Campaigns | Planner | Most followed | Most viewed | Random | Hindsight pick | Planner vs most followed | Share of hindsight |
|---|---|---|---|---|---|---|---|---|
| 5% | 5 | 66,900,576 | 35,078,716 | 51,882,665 | 31,713,510 | 143,024,805 | +90.7% | 46.8% |
| 10% | 5 | 81,479,767 | 69,720,487 | 61,922,625 | 61,186,986 | 198,642,719 | +16.9% | 41.0% |
| 25% | 5 | 210,345,807 | 160,751,292 | 179,600,429 | 149,602,775 | 316,271,937 | +30.9% | 66.5% |

_Only 15 campaigns: read as indicative, not significant. More collection days add campaigns._

### Mid-campaign reallocation backtest

300 replayed campaigns: median gain 10.26%, mean 55.52%, 74.7% improved, bad case (P10) -20.84%.

## Are the ranges honest?

- Post-to-post noise around a creator's level (s_post), estimated on **training** posts from 582959 same-window pairs: 0.965 (log scale; by format {"long": 0.926, "short": 0.999}). Config default was 0.7; the planner now uses the estimate.
- Single test posts inside their 80% range, by s_post: {"0.00": 0.636, "0.70": 0.736, "0.96": 0.79}. The s_post that would give exactly 80% on test is 1.05 (shown, not used).
- Shape of post noise for plan totals (23898 validation posts aged <= 120 days, each against the median of the creator's other posts in the same window): summed in views it adds ×5.883 on average; a normal curve with the same spread would add ×1.763. Training posts of all ages would add ×5.611: their views were read months after posting and scaled back to 30 days with an average growth curve, which cannot undo a late viral run, so they are not used for this.
- Post noise used for plan totals: **real post noise** (closest to 80% coverage on validation portfolios). Validation portfolios: real post noise 73.5%, normal post noise 91.5%, no post noise 67.0%.

Plan totals: 300 random portfolios of 20 real test creators (their real posts, up to 3 each):

| Simulation | 80% range held the real total | Real total below P10 | above P90 | Range width / P50 |
|---|---|---|---|---|
| real post noise (chosen on validation) | 64.7% | 35.0% | 0.3% | 3.03 |
| normal post noise | 90.7% | 6.3% | 3.0% | 1.38 |
| no post noise | 62.0% | 0.7% | 37.3% | 1.01 |
| posts independent (rho = 0) | 66.0% | 33.7% | 0.3% | 3.05 |

Misses are one-sided: the real total fell below the range 35.0% of the time against 0.3% on the other side. Most of it is the window starting 2026-11-19 (real total 0.479× the P50), so it reads as a period-wide shift that the forecast did not see coming, not a range that is too narrow. Widening every range would not fix it; more test windows will show whether it repeats.

Real total ÷ simulated P50 by start window (planner setting; 1.0 is on target): 2026-10-22 0.549, 2026-11-05 0.528, 2026-11-19 0.479.

Target is 80%. The planner's setting is too narrow: real totals fall outside more often than promised. The other rows show what each part of the simulation adds: without post noise the range of a plan total is narrower and misses more often.

## Leakage disclosure

Test posts are the latest 15% by publish date, after a 28-day embargo; every feature uses only the creator's posts published 28+ days earlier. Disclosed leak: views of history posts were read at collection time, not at the post's publish time (mitigated by the 28-day gap: by then most of a video's views have arrived). Labels are log views at 30 days: measured for videos aged 28-400 days ('matured') or scaled from younger videos (3-27 days, 'adjusted') with growth curves fitted on all collected data, including the test period; results are reported for both label sources.

- Features use only posts published 28+ days earlier; a test randomises every later outcome and checks the features do not move (`tests/test_features.py`).
- Subscriber counts are not model features (the API only gives today's count). The most-followed backtest strategy uses counts as of collection, which slightly favours it.
- Topic clusters are fitted on training posts only; trend features use pageviews up to the day before a post.
- The text model's predictions for training posts come from folds that never saw that creator.
- s_post comes from training posts; the creator model's ranges are calibrated on the validation split. The test split is used only to report.
- The LLM baseline sees post titles, so it may recognise famous channels; it is given the same information a planner would have, no more.
- Prices are an assumed rate card on usual views, the same for every strategy; real quotes replace it (`--quotes`).

## Example plan (₹1,000,000)

60 creators, 108 posts, total views P10/P50/P90 5,836,461, 8,191,126, 12,467,750, ₹122.1 per 1,000 views.

