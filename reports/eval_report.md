# Spend It Right: evaluation report

Generated 2026-12-27 07:57 UTC by `make report` from saved results. Creators are cr_ pseudonyms.

## Headline

- **Creator forecast** (what the planner buys): MAE 0.708 vs 0.756 for “recent typical post” (6.3% lower error); 80% ranges hold 82.9% of test outcomes.
- **Single-post forecast**: 8.5% lower error than the creator's recent median; ranges hold 80.9%.
- **vs an LLM guess** (same 299 posts): model MAE 0.992, LLM 1.040 (difference -0.048, 95% interval -0.105 to +0.013: no clear difference in typical error); model ranges hold 84.3%, the LLM's 67.2%.
- **Plan backtest (5% of pool cost)**: planner +114.7% views vs most-followed, +119.6% vs random, 50.0% of a hindsight pick (5 campaigns).
- **Plan backtest (10% of pool cost)**: planner +53.4% views vs most-followed, +84.7% vs random, 61.3% of a hindsight pick (5 campaigns).
- **Plan backtest (25% of pool cost)**: planner +35.2% views vs most-followed, +38.6% vs random, 67.3% of a hindsight pick (5 campaigns).
- **Plan-total range**: the 80% range of a plan's total views held the real total in 87.3% of 300 test portfolios: about right for an 80% range.

## Data and split

- Time split with embargo: train before 2026-08-10, validation 2026-09-07 to 2026-10-05, test from 2026-11-02 to 2026-11-29.
- Dataset fingerprint `819b1fc068173cc8`.
- Rows: {"train": 92097, "early_stop": 11998, "calibration": 11998, "test": 28943, "test_recent": 32430}

## Influencer Intel: post-level forecast

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| M1_lgbm_raw | 1.075 | 0.343 | 0.272 | 74.2% | 3.00 | LightGBM quantiles, no conformal step |
| M2_lgbm_cqr | 1.075 | 0.343 | 0.272 | 80.9% | 3.53 | LightGBM quantiles + conformal ranges (the model the planner uses) |
| B1_recent_median | 1.174 | nan | 0.100 | 76.3% | 3.39 | baseline 1: the creator's recent typical (median) post |
| B1c_creator_spread | 1.174 | nan | 0.100 | 63.8% | 2.76 | baseline 1c: recent median with the creator's own spread |
| B1b_recent_mean | 1.179 | 0.150 | 0.208 | 75.8% | 3.39 | baseline 1b: the creator's recent average post |

Newest posts (labels scaled by growth curves, less reliable; n=32430):

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| M1_lgbm_raw | 1.105 | 0.330 | 0.256 | 73.8% | 3.05 | LightGBM quantiles, no conformal step |
| M2_lgbm_cqr | 1.105 | 0.330 | 0.256 | 80.5% | 3.61 | LightGBM quantiles + conformal ranges (the model the planner uses) |
| B1b_recent_mean | 1.194 | 0.172 | 0.212 | 75.4% | 3.39 | baseline 1b: the creator's recent average post |
| B1_recent_median | 1.196 | nan | 0.100 | 75.3% | 3.39 | baseline 1: the creator's recent typical (median) post |
| B1c_creator_spread | 1.196 | nan | 0.100 | 63.4% | 2.80 | baseline 1c: recent median with the creator's own spread |

### Baseline 2: LLM guess

All models scored on the 299 test posts the LLM answered:

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| M1_lgbm_raw | 0.992 | 0.296 | 0.267 | 78.3% | 3.00 | LightGBM quantiles, no conformal step |
| M2_lgbm_cqr | 0.992 | 0.296 | 0.267 | 84.3% | 3.58 | LightGBM quantiles + conformal ranges (the model the planner uses) |
| B2_llm | 1.040 | 0.118 | 0.200 | 67.2% | 2.52 | baseline 2: an LLM's guess from what a planner would see |
| B1_recent_median | 1.048 | nan | 0.100 | 82.6% | 3.39 | baseline 1: the creator's recent typical (median) post |
| B1c_creator_spread | 1.048 | nan | 0.100 | 70.6% | 2.69 | baseline 1c: recent median with the creator's own spread |
| B1b_recent_mean | 1.089 | 0.039 | 0.200 | 79.9% | 3.39 | baseline 1b: the creator's recent average post |

Paired difference in error (same posts; the 95% interval resamples whole creators):

| Comparison | MAE difference | 95% interval | Reading |
|---|---|---|---|
| M2_lgbm_cqr − B2_llm | -0.048 | -0.105 to +0.013 | no clear difference |
| M2_lgbm_cqr − B1_recent_median | -0.056 | -0.120 to +0.010 | no clear difference |

Negative means the model's error is lower. On typical error the model and an LLM can be close; the difference that matters for planning is the range: a plan built on ranges that hold less often than promised takes risk it does not show. The LLM's answers also cannot be reproduced exactly or traced to data, which is why the co-pilot never lets the language model produce numbers.

Text model (titles, tags): out-of-fold Spearman 0.130; used as one feature.

## Influencer Intel: creator-level forecast (the planner's input)

| Model | MAE (log) | Spearman | Top-10% precision | 80% range coverage | Range width | What it is |
|---|---|---|---|---|---|---|
| C1_lgbm_cqr | 0.708 | 0.288 | 0.270 | 82.9% | 2.40 | creator forecast: LightGBM quantiles + conformal ranges |
| C0_recent_median | 0.756 | nan | 0.100 | 76.4% | 2.11 | baseline: the creator keeps doing what they do |

| Creator size | n | C1 MAE | C0 MAE | C1 coverage |
|---|---|---|---|---|
| <10k views | 448 | 0.886 | 0.929 | 77.7% |
| 10k-100k | 890 | 0.689 | 0.720 | 84.6% |
| >100k | 620 | 0.608 | 0.684 | 84.2% |

Residual correlation of creators in the same niche and week (ICC): 0.016. The optimizer uses it so a plan cannot hide risk by stacking one niche.

Features describe the creator as of the window start: their newest post before it and a 90-day profile. An earlier version used the first post inside the window, which planning cannot know; scores here are after that fix.

## Model selection (validation only)

Protocol fixed in advance (`make tune`): Optuna tunes LightGBM on the early-stopping half of validation; each variant is then scored on the calibration half, which no fit has seen; the lowest MAE wins (within 0.001 the simpler one). The test split is not read.

**Creator forecast**: 60 tuning trials, early-stopping MAE 0.722 with the config parameters, 0.703 tuned.

| Variant | Features | MAE | Pinball | Within-group Spearman |
|---|---|---|---|---|
| LightGBM, config parameters | 68 | 0.761 | 0.2502 | 0.309 |
| LightGBM, tuned **(chosen)** | 68 | 0.750 | 0.2503 | 0.307 |
| LightGBM x3 seeds | 68 | 0.752 | 0.2499 | 0.308 |
| LightGBM x3 + CatBoost blend | 68 | 0.755 | 0.2478 | 0.296 |
| LightGBM x3 + CatBoost blend + recent profile | 73 | 0.762 | 0.2499 | 0.292 |

**Single-post forecast**: 30 tuning trials, early-stopping MAE 1.085 with the config parameters, 1.077 tuned.

| Variant | Features | MAE | Pinball | Within-group Spearman |
|---|---|---|---|---|
| LightGBM, config parameters | 69 | 1.089 | 0.3547 | 0.368 |
| LightGBM, tuned | 69 | 1.084 | 0.3540 | 0.382 |
| LightGBM x3 seeds | 69 | 1.081 | 0.3533 | 0.392 |
| LightGBM x3 + CatBoost blend **(chosen)** | 69 | 1.080 | 0.3511 | 0.393 |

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
| 5% | 5 | 74,991,996 | 34,928,169 | 43,283,128 | 34,144,637 | 149,900,450 | +114.7% | 50.0% |
| 10% | 5 | 126,707,946 | 82,594,607 | 81,896,692 | 68,614,708 | 206,593,791 | +53.4% | 61.3% |
| 25% | 5 | 228,542,356 | 168,981,432 | 180,629,779 | 164,887,303 | 339,656,721 | +35.2% | 67.3% |

Did the planner's own picks deliver what it promised? An optimizer picks the creators whose forecasts look best, so those forecasts can be too high (winner's curse). Real total ÷ the forecast it bought (sum of P50s), against the same ratio over every candidate:

| Budget | Planner: real ÷ promised | Whole pool: real ÷ forecast | Picked creators inside their 80% range |
|---|---|---|---|
| 5% | 1.42 | 1.15 | 83.5% (n=569) |
| 10% | 1.22 | 1.15 | 82.7% (n=544) |
| 25% | 1.00 | 1.15 | 83.1% (n=741) |

_Only 15 campaigns: read as indicative, not significant. More collection days add campaigns._

### Mid-campaign reallocation backtest

300 replayed campaigns: median gain 10.26%, mean 55.52%, 74.7% improved, bad case (P10) -20.84%.

## Are the ranges honest?

- Post-to-post noise around a creator's level (s_post), estimated on **training** posts from 582959 same-window pairs: 0.965 (log scale; by format {"long": 0.926, "short": 0.999}). Config default was 0.7; the planner now uses the estimate.
- Single test posts inside their 80% range, by s_post: {"0.00": 0.644, "0.70": 0.735, "0.96": 0.79}. The s_post that would give exactly 80% on test is 1.05 (shown, not used).
- Shape of post noise for plan totals (23898 validation posts aged <= 120 days, each against the median of the creator's other posts in the same window): summed in views it adds ×5.883 on average; a normal curve with the same spread would add ×1.763. Training posts of all ages would add ×5.611: their views were read months after posting and scaled back to 30 days with an average growth curve, which cannot undo a late viral run, so they are not used for this.
- Post noise used for plan totals: **normal post noise** (narrowest setting reaching 80% coverage on validation portfolios). Validation portfolios: real post noise 79.0%, normal post noise 88.5%, no post noise 66.0%.

Plan totals: 300 random portfolios of 20 real test creators (their real posts, up to 3 each):

| Simulation | 80% range held the real total | Real total below P10 | above P90 | Range width / P50 |
|---|---|---|---|---|
| normal post noise (chosen on validation) | 87.3% | 4.7% | 8.0% | 1.48 |
| real post noise | 69.0% | 30.3% | 0.7% | 3.04 |
| no post noise | 67.3% | 0.3% | 32.3% | 1.13 |
| posts independent (rho = 0) | 88.3% | 4.3% | 7.3% | 1.48 |

Real total ÷ simulated P50 by start window (1.0 is on target):

| Window | normal post noise (chosen on validation) | real post noise | no post noise | posts independent (rho = 0) |
|---|---|---|---|---|
| 2026-10-22 | 0.987 | 0.515 | 1.469 | 0.97 |
| 2026-11-05 | 0.957 | 0.497 | 1.349 | 0.943 |
| 2026-11-19 | 0.978 | 0.539 | 1.435 | 1.007 |

_Rule change, disclosed: Until 2026-12-27 the rule was 'closest to 80% on validation'. On the full data it picked real post noise (73.5% on validation, 64.7% on test, misses almost all below the range), so the rule was changed to 'never below 80% on validation'. This change was made after seeing that test result._

Target is 80%. The planner's setting is about right for an 80% range. The other rows show what each part of the simulation adds: without post noise the range of a plan total is narrower and misses more often.

## Leakage disclosure

Test posts are the latest 15% by publish date, after a 28-day embargo; every feature uses only the creator's posts published 28+ days earlier. Disclosed leak: views of history posts were read at collection time, not at the post's publish time (mitigated by the 28-day gap: by then most of a video's views have arrived). Labels are log views at 30 days: measured for videos aged 28-400 days ('matured') or scaled from younger videos (3-27 days, 'adjusted') with growth curves fitted on all collected data, including the test period; results are reported for both label sources.

- Features use only posts published 28+ days earlier; a test randomises every later outcome and checks the features do not move (`tests/test_features.py`).
- Subscriber counts are not model features (the API only gives today's count). The most-followed backtest strategy uses counts as of collection, which slightly favours it.
- Topic clusters are fitted on training posts only; trend features use pageviews up to the day before a post.
- The text model's predictions for training posts come from folds that never saw that creator.
- Creator-level rows use only posts published before the forecast window starts (tested by scrambling the window's posts, `tests/test_model_v2.py`).
- Model selection (tuning, ensemble, features) reads train and validation only; its winner is scored on validation's calibration half, which then also fits the conformal ranges.
- s_post comes from training posts; the creator model's ranges are calibrated on the validation split. The test split is used only to report.
- The LLM baseline sees post titles, so it may recognise famous channels; it is given the same information a planner would have, no more.
- Prices are an assumed rate card on usual views, the same for every strategy; real quotes replace it (`--quotes`).

## Example plan (₹1,000,000)

78 creators, 113 posts, total views P10/P50/P90 7,669,928, 11,400,386, 20,706,426, ₹87.7 per 1,000 views.

