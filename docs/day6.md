# Day 6: arbitration, optimizer, counterfactuals, plan backtest

All numbers come from code. The Day 7 co-pilot calls `sir.plan.service.Planner` methods as tools and only explains their output.

## Candidates (`plan/candidates.py`)

Each creator gets one row. The creator forecast (`CreatorModel`) is applied to the features of the creator's newest post, which gives P10/P50/P90 of log 30-day views per post. Cold-start creators get their niche's range.

**Price:** the rate card is cost per 1,000 of the creator's **usual views** (recent typical views, which is how the market sees them, not our forecast) (long ₹900, Shorts ₹300) with a minimum of ₹3,000. **This is an assumption**, it is stated in every plan, and `--quotes` replaces it with real prices.

## Arbitration (`plan/arbitration.py`)

| Situation | Rule | Why |
|---|---|---|
| Auditor: "closer look advised" | excluded unless the brief allows it | the forecast assumes the counts are genuine |
| Auditor: "minor note" | kept; forecast −10%, range +25% | the optimizer prefers clean alternatives |
| Trend Scout disagrees with Influencer Intel | trend weight = `max_weight × (link − 0.10) / 0.90`, where link = measured Spearman between trend and creator lift | real run: link 0.06, so weight 0. The conflict is reported and the forecast wins |
| Cold start | range +30% | no history of its own |
| Brief: niche or format | excluded | |
| Mostly made-for-kids content | excluded by default | ads are restricted on kids content |
| No post in 60 days | excluded | inactive |

Every decision is stored per creator, with the agents involved, what each said, the resolution and the reason.

## Optimizer (`plan/optimizer.py`)

- **Scenarios:** 2,000 Monte Carlo draws.
  - Creator level: `c = m + τ·(√ρ·G_niche + √(1−ρ)·E)`. This is a **Gaussian copula**: G is a shock shared by every creator in a niche, and ρ is the creator model's measured residual ICC within niche-week.
  - Each post: `c + e`, with `e ~ N(0, 0.7²)`.
  - The k-th post by the same creator is worth `0.85^(k−1)`, because it reaches a partly overlapping audience.
- **Objective:** `(1−risk)·mean(total) + risk·mean(worst 20% of totals)`. `risk = 0` maximises expected views and `risk = 1` protects the bad case. Spreading across niches lowers the bad case, so the copula is what rewards diversification.
- **Constraints:** budget, at most 3 posts per creator, and at most 20% of the budget per creator.
- **Search:** greedy by objective gain per rupee, then swap passes. All counterfactuals reuse the same scenarios (common random numbers), so differences between plans are exact, not simulation noise.

## Counterfactuals (`plan/counterfactual.py`)

- **`why_not(creator)`** gives one of these answers:
  - not a candidate
  - excluded by a named rule
  - a post costs more than the per-creator cap
  - eligible, but the plan is better without it. The answer shows the objective and views change if the creator is forced in, which posts would be dropped, and the **break-even price or views** that would get the creator in.
  - if forcing the creator in improves the plan, the answer says so and returns the better plan.
- **`change_budget(new)`**: re-plans at the new budget and lists each creator whose number of posts changes, with the views change against the budget change.
- **`budget_curve`**: views at ¼× to 2× the budget, and the extra views each extra ₹1,000 buys.
- **`price_sensitivity`**: re-plans with prices ±20% and with random per-creator price errors, and reports how many creators stay the same.

## Plan backtest (`plan/backtest.py`)

- **Campaigns:** each 14-day start window in the test period is one campaign. Candidates are creators with a creator-forecast test window starting then, and each can get one post.
- **Prices:** the rate card applied to each creator's baseline (known at the start). Every strategy pays the same prices.
- **Budgets:** 10% and 25% of the cost of buying every candidate.
- **Strategies:**
  - planner
  - most-followed (subscribers)
  - most-viewed (recent typical views)
  - random (average of 50 orders)
  - oracle (knows the real outcome)
- **Outcome:** the real views of each chosen creator's posts in the window.
- **Caveat:** subscriber counts are as of collection, which slightly favours most-followed.
