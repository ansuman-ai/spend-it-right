# System design

## Principles

1. **Models decide, the LLM talks.** Every figure shown comes from a trained model, collected data or the manager. The LLM parses goals, asks questions and explains; a validator rejects any number in its output that is not backed by a tool result.
2. **A plan is an optimisation, not a list.** Creator choice and budget split come from a constrained portfolio optimiser over the models' predictive distributions.
3. **Uncertainty is first-class.** Predictions are ranges (P10/P50/P90), calibrated with conformal prediction and checked on later posts.
4. **Everything is reproducible.** One command rebuilds features, retrains models and regenerates the evaluation report.

## Architecture

```
Web app (Next.js)  goal box -> plan canvas -> conflict cards -> approve / export
        | SSE
FastAPI backend
  Orchestrator (LLM tool use)
    Brief parser          text -> CampaignBrief (structured)
    VOI clarifier         asks only if the answer would change the plan
    Numeric guardrail     every number must trace to a tool result
  Agents
    Trend Scout           topic growth forecast, peak risk at go-live date
    Influencer Intel      lift vs creator's usual posts, sponsored-post aware, calibrated range
    Campaign Auditor      engagement anomalies (trust), brand safety and fit
  Arbitration layer       explicit policy: trust haircut, hold, or pilot slot
  Portfolio optimiser     MILP over Monte Carlo samples, risk-adjusted, correlated by topic
  Plan store              versioned plans with diffs
Storage: SQLite (collection) -> Parquet/DuckDB (features) -> MLflow (experiments)
```

## Data pipeline (day 1)

| Step | Source | Cost | Output |
|---|---|---|---|
| discover | YouTube `search.list` (videos, regionCode=IN, last 365 days) | 100 units/call | `channel_candidates` |
| select | `channels.list` | 1 unit/50 | `channels` (balanced micro/mid/macro per niche) |
| ingest | `playlistItems.list` + `videos.list` | ~10 units/channel | `videos`, raw JSON |
| snapshot (every 6 h) | channel RSS feeds (free) + `videos.list` statistics | ~150 units/run | `video_snapshots`, `channel_snapshots` |
| wiki | Wikimedia pageviews REST API | free | `wiki_pageviews` |

Quota is charged before every request and tracked per Pacific day. Ingest leaves a reserve that only the snapshot job may use. All jobs are idempotent and resumable.

## Prediction target

`lift = log(views at a fixed age) - log(median views of the creator's previous 15 posts)`

Predicting lift rather than raw views makes the model about "this post vs this creator's usual", which is what the brief asks for and what makes rising creators visible. Features are built point-in-time: only information available before each post went live.

## Evaluation (the brief's four checks)

1. Time split: train on older posts, test on newer; leakage tests in CI.
2. Baselines: creator's recent median, and an LLM guessing from the same features.
3. Calibration: coverage of the 80 % range overall and per creator-size bucket, and for whole plans.
4. Plan backtest: our picks vs the most-followed creators at the same budget and simulated prices, with a price sensitivity analysis.
