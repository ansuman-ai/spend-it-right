# Day 9: are the ranges honest, one report, and a live prototype

## 1. Plan-range calibration (`make plan-calibrate`)

The optimizer simulates each post as the creator's level (from the creator forecast) plus a
niche-shared shock (rho, from the creator model's residual correlation) plus one post's own
noise, **s_post**. Until now s_post was a config guess (0.7). Day 9 measures it.

| Step | Data | What it gives |
|---|---|---|
| Estimate s_post | **training** posts only: pairs of posts by the same creator in the same 30-day window | the difference of two posts has variance 2·s_post²; a robust scale (MAD) keeps viral outliers from dominating |
| Single-post check | test posts, each joined to the latest creator forecast made before it | share of posts inside their 80% range, for s_post = 0, the config value and the estimate |
| Plan-total check | random portfolios of 20 real test creators per 14-day window, their real posts (up to 3) summed | share of real totals inside the simulated 80% range: with the planner's settings, with rho = 0, and with s_post = 0 |

Nothing is tuned on the test split. The s_post that would hit exactly 80% on test is printed
for transparency and not used. When `models/plans/calibration.json` exists, the Planner uses
the training estimate (the co-pilot's evidence says `s_post_source: training posts`).

## 2. One evaluation report (`make report`)

`reports/eval_report.md` (+ `.json`) is assembled from saved results only; it never trains or
calls an API:

- headline numbers;
- split dates and dataset fingerprint;
- post-level and creator-level tables with both required baselines: the creator's recent
  typical / average post, and the LLM guess (once `make llm-baseline` and `make evaluate`
  have run);
- Trend Scout against random walk and seasonal naive;
- Auditor counts (with the note that there is no ground truth for unusual activity);
- the plan backtest against most-followed, most-viewed, random and a hindsight pick, and the
  mid-campaign reallocation backtest;
- range honesty (section 1);
- the full leakage disclosure.

Sections whose inputs are missing name the make target that produces them.

## 3. Content classification (Campaign Auditor)

Title keywords alone left 101 of 125 creators as "other". `make content` trains a classifier:

| Part | What |
|---|---|
| Input | the multilingual e5 embeddings of title and tags (GPU, `make embed`), plus format and YouTube category |
| Weak labels | high-precision rules on title, then tags (17 types: tutorial, review, recipe, unboxing/haul, comparison, vlog, gameplay, podcast/interview, explainer, comedy, music/dance, reaction, listicle, news, challenge, motivation, shopping deals); YouTube category for Gaming, Music, Comedy, News |
| Gold labels (optional, paid) | `make content-estimate` (free) then `make content-gold`: an LLM labels a fixed sample of 600 videos, capped at $1. Adds the "other" class and the honest test |
| Model | logistic regression, class-balanced; answers below the confidence that reaches 80% precision on validation stay "other" |
| Test | 25% of creators held out (never trained on); rules vs model vs rules-then-model on gold labels; coverage |
| Used label | the rule when one fires (transparent), else the model when confident, else "other" |

The Auditor then uses these labels for each creator's content mix and main type.

The planner backtest now starts a campaign every 7 days (was 14), at 5%, 10% and 25% of pool
cost. Neighbouring campaigns share some posts, and the report says so.

## 4. Live prototype

The deployed app cannot ship the raw data (privacy, and size). `make export-demo` writes
`deploy/bundle/`: the planner's candidates with **cr_ pseudonyms only**. The real channel ID
and subscriber counts are dropped. The bundle also holds the calibrated settings (rho,
s_post, rate card). The app loads it when `SIR_BUNDLE` is set, and a test checks that it gives
the same plan as the full planner.

The `Dockerfile` installs only what serving needs: FastAPI, pandas, NumPy and the Anthropic
SDK. It does not need LightGBM or torch, and the image is about 460 MB. Settings:

| Variable | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | chat; set it as a **secret** on the host, never in the repo |
| `GEMINI_API_KEY` | optional backup for chat: used only when the Claude API cannot answer (credit, rate limit, overload); same tools and number check, and the answer is labelled "answered by Gemini (backup)". Secret, like the Claude key. `GEMINI_MODEL` overrides the model (default `gemini-2.5-flash`) |
| `SIR_MAX_USD_TOTAL` | total chat spend for all visitors (default 2 in the image); after that chat says so and everything else keeps working |
| `SIR_DEMO_PASSWORD` | optional shared password (browser login box); `/health` stays open |

Each conversation also keeps its own $1 cap from `configs/plan.yaml`.

### Deploy on Render (free, from the private GitHub repo)

1. On the laptop: `make export-demo`, check `deploy/bundle/meta.json`, then commit the bundle:
   `git add deploy/bundle && git commit -m "Demo bundle" && git push`.
2. render.com → New → Web Service → connect GitHub → pick `spend-it-right`. Render detects
   the Dockerfile.
3. Instance type Free. Environment: add `ANTHROPIC_API_KEY` (secret), optionally
   `GEMINI_API_KEY` (backup), `SIR_DEMO_PASSWORD` and `SIR_MAX_USD_TOTAL`.
4. Deploy. Render sets `PORT` itself. Health check path: `/health`.

The free instance sleeps after inactivity, and the first visit then takes about a minute.
Open the link once before a demo.

### Or Hugging Face Spaces (Docker)

Create a Space of type Docker (it can be private), push this repo to it with the bundle
committed, and add `ANTHROPIC_API_KEY` under Settings → Secrets. The image already listens on
port 7860, the Spaces default.
