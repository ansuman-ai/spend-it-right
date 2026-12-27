# Spend It Right

An AI-native co-pilot for planning creator campaigns, built for **EnCode (Udgam '27, E-Cell IIT Guwahati) x Live2.ai**.

**Live prototype:** https://spend-it-right-oook.onrender.com (free instance: the first load can take about a minute) · **Demo video (2 min):** [Google Drive](https://drive.google.com/file/d/1lk9kkKEYA7mmud-3bODAUK-b7i1Sofrg/view?usp=sharing) · **Report:** `make report && make paper` writes `reports/spend_it_right_report.pdf` from saved results.

A brand manager writes a goal and a budget in plain words ("We are launching a sunscreen for college students and we have ₹10 lakh"). The system works out which creators to back, how much to spend on each and what result to expect, explains why, and re-plans when the manager pushes back.

Three agents work behind one experience:

| Agent | Works out | Model |
|---|---|---|
| **Trend Scout** | which topics will grow in the coming weeks | time-series forecasting |
| **Influencer Intel** | how a creator's next (sponsored) post will do vs their usual posts, as a calibrated range | LightGBM quantile models + conformal (CQR) ranges, with a fine-tuned mDeBERTa title score as a feature; Bayesian update of early views mid-campaign |
| **Campaign Auditor** | whether a creator's numbers can be trusted and suit the brand | anomaly detection + content classification |

A portfolio optimizer turns their outputs into a budget plan. A language model handles understanding and conversation only; every number comes from the models, the data or the manager.

See [`docs/system_design.md`](docs/system_design.md) for the architecture and [`docs/data_card.md`](docs/data_card.md) for data sources and known limits.

## Status

| Day | Scope | State |
|---|---|---|
| 1 | Repo, data warehouse, YouTube ingestion, snapshots, Wikipedia trends | ✅ |
| 2 | Point-in-time features, leakage tests, embeddings, topic clustering | ✅ |
| 3–4 | Influencer Intel: quantile LightGBM, ranker, conformal ranges, baselines, growth-curve labels, creator forecast, mDeBERTa text model, SHAP explanations | ✅ |
| 5 | Trend Scout, Campaign Auditor, Bayesian mid-campaign reallocation | ✅ |
| 6 | Arbitration, risk-aware optimizer with niche copula, counterfactuals, plan backtest | ✅ |
| 7 | LLM co-pilot (Claude tool use, number guard, cost cap), FastAPI backend | ✅ |
| 8 | Web app: brief, plan with ranges, what-if curve, why-not, conflicts, audit notes, mid-campaign update, chat | ✅ |
| 9 | Range calibration (s_post from training posts, plan-total coverage), one evaluation report, demo bundle + Docker deploy | ✅ |
| 10 | PDF report, video | ✅ |

## Setup (Windows + WSL2 Ubuntu 24.04, NVIDIA GPU)

Everything runs inside WSL. Keep the repo in the Linux home folder (`~/`), not under `/mnt/c`.

```bash
cd ~/spend-it-right
uv venv --python 3.11 && source .venv/bin/activate
# CUDA build of PyTorch first (cu128+ is required for RTX 50-series / Blackwell)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[dev]"
cp .env.example .env   # then put your YOUTUBE_API_KEY in .env
make test
```

## Day 1: collect data

```bash
make init        # creates data/warehouse.sqlite and the anonymisation salt
make discover    # 80 searches = ~8,000 quota units: candidate creators in 16 niches
make select      # channel details + balanced micro/mid/macro selection (~50 units)
make ingest      # latest 250 videos per channel, 10 units each; stops before the daily cap
make wiki        # Wikipedia daily pageviews for trend topics (no quota)
make status
```

YouTube allows 10,000 units a day, reset at midnight Pacific (13:30 IST). `make ingest` is resumable: run it once a day until `status` shows every selected channel ingested (about 3–4 days for ~2,400 channels). Data collected so far is usable for modelling from day 2.

## Day 2: build the dataset

```bash
make features    # point-in-time features, labels, time split -> data/features/ (+ report)
make embed       # GPU: multilingual title embeddings (re-run after more ingest; incremental)
make topics      # topic clusters fitted on the training split
```

Re-run `make features` whenever ingestion has added data. Details and the leakage policy:
[`docs/features.md`](docs/features.md).

## Day 3: Influencer Intel v1

```bash
make train          # quantile LightGBM (P10/P50/P90) + LambdaRank + conformal ranges
make evaluate       # model vs baselines on the test split -> data/models/intel_v1/evaluation.md
make llm-estimate   # free: what the LLM baseline would cost
make llm-baseline   # paid Claude API call, stops at max_usd (configs/intel.yaml)
make evaluate       # again, to add the LLM to the comparison
```

The co-pilot can use Gemini as a backup when the Claude API cannot answer: set `GEMINI_API_KEY` too (optional; answers are labelled). The LLM baseline needs a Claude API key: `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`.
Method and metrics: [`docs/intel.md`](docs/intel.md).

## Day 4: better labels, creator forecast, text model, explanations

```bash
make features       # labels now on a "views at 30 days" footing (growth curves)
make text-smoke     # 2-minute GPU check of the mDeBERTa pipeline
make text-model     # fine-tuned mDeBERTa, out-of-fold by creator (hours on full data)
make train          # post-level model, now also uses the text model's prediction
make train-creator  # creator-level 30-day forecast (what the plan buys)
make evaluate
```

`make text-quick` runs a CPU TF-IDF text model in seconds with the same rules.
Details: [`docs/intel.md`](docs/intel.md), growth curves in [`docs/features.md`](docs/features.md).

### Snapshots every 6 hours

Snapshots record how views grow with video age. They need the laptop on, plugged in and not asleep. Register the scheduled task once, from **PowerShell in Windows**:

```powershell
powershell -ExecutionPolicy Bypass -File \\wsl$\Ubuntu-24.04\home\<user>\spend-it-right\scripts\register_snapshot_task.ps1
```

Logs go to `data/logs/`. 800 units a day are reserved for this job, so bulk ingest never starves it.

## Day 5: Trend Scout, Campaign Auditor, mid-campaign reallocation

```bash
make day5   # = make trend audit realloc-backtest (CPU, under a minute)
```

| Command | What it does | Output |
|---|---|---|
| `make trend` | Forecasts each niche's Wikipedia interest 1–4 weeks ahead with an 80% range, tested against a random walk and last year's pattern | `data/models/trend_v1/` |
| `make audit` | Gives each creator review notes (engagement against similar channels, views per subscriber, late view jumps, subscriber jumps) and a content profile | `data/models/audit_v1/creator_audit.parquet` |
| `make realloc-backtest` | Replays campaigns on test-period posts: updates each creator from the first post, moves the unspent budget, and scores the result on the creators' real later posts | `data/models/realloc_v1/backtest.json` |

The auditor's notes are reasons to look closer before booking, never claims of fraud. Details are in [docs/day5.md](docs/day5.md).

## Day 6: arbitration, optimizer, counterfactuals, plan backtest

```bash
make day6   # = train-creator (saves test predictions) + plan + plan-backtest
```

`make plan` builds a ₹10L plan. It also shows what changes at ₹6L, the views at ¼× to 2× the budget, and how stable the plan is if prices are off by ±20%. Options:

```bash
python -m sir.cli plan --budget 1000000 --niches beauty_skincare,fashion --format short --risk 0.5 --why-not cr_ab12cd34ef56
```

The full answer is saved to `data/models/plans/last_plan.json`. Prices come from an **assumed rate card** (`configs/plan.yaml`), because real creator quotes are not public. Pass `--quotes quotes.csv` (with `creator,cost` columns) to use real prices. Details are in [docs/day6.md](docs/day6.md).

## Day 7: the co-pilot

Claude chooses which tool to call and explains the result. **Every number comes from a tool.**

- **Number guard:** the answer is checked, and any number that is not in a tool result or the user's message gets one correction round, then a visible warning.
- **Cost cap:** spending is capped per conversation, from real token usage. The default is $1 (`configs/plan.yaml`).

```bash
pip install -e ".[app]"       # once: fastapi, uvicorn, anthropic
make chat Q="Plan Rs 10 lakh for a skincare launch, mostly Shorts"
python -m sir.cli chat "Plan Rs 10 lakh for skincare" "Why not cr_0123abcd4567?" "Cut the budget to Rs 6 lakh"
make api                      # http://localhost:8000/docs
```

| Tool | Answers |
|---|---|
| `make_plan` | a budget plan with ranges, conflicts and assumptions |
| `why_not` | why a creator is out, and the price or views that would get them in |
| `change_budget` | what changes at a new budget |
| `budget_curve`, `price_sensitivity` | where extra money stops paying, and how stable the plan is |
| `creator_details`, `trend_outlook` | one creator's numbers and audit notes; the niche outlook |
| `mid_campaign_update` | Bayesian reallocation from early view counts |

Each question costs a few cents (Claude Opus 5.6 at $4/$20 per million tokens). All tests use a fake client, so they cost nothing. Details are in [docs/day7.md](docs/day7.md).

## Day 8: the web app

```bash
make api        # then open http://localhost:8000
```

The app is a single page served by the API, with no build step:
- **Brief:** budget, niches, format and risk, written as one sentence; example briefs on the first screen
- **Live trace:** while the planner works, the screen shows its real steps with a timer (the brief, the three agents' verdicts, futures simulated, posts bought so far, swaps, the second opinion on creators left out), then folds them into one line ("Planned in 2.2 s · 7 steps") that opens again. The budget curve, what-ifs, why-not, the live-campaign update and the co-pilot narrate their steps the same way
- **Plan:** expected views with the 80% range, spend, cost per 1,000 views, creators and niches
- **Creator map:** every creator by price and expected views per post; the plan in front (sized by posts bought), the rest behind; the legend chips filter, "Fit" zooms to the plan, hover snaps to the nearest creator, and a click asks "why (not)?". A dashed line marks the plan's typical ₹ per 1,000 views, with the comparison against creators left out underneath
- **Agent council:** what each agent said, what the auditor held back, and how every disagreement was settled
- **What if:** a budget curve with an 80% band, re-planning at another budget, and price sensitivity
- **Why (not):** any creator, from the list, the map or suggested first questions
- **Live campaign:** early view counts update the plan; budget moves only if the new plan wins most simulations
- **Chat** with the co-pilot. Each answer shows the tool calls it made and a check that every number traces to a tool

Everything except chat works without a language-model key. Chat uses Claude, with Gemini as an optional backup (`GEMINI_API_KEY`; such answers are labelled). The app supports light and dark mode and phones.

Speed: a new brief takes about 2 s on a laptop and 10–20 s on the free host (0.15 CPU); the default brief, its budget curve and price check are computed at start-up, and a repeated brief is answered from a cache. The optimizer's speed-ups (branch-and-bound with an exact bound, shared scenarios) return the same plans as before; tests check this.

![The plan for ₹10 lakh on the demo data: headline, creator map and agent council](docs/images/app_plan.jpg)

![The live trace while a new brief is planned](docs/images/app_trace.jpg)

## Day 9: honest ranges, the report, the live prototype

```bash
make content-estimate && make content-gold   # optional, paid (capped $1): gold labels
make day9          # content + plan-calibrate + plan-backtest + report + export-demo
```

- `make content` trains the Auditor's content classifier on the GPU-made title embeddings
  and tests it on creators it never saw.

- `make plan-calibrate` measures one post's spread around its creator (s_post) on **training**
  posts only, then checks on test posts how often single posts and whole plan totals land in
  their 80% ranges. The planner uses the measured s_post.
- `make report` writes `reports/eval_report.md`: every model against both baselines (the
  creator's recent average and the LLM guess), backtests, range coverage and the leakage
  disclosure. It is built from saved results only.
- `make paper` turns `reports/eval_report.json` into the PDF report (up to 5 pages: data,
  models, the four checks, limits). Every number is read from saved results, so rebuild and
  re-run it rather than editing figures. Without Python Playwright it writes the HTML; print
  it to PDF from a browser.
- `make export-demo` writes a pseudonymised bundle for the hosted demo. The `Dockerfile`
  serves the app from it, with a total chat-spend cap and an optional password. Deploy steps
  are in [docs/day9.md](docs/day9.md).

## Data and privacy

- Only public data from official APIs and feeds (YouTube Data API v3, YouTube channel RSS feeds, Wikimedia pageviews API).
- Creators are referred to by salted pseudonyms (`cr_…`) everywhere outside the local warehouse. Raw data, the salt and `.env` are git-ignored.
- No creator is contacted. Unusual numbers are flagged for checking, never presented as an accusation.

## Repository layout

```
configs/            niches & queries, trend topics
src/sir/
  youtube/          quota-aware API client, quota tracker, parsers
  ingest/           discovery & selection, video ingest, RSS, snapshots, Wikipedia
  features/         point-in-time history, text, trend features; labels; splits; embeddings
  intel/            Influencer Intel: LightGBM quantiles, ranker, conformal ranges, baselines, eval
  cli.py            `python -m sir.cli <command>`
scripts/            snapshot runner + Windows scheduled task
tests/              unit and end-to-end tests against a fake API
docs/               system design, data card
```
