PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: setup test lint init discover select ingest snapshot wiki status day1

setup:            ## install the project (torch is installed separately, see README)
	uv pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests

init:
	$(PY) -m sir.cli init

discover:         ## ~8,000 units: one page for each of the 80 niche queries
	$(PY) -m sir.cli discover --max-calls 80

select:
	$(PY) -m sir.cli select

ingest:           ## resumable; run once a day until every selected channel is done
	$(PY) -m sir.cli ingest --max-videos 250

snapshot:
	$(PY) -m sir.cli snapshot

wiki:
	$(PY) -m sir.cli wiki --start 2022-01-01

status:
	$(PY) -m sir.cli status

day1: init discover select ingest wiki status

# ---- day 2: dataset ----
.PHONY: features embed topics day2
features:         ## point-in-time features, labels, time split -> data/features/
	$(PY) -m sir.cli features

embed:            ## GPU: multilingual-e5 title embeddings (incremental)
	$(PY) -m sir.cli embed

topics:
	$(PY) -m sir.cli topics

day2: features embed topics

# ---- day 3: Influencer Intel ----
.PHONY: train llm-estimate llm-baseline evaluate day3
train:            ## quantile LightGBM (P10/P50/P90) + LambdaRank + conformal ranges
	$(PY) -m sir.cli train

llm-estimate:     ## free: prints how much the LLM baseline would cost
	$(PY) -m sir.cli llm-baseline --dry-run

llm-baseline:     ## paid (Claude API), stops at max_usd in configs/intel.yaml
	$(PY) -m sir.cli llm-baseline

evaluate:
	$(PY) -m sir.cli evaluate

day3: train evaluate

# ---- day 4: growth-curve labels, creator forecast, text model, explanations ----
.PHONY: text-smoke text-quick text-model train-creator tune tune-quick retrain day4
text-smoke:       ## 2-minute GPU check of the mDeBERTa pipeline on 2,000 posts
	$(PY) -m sir.cli text-model --max-train-rows 2000 --epochs 1

text-quick:       ## CPU, seconds: TF-IDF text model (same out-of-fold rules)
	$(PY) -m sir.cli text-model --learner tfidf

text-model:       ## GPU, hours on full data: fine-tuned mDeBERTa, out-of-fold by creator
	$(PY) -m sir.cli text-model

tune:             ## model selection on validation only (Optuna + seeds + CatBoost); hours
	$(PY) -m sir.cli select-model --target both

retrain:          ## after `make tune` on unchanged data: models, plans, report, PDF, bundle
	$(MAKE) train train-creator evaluate plan-calibrate plan plan-backtest report paper export-demo

tune-quick:       ## same protocol, few trials (minutes): a smoke run
	$(PY) -m sir.cli select-model --target both --trials 5

train-creator:    ## creator-level 30-day forecast
	$(PY) -m sir.cli train-creator

day4: features text-model train train-creator evaluate

trend:            ## Trend Scout: weekly niche interest forecasts (CPU, seconds)
	$(PY) -m sir.cli trend

audit:            ## Campaign Auditor: review notes + content profiles per creator
	$(PY) -m sir.cli audit

realloc-backtest: ## replay mid-campaign Bayesian reallocation on test-period posts
	$(PY) -m sir.cli realloc-backtest

.PHONY: trend audit realloc-backtest day5
day5: trend audit realloc-backtest

plan:             ## Rs 10L plan + why-not + cut-to-6L + budget curve + price sensitivity
	$(PY) -m sir.cli plan --budget 1000000 --budget-to 600000 --curve --sensitivity

plan-backtest:    ## planner vs most-followed / most-viewed / random on the test period
	$(PY) -m sir.cli plan-backtest

plan-summary:     ## short summary of the last plan + backtest (paste into chat)
	$(PY) scripts/plan_summary.py

plan-calibrate:   ## s_post from training posts + do plan ranges cover real test totals?
	$(PY) -m sir.cli plan-calibrate

report:           ## reports/eval_report.md: every metric, baseline, backtest and leakage note
	$(PY) -m sir.cli report

paper:            ## the PDF report (reports/spend_it_right_report.pdf), numbers from eval_report.json
	$(PY) -m sir.cli paper

export-demo:      ## pseudonymised planner bundle for the live demo -> deploy/bundle/
	$(PY) -m sir.cli export-demo

data-check:       ## are the models built on the data in the database now?
	$(PY) -m sir.cli data-check

TEXT ?= text-model
TUNE ?= tune
rebuild:          ## after ingest grows: every feature and model again (GPU; TEXT=text-quick is fast)
	$(MAKE) features embed topics $(TEXT) $(TUNE) train train-creator evaluate trend audit realloc-backtest content plan-calibrate plan plan-backtest report paper export-demo
	$(PY) -m sir.cli data-check

content-estimate: ## free: what LLM gold labels for the content classifier would cost
	$(PY) -m sir.cli content-gold --dry-run

content-gold:     ## paid (capped at gold_max_usd): LLM labels a fixed sample of videos
	$(PY) -m sir.cli content-gold

content:          ## train the content classifier (embeddings from `make embed`), then re-audit
	$(PY) -m sir.cli content
	$(PY) -m sir.cli audit

day9: content plan-calibrate plan-backtest report paper export-demo

.PHONY: plan plan-backtest plan-calibrate plan-summary day6 report paper export-demo content-estimate content-gold content data-check rebuild day9
day6: train-creator plan plan-backtest

api:              ## co-pilot + planner API on http://localhost:8000 (docs at /docs)
	$(PY) -m uvicorn sir.api.app:app --port 8000

chat:             ## ask the co-pilot one question from the terminal (paid, capped)
	$(PY) -m sir.cli chat "$(Q)"

.PHONY: api chat
