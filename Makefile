PY ?= python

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
