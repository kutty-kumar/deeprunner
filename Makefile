# Distributed Document Search Service
#
# Everything a reviewer needs, in one place. Start with:
#
#     make            # this help
#     make up         # bring the whole stack up, migrated and seeded with demo tenants
#     make demo       # tour the API end to end, including the failure modes
#     make verify     # re-run every phase's acceptance criteria against the running stack
#
# Targets that need a running stack say so. Targets that need only Python say so too, because
# "make test" spinning up Docker when you expected it not to is a bad surprise.

SHELL := /bin/bash
.DEFAULT_GOAL := help

API   ?= http://localhost:8000
TENANT ?= acme
# The 1000 QPS benchmark needs more than one process. One uvicorn worker is one core.
API_WORKERS ?= 4

# Bench scripts run on the host and talk to the containers over published ports, so they need
# host-facing DSNs rather than the in-network ones docker-compose injects.
HOST_ENV := DSS_POSTGRES_DSN=postgresql+asyncpg://dss:dss@localhost:5432/dss \
            DSS_OPENSEARCH_URL=http://localhost:9200 \
            DSS_REDIS_URL=redis://localhost:6379/0 \
            DSS_KAFKA_BROKERS=localhost:19092

# Pretty-print JSON. `jq` if it is there, stdlib otherwise — a reviewer should not have to
# install anything to read a response body.
PRETTY := $(shell command -v jq >/dev/null 2>&1 && echo 'jq .' || echo 'python3 -m json.tool')
# URL-encode without depending on jq's @uri.
URLENC = python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))'

.PHONY: help
help:  ## Show this help
	@echo ""
	@echo "  Distributed Document Search Service"
	@echo ""
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  First time?  make up && make demo"
	@echo ""

# ---------------------------------------------------------------- local dev

.PHONY: setup
setup:  ## Create the .venv and install everything (do this before opening the editor)
	uv sync --all-extras
	@echo ""
	@echo "  venv:        $(CURDIR)/.venv"
	@echo "  interpreter: $(CURDIR)/.venv/bin/python"
	@echo ""
	@echo "  VS Code / Cursor: Cmd+Shift+P -> 'Python: Select Interpreter' -> Enter interpreter path"
	@echo "  PyCharm:          Settings -> Python Interpreter -> Add -> Existing environment"
	@echo ""
	@echo "  (.vscode/settings.json already points at it — reload the window if imports look unresolved.)"

.PHONY: venv
venv:  ## Print the interpreter path (paste this into your editor)
	@echo "$(CURDIR)/.venv/bin/python"

.PHONY: idea
idea:  ## Configure IntelliJ IDEA (Python SDK + src roots). Run with IntelliJ CLOSED.
	@python3 scripts/setup-idea.py

# ---------------------------------------------------------------- stack

.PHONY: up
up:  ## Bring up the full stack, run migrations, create demo tenants
	docker compose up -d --build
	@echo "waiting for the API to become healthy..."
	@for i in $$(seq 1 60); do \
	  if curl -fsS $(API)/health/live >/dev/null 2>&1; then break; fi; sleep 2; \
	done
	@$(MAKE) --no-print-directory bootstrap
	@echo ""
	@echo "  ready:  $(API)/docs   (OpenAPI)"
	@echo "  next :  make demo"

.PHONY: up-bench
up-bench:  ## Same as `up`, but with $(API_WORKERS) API workers (for the load test)
	API_WORKERS=$(API_WORKERS) docker compose up -d --build
	@for i in $$(seq 1 60); do \
	  if curl -fsS $(API)/health/live >/dev/null 2>&1; then break; fi; sleep 2; \
	done
	@$(MAKE) --no-print-directory bootstrap

.PHONY: down
down:  ## Stop the stack (keeps data)
	docker compose down

.PHONY: reset
reset:  ## Stop the stack and DELETE all data (postgres, opensearch, kafka volumes)
	docker compose down -v

.PHONY: ps
ps:  ## Show container status
	@docker compose ps --format 'table {{.Service}}\t{{.Status}}'

.PHONY: logs
logs:  ## Tail logs from every service (structured JSON)
	docker compose logs -f --tail=50

.PHONY: logs-api
logs-api:  ## Tail just the API
	docker compose logs -f --tail=50 api

.PHONY: bootstrap
bootstrap:  ## Create the demo tenants (acme, globex, whale-co). Idempotent.
	@$(HOST_ENV) uv run scripts/dev.py bootstrap

.PHONY: token
token:  ## Mint a JWT.  make token TENANT=globex
	@$(HOST_ENV) uv run scripts/dev.py token $(TENANT)

# ---------------------------------------------------------------- manual interaction

.PHONY: demo
demo:  ## Tour the whole API: ingest, search, facets, fuzzy, isolation 403/404, delete, health
	@bash scripts/curl-examples.sh

.PHONY: search
search:  ## Ad-hoc search.  make search Q="quarterly income" TENANT=acme
	@curl -sS -G -D /tmp/dss-h "$(API)/search" \
	  --data-urlencode "q=$(Q)" --data-urlencode "size=5" \
	  -H "Authorization: Bearer $$($(HOST_ENV) uv run scripts/dev.py token $(TENANT))" | $(PRETTY)
	@grep -iE '^(x-cache|x-degraded|x-ratelimit-remaining)' /tmp/dss-h || true

.PHONY: post
post:  ## Ingest one document.  make post TITLE="..." BODY="..."
	@curl -sS -X POST "$(API)/documents" \
	  -H "Authorization: Bearer $$($(HOST_ENV) uv run scripts/dev.py token $(TENANT))" \
	  -H 'Content-Type: application/json' \
	  -d '{"title":"$(TITLE)","body":"$(BODY)","metadata":{"dept":"eng"}}' | $(PRETTY)

.PHONY: health
health:  ## Per-dependency readiness. `degraded` is a 200 — only Postgres/lexical failure is 503.
	@curl -sS $(API)/health/ready | $(PRETTY)

.PHONY: metrics
metrics:  ## Prometheus metrics (dss_* only)
	@curl -sS $(API)/metrics | grep -E '^dss_' | grep -v '^#'

# ---------------------------------------------------------------- tests

.PHONY: test
test:  ## Run the whole suite (needs Docker — testcontainers spins up OpenSearch + Postgres)
	uv run pytest

.PHONY: test-fast
test-fast:  ## Unit + property tests only. No Docker, ~1s.
	uv run pytest -m "not integration"

.PHONY: test-contract
test-contract:  ## The retriever contract suite — the spec. All 3 retrievers, one suite.
	uv run pytest tests/contract -v

.PHONY: cov
cov:  ## Coverage on services/ and adapters/fusion/ (the bar is 80%)
	uv run pytest --cov=src/dss/services --cov=src/dss/adapters/fusion --cov-report=term-missing

.PHONY: lint
lint:  ## ruff check + format check
	uv run ruff check src/ tests/ bench/ scripts/
	uv run ruff format --check src/ tests/ bench/ scripts/

.PHONY: fmt
fmt:  ## Auto-fix lint + format
	uv run ruff check --fix src/ tests/ bench/ scripts/
	uv run ruff format src/ tests/ bench/ scripts/

.PHONY: typecheck
typecheck:  ## mypy --strict on the seams (interfaces/ + services/)
	uv run mypy src/dss/interfaces src/dss/services

.PHONY: check
check: lint typecheck test  ## Everything CI would run

# ---------------------------------------------------------------- benchmarks

.PHONY: seed
seed:  ## Seed the scale corpus. make seed DOCS=100000  (default 100k; 500k takes ~8min)
	$(HOST_ENV) uv run --extra bench bench/seed.py \
	  --target $(or $(DOCS),100000) --checkpoints $(or $(DOCS),100000)

.PHONY: seed-full
seed-full:  ## Seed 500k with p95 checkpoints at 100k/250k/500k (~8 min)
	$(HOST_ENV) uv run --extra bench bench/seed.py \
	  --target 500000 --checkpoints 100000,250000,500000

.PHONY: load
load:  ## k6 ramp to 1000 QPS. Needs `make up-bench` and a seeded corpus.
	@command -v k6 >/dev/null || { echo "k6 not installed:  brew install k6"; exit 1; }
	k6 run \
	  -e TOKEN_WHALE=$$($(HOST_ENV) uv run scripts/dev.py token whale-co) \
	  -e TOKEN_SMALL=$$($(HOST_ENV) uv run scripts/dev.py token small-001) \
	  -e API_URL=$(API) \
	  --summary-trend-stats='avg,p(50),p(95),p(99)' bench/search.js

.PHONY: load-nocache
load-nocache:  ## Same ramp, every request a cache MISS. This is the one that exposes the ceiling.
	@command -v k6 >/dev/null || { echo "k6 not installed:  brew install k6"; exit 1; }
	k6 run \
	  -e TOKEN_WHALE=$$($(HOST_ENV) uv run scripts/dev.py token whale-co) \
	  -e TOKEN_SMALL=$$($(HOST_ENV) uv run scripts/dev.py token small-001) \
	  -e API_URL=$(API) -e CACHE_BUST=1 \
	  --summary-trend-stats='avg,p(50),p(95),p(99)' bench/search.js

.PHONY: relevance
relevance:  ## nDCG@10 / recall@50 per retriever, real embeddings -> markdown table
	$(HOST_ENV) uv run --extra bench bench/relevance.py --distractors 2000

.PHONY: reindex
reindex:  ## Blue-green reindex + atomic alias swap, zero downtime
	$(HOST_ENV) uv run scripts/reindex.py --to documents_v2

# ---------------------------------------------------------------- acceptance

.PHONY: verify
verify:  ## Re-run every phase's acceptance criteria against the running stack
	@bash scripts/verify.sh
