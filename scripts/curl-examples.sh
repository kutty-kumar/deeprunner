#!/usr/bin/env bash
# End-to-end tour of the API, including the failure modes.
#
#   ./scripts/curl-examples.sh
#
# Assumes `docker compose up -d` and `uv run scripts/dev.py bootstrap` have run.
set -euo pipefail

API="${API_URL:-http://localhost:8000}"
ACME=$(uv run scripts/dev.py token acme)
GLOBEX=$(uv run scripts/dev.py token globex)

hr() { printf '\n\033[1m── %s\033[0m\n' "$1"; }

hr "POST /documents  →  202 Accepted (durable, NOT yet searchable)"
# 201 would be a lie: the document is committed to Postgres but not in the search index.
# `indexing_status: pending` is the honest contract (ADR-003).
DOC=$(curl -sS -X POST "$API/documents" \
  -H "Authorization: Bearer $ACME" -H 'Content-Type: application/json' \
  -d '{"title":"Q3 revenue report","body":"Revenue grew 12% year over year, driven by cloud.","metadata":{"dept":"finance","year":"2026"}}')
echo "$DOC"
DOC_ID=$(echo "$DOC" | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')

hr "GET /documents/{id}  →  reads Postgres, strongly consistent"
# Read-your-writes works immediately, even though search is eventually consistent.
curl -sS "$API/documents/$DOC_ID" -H "Authorization: Bearer $ACME"; echo

hr "…wait for the async pipeline (outbox → Kafka → embed → OpenSearch)"
for _ in $(seq 1 15); do
  STATUS=$(curl -sS "$API/documents/$DOC_ID" -H "Authorization: Bearer $ACME" \
    | python3 -c 'import sys,json;print(json.load(sys.stdin)["indexing_status"])')
  printf '  indexing_status: %s\n' "$STATUS"
  [ "$STATUS" = "indexed" ] && break
  sleep 1
done

hr "GET /search  →  hybrid BM25 + kNN, fused with RRF"
curl -sS -D /tmp/h "$API/search?q=quarterly+income&size=3" -H "Authorization: Bearer $ACME"; echo
grep -iE '^(x-cache|x-degraded|x-ratelimit-remaining)' /tmp/h || true

hr "GET /search  →  cache HIT on the identical query"
curl -sS -o /dev/null -D /tmp/h2 "$API/search?q=quarterly+income&size=3" -H "Authorization: Bearer $ACME"
grep -i '^x-cache' /tmp/h2

hr "GET /search?fuzzy=true  →  typo tolerance ('kubernets')"
curl -sS "$API/search?q=kubernets&size=2&fuzzy=true" -H "Authorization: Bearer $ACME" \
  | python3 -c 'import sys,json;d=json.load(sys.stdin);print("  hits:",[h["title"] for h in d["hits"]])'

hr "GET /search?facets=…  →  terms aggregation, tenant-scoped"
curl -sS "$API/search?q=revenue&size=1&facets=dept&facets=year" -H "Authorization: Bearer $ACME" \
  | python3 -c '
import sys,json
d = json.load(sys.stdin)
for f in d["facets"]:
    print("  %-5s: %s" % (f["field"], ", ".join("%s=%s" % (b["key"], b["count"]) for b in f["buckets"])))'

hr "GET /search?filters=dept:finance  →  metadata filter"
curl -sS "$API/search?q=revenue&size=3&filters=dept:finance" -H "Authorization: Bearer $ACME" \
  | python3 -c '
import sys,json
d = json.load(sys.stdin)
print("  every hit is dept=finance:", all(h["metadata"].get("dept") == "finance" for h in d["hits"]))'

hr "TENANT ISOLATION: globex fetching acme'\''s document  →  404, never 403"
# A 403 would confirm the id exists. That is an enumeration oracle, so it must be
# indistinguishable from a document that was never there.
curl -sS -o /dev/null -w '  HTTP %{http_code}\n' "$API/documents/$DOC_ID" -H "Authorization: Bearer $GLOBEX"

hr "IDOR ATTEMPT: globex'\''s token + ?tenant=acme  →  403 (audit-logged)"
# The assignment specifies ?tenant=. We accept it, and we do not trust it.
curl -sS -w '\n  HTTP %{http_code}\n' "$API/search?q=revenue&tenant=acme" -H "Authorization: Bearer $GLOBEX"

hr "NO TOKEN  →  401"
curl -sS -o /dev/null -w '  HTTP %{http_code}\n' "$API/search?q=revenue"

hr "DELETE /documents/{id}  →  204, synchronous in BOTH stores"
curl -sS -o /dev/null -w '  DELETE  HTTP %{http_code}\n' -X DELETE "$API/documents/$DOC_ID" -H "Authorization: Bearer $ACME"
curl -sS -o /dev/null -w '  GET     HTTP %{http_code}  (gone)\n' "$API/documents/$DOC_ID" -H "Authorization: Bearer $ACME"

hr "GET /health/ready  →  per-dependency status"
# `degraded` (e.g. the embedder is circuit-broken) is a 200: the service is still usable.
# Only a Postgres or lexical-leg failure is a 503.
curl -sS "$API/health/ready" | python3 -m json.tool

hr "GET /metrics  →  Prometheus"
curl -sS "$API/metrics" | grep -E '^dss_' | head -5
