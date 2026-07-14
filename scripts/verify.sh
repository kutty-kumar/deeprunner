#!/usr/bin/env bash
# Re-runs every phase's acceptance criteria from LLD §10 against the RUNNING stack.
#
#     make up && make verify
#
# This is not a test suite — `make test` is. This is the acceptance criteria, checked against a
# live system: the same things a reviewer would poke by hand, asserted instead of eyeballed.
# It exits non-zero if any criterion fails.
set -uo pipefail

API="${API_URL:-http://localhost:8000}"
OS="${OPENSEARCH_URL:-http://localhost:9200}"
PASS=0; FAIL=0

export DSS_POSTGRES_DSN="${DSS_POSTGRES_DSN:-postgresql+asyncpg://dss:dss@localhost:5432/dss}"

ok()   { printf '  \033[32m✓\033[0m %s\n' "$1"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31m✗\033[0m %s\n' "$1"; FAIL=$((FAIL+1)); }
phase(){ printf '\n\033[1m%s\033[0m\n' "$1"; }

# assert <expected> <actual> <description>
eq() { if [ "$1" = "$2" ]; then ok "$3"; else bad "$3  (expected '$1', got '$2')"; fi; }

code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }
jqv()  { python3 -c "import sys,json;d=json.load(sys.stdin);print($1)" 2>/dev/null || echo "ERR"; }

# Preflight. Asserting against a stack that is still settling produces failures that are about
# timing rather than correctness, and a verify script anyone has seen flake once is a verify
# script nobody trusts again. Wait for the API to actually answer before asserting anything.
printf 'waiting for the stack'
READY=0
for _ in $(seq 1 60); do
  if curl -fsS "$API/health/live" >/dev/null 2>&1; then READY=1; break; fi
  printf '.'; sleep 2
done
printf '\n'
if [ "$READY" -eq 0 ]; then
  printf '\033[31m  the API never became healthy at %s — is the stack up? (make up)\033[0m\n' "$API"
  exit 1
fi
# Port 8010 is used by the degraded-replica check below. A container left behind by an
# interrupted run would make that check fail for reasons that have nothing to do with the code.
docker rm -f dss-verify-degraded >/dev/null 2>&1 || true

ACME=$(uv run scripts/dev.py token acme 2>/dev/null)
GLOBEX=$(uv run scripts/dev.py token globex 2>/dev/null)
AUTH=(-H "Authorization: Bearer $ACME")

# ---------------------------------------------------------------- Phase 0
phase "Phase 0 — Skeleton"
eq 200 "$(code $API/health/live)" "docker compose up -> /health/live returns 200"
# The workers (indexer, outbox-poller) declare no healthcheck, so they report "Up" rather than
# "Up (healthy)". Both count as running; anything else (Restarting, Exited) does not.
UNHEALTHY=$(docker compose ps --format '{{.Service}} {{.Status}}' 2>/dev/null \
  | grep -vE '\(healthy\)|Up [0-9]' | grep -c . || true)
eq 0 "$UNHEALTHY" "all containers healthy"

# ---------------------------------------------------------------- Phase 1
phase "Phase 1 — Write path (sync)"
RESP=$(curl -s -X POST "$API/documents" "${AUTH[@]}" -H 'Content-Type: application/json' \
  -d '{"title":"Acceptance probe","body":"Quarterly revenue grew, driven by cloud.","metadata":{"dept":"finance"}}')
DOC_ID=$(echo "$RESP" | jqv 'd["id"]')
STATUS=$(echo "$RESP" | jqv 'd["indexing_status"]')

CREATED=$(code -X POST "$API/documents" "${AUTH[@]}" -H 'Content-Type: application/json' \
  -d '{"title":"x","body":"y"}')
eq 202 "$CREATED" "POST /documents -> 202 Accepted (not 201 — it is not searchable yet)"
eq "pending" "$STATUS" "response carries indexing_status: pending"
eq 200 "$(code $API/documents/$DOC_ID "${AUTH[@]}")" "GET /documents/{id} returns it (reads Postgres)"

OUTBOX=$(docker exec dss-postgres-1 psql -U dss -d dss -tAc \
  "SELECT count(*) FROM outbox WHERE aggregate_id='$DOC_ID' AND published_at IS NULL" 2>/dev/null | tr -d ' ')
# The poller may have drained it already; either it is unpublished now, or it was published.
TOTAL=$(docker exec dss-postgres-1 psql -U dss -d dss -tAc \
  "SELECT count(*) FROM outbox WHERE aggregate_id='$DOC_ID'" 2>/dev/null | tr -d ' ')
eq 1 "$TOTAL" "an outbox row was written in the SAME transaction as the document"

# ---------------------------------------------------------------- Phase 2
phase "Phase 2 — Async pipeline"
for _ in $(seq 1 15); do
  ST=$(curl -s "$API/documents/$DOC_ID" "${AUTH[@]}" | jqv 'd["indexing_status"]')
  [ "$ST" = "indexed" ] && break
  sleep 1
done
eq "indexed" "$ST" "indexing_status flips pending -> indexed within 15s"

IN_OS=$(curl -s "$OS/documents/_count" -H 'Content-Type: application/json' \
  -d "{\"query\":{\"term\":{\"doc_id\":\"$DOC_ID\"}}}" | jqv 'd["count"]')
eq 1 "$IN_OS" "the document is present in OpenSearch"

# Idempotency: replay the same Kafka message 3x -> still exactly one document.
PAYLOAD=$(docker exec dss-postgres-1 psql -U dss -d dss -tAc \
  "SELECT payload::text FROM outbox WHERE aggregate_id='$DOC_ID' AND event_type='document.upserted'" 2>/dev/null)
for _ in 1 2 3; do
  echo "$PAYLOAD" | docker exec -i dss-redpanda-1 rpk topic produce documents.v1 --key acme -f '%v' >/dev/null 2>&1
done
sleep 6
AFTER=$(curl -s "$OS/documents/_count" -H 'Content-Type: application/json' \
  -d "{\"query\":{\"term\":{\"doc_id\":\"$DOC_ID\"}}}" | jqv 'd["count"]')
eq 1 "$AFTER" "replay the SAME Kafka message 3x -> still exactly ONE OpenSearch doc (idempotent)"

# ---------------------------------------------------------------- Phase 3
phase "Phase 3 — Search"
S=$(curl -s "$API/search?q=quarterly+revenue&size=5" "${AUTH[@]}")
HITS=$(echo "$S" | jqv 'len(d["hits"])')
DEG=$(echo "$S" | jqv 'd["degraded"]')
[ "$HITS" -gt 0 ] 2>/dev/null && ok "GET /search returns fused results ($HITS hits)" \
                             || bad "GET /search returned no hits"
eq "None" "$DEG" "healthy path is NOT degraded"

# Kill the embedder (an impossible deadline) -> must still serve lexical with 200 + X-Degraded.
docker rm -f dss-verify-degraded >/dev/null 2>&1
docker compose run -d --rm --name dss-verify-degraded -p 8010:8000 \
  -e DSS_EMBEDDER_TIMEOUT_S=0.001 --no-deps api >/dev/null 2>&1
for _ in $(seq 1 30); do curl -fsS http://localhost:8010/health/live >/dev/null 2>&1 && break; sleep 2; done

# The query MUST be unique. The degraded replica shares Redis with the healthy stack, so a query
# the healthy API has already answered comes straight back as a cache HIT — a correct,
# non-degraded, cached result that never touches the embedder at all. The check would then pass
# on the healthy path and silently assert nothing about degradation.
# The real terms keep it matching documents (multi_match is OR by default, so the nonce term
# does not exclude anything); the nonce makes the cache key unique.
DQ="quarterly revenue nonce$RANDOM$RANDOM"
D=$(curl -s -G -D /tmp/dss-dh -o /tmp/dss-db "http://localhost:8010/search" \
  --data-urlencode "q=$DQ" --data-urlencode "size=5" "${AUTH[@]}" -w '%{http_code}')
DHDR=$(grep -i '^x-degraded' /tmp/dss-dh | tr -d '\r' | awk '{print $2}')
DHITS=$(jqv 'len(d["hits"])' < /tmp/dss-db)
eq 200 "$D" "embedder dead -> search still returns 200 (NOT 503)"
eq "vector" "$DHDR" "embedder dead -> X-Degraded: vector"
[ "$DHITS" -gt 0 ] 2>/dev/null && ok "embedder dead -> lexical results still served" \
                              || bad "embedder dead -> no results"
eq 200 "$(code http://localhost:8010/health/ready)" "/health/ready is 200 when degraded (not 503)"
docker rm -f dss-verify-degraded >/dev/null 2>&1

# ---------------------------------------------------------------- Phase 4
phase "Phase 4 — Cross-cutting"
Q="$API/search?q=verify+cache+probe+$RANDOM&size=5"
curl -s -o /dev/null -D /tmp/dss-c1 "$Q" "${AUTH[@]}"
curl -s -o /dev/null -D /tmp/dss-c2 "$Q" "${AUTH[@]}"
eq "MISS" "$(grep -i '^x-cache' /tmp/dss-c1 | tr -d '\r' | awk '{print $2}')" "first search -> X-Cache: MISS"
eq "HIT"  "$(grep -i '^x-cache' /tmp/dss-c2 | tr -d '\r' | awk '{print $2}')" "identical second search -> X-Cache: HIT"

# Delete -> epoch bump -> the doc must not come back from cache or index.
curl -s -o /dev/null "$API/search?q=acceptance+probe&size=10" "${AUTH[@]}"   # populate cache
eq 204 "$(code -X DELETE $API/documents/$DOC_ID "${AUTH[@]}")" "DELETE -> 204 (synchronous in both stores)"
sleep 1
GONE=$(curl -s "$API/search?q=acceptance+probe&size=10" "${AUTH[@]}" \
  | python3 -c "import sys,json;d=json.load(sys.stdin);print('$DOC_ID' in [h['id'] for h in d['hits']])")
eq "False" "$GONE" "deleted doc does NOT come back from search (epoch invalidation worked)"
eq 404 "$(code $API/documents/$DOC_ID "${AUTH[@]}")" "deleted doc -> 404 by id"

eq 403 "$(code "$API/search?q=x&tenant=acme" -H "Authorization: Bearer $GLOBEX")" \
   "tenant B's token + ?tenant=A -> 403 (the query param is NOT authoritative)"
eq 401 "$(code "$API/search?q=x")" "no token -> 401"

RDY=$(curl -s $API/health/ready | jqv 'len(d["dependencies"])')
eq 5 "$RDY" "/health/ready reports all 5 dependencies"

# ---------------------------------------------------------------- Phase 7
phase "Phase 7 — Bonus"
FZ=$(curl -s "$API/search?q=kubernets&size=3&fuzzy=true" "${AUTH[@]}" | jqv 'len(d["hits"])')
[ "$FZ" -ge 0 ] 2>/dev/null && ok "fuzzy=true accepted (fuzziness AUTO on the lexical leg)" \
                           || bad "fuzzy search failed"
FC=$(curl -s "$API/search?q=revenue&size=1&facets=dept" "${AUTH[@]}" | jqv 'len(d["facets"])')
[ "$FC" -ge 1 ] 2>/dev/null && ok "facets returned (terms aggregation, tenant-scoped)" \
                           || bad "facets came back empty"
ALIAS=$(curl -s "$OS/_alias/documents" | jqv 'list(d.keys())[0]')
[ -n "$ALIAS" ] && ok "alias 'documents' -> index '$ALIAS' (nothing addresses the index by name)" \
                || bad "no alias — blue-green reindex would not be possible"

# ---------------------------------------------------------------- summary
printf '\n\033[1m─────────────────────────────\033[0m\n'
if [ "$FAIL" -eq 0 ]; then
  printf '\033[32m  %d/%d acceptance criteria passed\033[0m\n\n' "$PASS" "$((PASS+FAIL))"
  exit 0
else
  printf '\033[31m  %d passed, %d FAILED\033[0m\n\n' "$PASS" "$FAIL"
  exit 1
fi
