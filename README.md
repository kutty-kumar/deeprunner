# Distributed Document Search Service

Multi-tenant hybrid document search. BM25 + dense vector retrieval, fused with Reciprocal Rank
Fusion, on OpenSearch. Postgres is the system of record; the search index is derived and
rebuildable.

Design docs: [`docs/hld.md`](docs/hld.md) (why) and [`docs/lld.md`](docs/lld.md) (what).

Every number below was measured on one machine (Apple Silicon, Docker Desktop) and is
reproducible: `make verify` re-runs the acceptance criteria against a live stack, and the `bench/`
scripts regenerate the tables. Results that fall short of target are included with the rest.

---

## Quickstart

Prerequisites: Docker, [`uv`](https://docs.astral.sh/uv/), and `k6` (only for the load test —
`brew install k6`).

```bash
make up        # build, migrate, start everything, create demo tenants   (~45s cold)
make demo      # tour the whole API: ingest → search → facets → isolation 403/404 → delete
make verify    # re-run every phase's acceptance criteria against the live stack
make test      # 108 tests
```

`make` on its own lists every target. The three worth knowing:

| | |
|---|---|
| `make demo` | Walks the API end to end, **including the failure modes** — the 403 on a cross-tenant attempt, the 404 (never 403) on another tenant's document. |
| `make verify` | Asserts all 26 acceptance criteria from LLD §10 against the running stack. Exits non-zero on any failure. |
| `make load` | k6 ramp to 1000 QPS. Needs `make up-bench` (4 workers) and a seeded corpus. |

Poking it by hand:

```bash
make token TENANT=acme                        # mint a JWT
make search Q="quarterly income"              # ad-hoc search, prints X-Cache / X-Degraded
make post TITLE="Q3 report" BODY="Revenue grew 12%."
make health                                   # per-dependency readiness
```

Or import `scripts/postman_collection.json` — 16 requests in four folders, including a
**"Tenant isolation (these MUST fail)"** folder with the reason each one has to fail.

Raw curl, if you prefer:

```bash
TOKEN=$(make -s token TENANT=acme)

curl -X POST localhost:8000/documents \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"title":"Q3 revenue report","body":"Revenue grew 12% driven by cloud.","metadata":{"dept":"finance"}}'
# 202 Accepted {"id":"…","indexing_status":"pending"}   <- durable, NOT yet searchable

curl "localhost:8000/search?q=quarterly+income" -H "Authorization: Bearer $TOKEN"
# 200 {"hits":[…],"total":7,"took_ms":41,"degraded":null,"cursor":"eyJzb3J0Ijp…"}
```

Reproducing the numbers below:

```bash
make seed-full     # 500k docs, p95 checkpoints at 100k/250k/500k   (~8 min)
make up-bench      # restart the API with 4 workers
make load          # k6 -> 1000 QPS, realistic Zipfian traffic
make load-nocache  # same ramp, 100% cache miss — the run that exposes the ceiling
make relevance     # nDCG@10 / recall@50 per retriever -> markdown table
make reindex       # blue-green alias swap, zero downtime
```

---

## Results

### Throughput and latency — 500k documents, k6, ramp to 1000 QPS

Traffic model: Zipfian query popularity over a 5,000-query pool, 70/30 whale/small-tenant split
mirroring the corpus skew. Four uvicorn workers on one box.

| | offered | sustained | p50 | p95 | p99 | errors | cache hits |
|---|---|---|---|---|---|---|---|
| **Realistic (Zipfian)** | 1000 QPS | **999 QPS** | 3.8 ms | **31.6 ms** | 73 ms | **0.00%** | 82% |
| Cache bypassed (every request a miss) | 1000 QPS | 176 QPS | 2.4 s | 8.8 s | 11.3 s | 9.5% | 0% |

The target is met on realistic traffic: **p95 = 31.6 ms against a 500 ms budget, at a sustained
999 QPS, with zero errors.**

The second row is the failure case, and it is the more informative one. Forcing every request to
miss the cache drops sustained throughput to 176 QPS and pushes p95 to 8.8 s. The bottleneck is
**query embedding**, not OpenSearch. Each unique query costs an ONNX forward pass of roughly
5–15 ms of CPU; at 1000 QPS of distinct queries that is ~10 CPU-seconds per second of embedding
work, which this machine cannot supply. The embed queue backs up and latency follows it.

That is the bottleneck HLD §9 anticipated, and the fix it specifies is the one to take: move
`fastembed` behind a separately-scaled service implementing the same `Embedder` interface. Because
`services/` depends only on that interface, this is an adapter swap and a line of wiring in
`main.py`.

The realistic row depends on two caches doing their job: the query-embedding cache (24h TTL, keyed
on the query text and **not** tenant-scoped — the embedding of a string is a property of the string
and the model, not of a tenant) and the result cache absorbing the Zipfian head at an 82% hit rate.
Both are load-bearing, not incidental: without them the service performs as the second row.

### Latency vs corpus size

Measured end-to-end through the API, cache-busted, at each checkpoint during seeding.

| corpus | index size | JVM heap | p50 | p95 | p99 | whale p95 | small-tenant p95 |
|---|---|---|---|---|---|---|---|
| 100,000 | 781 MB | 38% | 55 ms | 148 ms | 237 ms | 148 ms | 64 ms |
| 250,000 | 2,405 MB | 59% | 43 ms | 176 ms | 190 ms | 176 ms | 53 ms |
| 500,000 | 4,810 MB | 43% | 52 ms | 276 ms | 282 ms | 276 ms | 97 ms |

p95 grows **sub-linearly** — a 5x larger corpus costs 1.9x the latency — which is the roughly
logarithmic scaling HNSW should exhibit. Projecting the same curve puts 10M in the
several-hundred-millisecond range for an uncached query: inside the 500 ms budget, but with little
margin. At that size the vector leg needs int8 quantization or its own cluster (ADR-002's exit
criterion).

**Noisy-neighbour isolation holds.** The whale owns 60% of the corpus and searches it in 276 ms
p95; a long-tail tenant sharing the same index searches in 97 ms. The small tenant is not paying
for the whale's data volume, which is what the `routing` key is for — whale documents are pinned to
their own shard, so a long-tail query never traverses them.

**The 1M checkpoint was not reached.** At 500k the index is 4.8 GB against a 2 GB JVM heap. HLD §8
predicted this ("~3–4 GB … Docker Desktop's default memory limit will OOM"). Reaching 1M requires a
larger heap or int8 quantization. The 10M figure above is therefore an extrapolation from three
measured points, not a measurement.

### Relevance — does hybrid actually beat BM25?

33 judged queries, 2,018 documents (18 judged + 2,000 distractors), **real**
BAAI/bge-small-en-v1.5 embeddings.

| Retriever | nDCG@10 | recall@50 | p95 |
|---|---|---|---|
| BM25 only | 0.575 | 0.515 | 6 ms |
| Vector only | 0.376 | 0.374 | 6 ms |
| **Hybrid (RRF)** | **0.661** | **0.646** | 28 ms |
| Hybrid (weighted sum) | 0.630 | 0.596 | 28 ms |

**Hybrid RRF beats BM25 by 15% nDCG@10 and vector-only by 76%.** It also beats the weighted-sum
fuser, which is what RRF's rank-based design predicts: weighted sum has to min-max normalise two
incomparable score scales (BM25 is unbounded, cosine is bounded) and inherits the instability of
that normalisation.

The per-query-type split shows why both legs are kept:

| Retriever | lexical | semantic | mixed | exact-identifier |
|---|---|---|---|---|
| BM25 only | 0.563 | 0.402 | 0.734 | **1.000** |
| Vector only | 0.456 | 0.334 | 0.156 | 0.667 |
| **Hybrid (RRF)** | **0.583** | **0.598** | **0.773** | **1.000** |

- **`semantic`** ("what happens when someone joins the company" → *Employee onboarding checklist*)
  shares almost no vocabulary with its target. RRF scores 0.598 here — **above either leg alone**
  (0.402 / 0.334). Fusing two uncorrelated, individually-mediocre rankers outperforms both, which
  is the effect RRF exists to exploit.
- **`exact-identifier`** (`ERR_POOL_EXHAUSTED`, `CHG-88421`) is where dense retrieval breaks down:
  0.667. An embedding of an error code sits near other error-code-shaped strings rather than near
  the one document containing it. BM25 scores 1.000. This is the reason the lexical leg is treated
  as the floor — a vector-leg failure degrades to a 200, a lexical-leg failure is a 503.

Limitations of this corpus: the 2,000 distractors are synthetically generated word combinations,
which are harder on the vector leg than coherent prose would be, so the magnitudes are
corpus-specific. The direction of the result (hybrid above either leg) is the well-established
finding and is what the design relies on. The distractors are necessary — with only the 18 judged
documents, every vector-based retriever scores recall@50 = 1.000 and the evaluation discriminates
between nothing.

### Blue-green reindex — zero downtime, measured

600 search requests issued continuously while the alias was swapped from `documents_v1` to
`documents_v2` (500k documents each):

```
[3/4] verified 500,000 docs in both indices
[4/4] alias 'documents': documents_v1 -> documents_v2  (atomic, zero downtime)

HTTP codes observed across the swap:   600 × 200
```

**600/600 requests returned 200.** Nothing ever addresses the index by its concrete name — every
read and write goes through the alias — so the swap is a single atomic `_aliases` call carrying
both the remove and the add. Rollback is the same call with the arguments reversed, and it is
exercised in the same script.

---

## Architecture

```
   client ── JWT ──► Search API ──┬──► OpenSearch   (BM25 ∥ kNN, fused in-process with RRF)
                    (stateless)   ├──► Redis        (result cache, embedding cache, rate limits)
                                  └──► Postgres     (system of record + transactional outbox)
                                             │
                                        outbox poller ──► Redpanda ──► Indexer ──► OpenSearch
```

**Postgres is the system of record; OpenSearch is a derived index.** That framing is what makes
the dual-write acceptable: the index is rebuildable from Postgres at any time, so the two stores
are not co-equal and never fight over truth.

### The invariants, and where they live

| Invariant | Enforced by |
|---|---|
| Every OpenSearch query is tenant-filtered | `QueryBuilder.build(ctx, …)` — the single chokepoint. `ctx` is a required first positional arg; a property-based test asserts the tenant filter appears in *every* body it can produce, for arbitrary inputs. |
| Tenant identity comes from the JWT, never the request | `api/deps.py`. `?tenant=` is accepted for assignment compatibility, validated against the token claim, and **403**'d on mismatch (audit-logged). |
| kNN pre-filters, never post-filters | The tenant term is pushed *inside* the `knn` clause. Post-filtering an ANN query destroys recall and leaks cross-tenant result counts. |
| Indexing is idempotent | `_id = sha256(tenant:doc)` + `version_type=external`. A replayed message overwrites; a *stale* replay is rejected as 409 and counted as success. Verified: replay the same Kafka message 3× → exactly one document. |
| Deletes are synchronous in both stores | `DocumentService.delete` — index first, then Postgres. A crash between them leaves a document fetchable-but-not-searchable (recoverable), never searchable-but-deleted (a leak). |
| Degrade, don't fail | Vector leg down → lexical-only, `X-Degraded: vector`, **200**. Only a lexical-leg or Postgres failure is a 503. |
| `interfaces/` imports nothing from `adapters/` | `mypy --strict` on `interfaces/` and `services/`; adapters are constructor-injected in `main.py`. No DI container. |

### Failure behaviour, measured

Each row was produced by stopping the dependency and issuing a real request.

| Dependency down | `GET /search` | `POST /documents` | `/health/ready` |
|---|---|---|---|
| Embedder (circuit open) | **200** + `X-Degraded: vector`, lexical-only | 202 | 200 `degraded` |
| Redis | **200**, cache bypassed, rate limiter fails **open** | 202 | 200 `degraded` |
| Kafka | 200 | 202 (the outbox absorbs it) | 200 `degraded` |
| **Postgres** | **200** — search reads OpenSearch | **503** `storage_unavailable` | **503** |
| OpenSearch | 503 — BM25 is the floor | 503 | **503** |

The Postgres-down row required a change to get right. Tenant policy (tier, routing key, rate limit)
is now cached in Redis rather than read from Postgres on every request. The first implementation
read it per-request, which made the database a hard dependency of the *read* path: search returned
500 with Postgres down, contradicting ADR-005. It was also 1000 queries/second of pure auth
overhead at the target load. Identity still comes from the signed JWT; only policy is cached, and
with Postgres unreachable the service falls back to standard-tier defaults rather than failing.

---

## Interfaces (the seams)

An interface with one implementation is a guess; with two it is a design.

| Interface | Implementations | Swap cost |
|---|---|---|
| `Retriever` | `BM25Retriever`, `VectorRetriever`, `HybridRetriever` | All three pass one parametrized contract suite, unchanged |
| `Fuser` | `RRFFuser`, `WeightedSumFuser` | `DSS_FUSER=weighted` — an env var |
| `Embedder` | `FastEmbedEmbedder`, `FakeEmbedder` | Constructor argument |
| `IndexWriter` | `OpenSearchIndexWriter` | One impl — justified by ADR-002's Qdrant exit path |
| `DocumentStore` | — | **Deliberately not abstracted.** Postgres is the system of record and always will be. |

`tests/contract/test_retriever_contract.py` **is** the `Retriever` interface; the ABC is
documentation. A future `QdrantVectorRetriever` is a credible drop-in only if it passes that suite
unchanged, which is the condition ADR-002's exit path depends on.

---

## Testing

```bash
make test           # 108 passed, 1 skipped  (testcontainers: real OpenSearch + Postgres)
make test-fast      # 59 unit + property tests, no Docker, ~1s
make test-contract  # the retriever contract suite — all 3 retrievers, one suite
make cov            # coverage on services/ + adapters/fusion/
make check          # lint + typecheck + full suite (what CI would run)
make verify         # the 26 acceptance criteria, against the running stack
```

`make test` and `make verify` cover different ground. `test` is the suite. `verify` asserts LLD
§10's acceptance criteria against a *live* system: it POSTs a real document, waits for the pipeline
to index it, replays the Kafka message three times to confirm idempotency, runs a replica with a
crippled embedder to confirm degradation, and deletes a document to confirm the cache epoch
invalidates. It exits non-zero if any of that stops holding.

- **97% coverage** on `services/` and `adapters/fusion/` (the bar was 80%).
- The **contract suite** runs identically against all three retrievers: tenant isolation (in both
  directions), deleted documents never resurface, empty queries don't explode, pagination is
  stable across calls, `k` is respected.
- The **property test** on `QueryBuilder` generates arbitrary queries, filters, facets, vectors and
  cursors, and asserts the tenant filter survives all of them — including *inside* the kNN clause.
- `testcontainers` for OpenSearch and Postgres. **OpenSearch is not mocked**: the properties under
  test (a kNN pre-filter genuinely excluding another tenant; `search_after` genuinely stable across
  calls) are properties of OpenSearch's behaviour, and a mock would confirm whatever it was told to.

### Defects found and fixed during development

Four, none of them visible from outside the service. Each one changed the design.

1. **The circuit breaker could never open.** `asyncio.wait_for` cannot cancel a running thread. On
   an embed timeout the abandoned thread ran to completion and reported *success* through the
   breaker, resetting the failure counter the timeout had just incremented. A permanently slow
   embedder oscillated between fail=1 and fail=0 and the circuit never tripped — degradation still
   worked, but silently and at full latency cost. The breaker is now driven only from the event
   loop, by the code that knows the real outcome; a zombie thread cannot touch it.
2. **Degradation was silent.** An embedder outage returned lexical-only results with
   `degraded: null`, no `X-Degraded` header, and wrote the thinner result into the cache as if it
   were healthy. Two distinct causes (embedder failure vs. vector-retriever failure) collapsed into
   one unreported state.
3. **The indexer crashed on the input it was written to survive.** `log.warning(…, event=…)`
   collides with structlog's reserved key and raises `TypeError` — inside the branch whose only job
   was to skip a malformed Kafka message without dying.
4. **`embedder_timeout_s` defaulted to 5 seconds against a 500 ms budget.** Query embedding runs in
   `SearchService`, *before* `HybridRetriever`'s 150 ms vector-leg guard, so nothing bounded it: a
   saturated embedder could consume five seconds before retrieval began. Under load this produced a
   queueing collapse — p95 of 6.1 s and 6.15% errors. A circuit breaker cannot make a slow
   dependency cheap if establishing "slow" takes five seconds. Lowering it to 250 ms sheds load
   fast enough that the queue never builds: p95 **6.1 s → 34.9 ms**, errors **6.15% → 0%**.

The first three came from the test suite, the fourth from the load test. All four are covered by
tests now.

---

## Benchmarks

```bash
uv run --extra bench bench/seed.py --target 500000 --checkpoints 100000,250000,500000
k6 run -e TOKEN_WHALE=$(uv run scripts/dev.py token whale-co) \
       -e TOKEN_SMALL=$(uv run scripts/dev.py token small-001) bench/search.js
uv run --extra bench bench/relevance.py --distractors 2000
uv run scripts/reindex.py --to documents_v2      # blue-green, zero downtime
```

The scale corpus uses **synthetic vectors** (HLD §8). HNSW's search cost is a function of how many
vectors exist and how they are distributed, not of what they mean, so embedding 1M documents with
the real model would measure `fastembed`'s throughput rather than the search engine's. Relevance is
measured separately, on a small corpus, with real embeddings — two corpora answering two different
questions.

The tenant distribution is a **power law**: one whale at 60% of the corpus, three mid-tenants, and
fifty in the long tail. The question a shared-index design has to answer is whether the whale
degrades the long tail's latency, and that is unobservable in a corpus where every tenant is the
same size.

---

## Next steps, in priority order

1. **Extract the embedder into a separately-scaled service.** This is the measured bottleneck at
   1000 QPS of uncached queries. The `Embedder` interface already isolates it, so the change is a
   new adapter plus wiring in `main.py` — no change to `services/`.
2. **Extend the scale measurement to 1M and 10M.** Requires a larger JVM heap and int8 quantization
   (~4x memory reduction for <1% recall loss). The p95 curve is sub-linear across the three points
   measured; extending it is preferable to extrapolating further from them.
3. **Cross-encoder rerank of the top 20, cache-fronted.** Excluded deliberately (HLD §7) — 50–200 ms
   would consume the whole latency budget at 1000 QPS. It becomes the next relevance win once the
   embedder is off the hot path.
4. **Per-worker Prometheus metrics.** Running uvicorn with 4 workers gives each process its own
   registry, so `/metrics` currently reports whichever worker served the scrape. Fixing it needs
   `PROMETHEUS_MULTIPROC_DIR`. This is a known defect, not a nice-to-have: a metrics endpoint that
   is silently partial is worse than one that is absent.
