# High-Level Design — Distributed Document Search Service

**Status:** design complete, ready for implementation
**Target:** 10M+ documents, multi-tenant, p95 < 500ms, 1000+ QPS

---

## 1. Requirements recap

| Requirement | Target | How we meet it |
|---|---|---|
| Document scale | 10M+ across tenants | Sharded OpenSearch index; benchmarked to 1M locally, extrapolated |
| Search latency | p95 < 500ms | Parallel retrieval + Redis result cache; measured budget in §7 |
| Throughput | 1000+ concurrent searches/sec | Stateless API, horizontal replicas, cache absorbs the Zipfian head |
| Tenant isolation | Hard | Pre-filter enforced at a single chokepoint; tenant from JWT, not query param |
| Horizontal scale | Yes | Every tier is stateless or shardable |
| Relevance | Better than keyword-only | Hybrid: BM25 + dense vector, fused with RRF |

**Explicitly out of scope** (documented assumptions):
- Documents are treated as single units, not chunked. 1 document = 1 vector. Chunking multiplies vector count by ~4x and is called out in §8.
- English-only analyzers.
- No cross-tenant / federated search.
- Embedding model is fixed; model migration is discussed but not implemented.

---

## 2. Architecture

```
                          ┌──────────────┐
   client ──── JWT ─────► │ Search API   │  FastAPI, stateless, N replicas
                          │              │
                          └──┬────┬───┬──┘
                             │    │   │
              ┌──────────────┘    │   └────────────────┐
              │                   │                    │
              ▼                   ▼                    ▼
      ┌───────────────┐   ┌──────────────┐    ┌────────────────┐
      │  PostgreSQL   │   │    Redis     │    │  OpenSearch    │
      │ system of     │   │ result cache │    │ derived index  │
      │ record        │   │ embed cache  │    │ BM25 + kNN     │
      │ + outbox      │   │ rate limits  │    │ (hybrid)       │
      └───────┬───────┘   └──────────────┘    └────────▲───────┘
              │                                        │
              │ outbox poller                          │ bulk upsert
              ▼                                        │
      ┌───────────────┐        ┌──────────────────┐    │
      │  Redpanda     │───────►│ Indexer worker   │────┘
      │ (Kafka API)   │        │ embed + bulk     │
      │ documents.v1  │        │ idempotent       │
      └───────────────┘        └──────────────────┘
                                        │ poison
                                        ▼
                                  documents.dlq
```

### Component responsibilities

- **Search API** — auth, tenant resolution, rate limiting, query orchestration, fusion. Stateless; scale by replica count.
- **PostgreSQL** — the *system of record*. Owns document content and metadata. Also owns the transactional outbox. `GET /documents/{id}` reads here, so it is strongly consistent.
- **Redpanda** — Kafka-API-compatible, single binary, no ZooKeeper. Durable log decoupling ingest from indexing. (Swap for Kafka in prod; the client code is identical.)
- **Indexer worker** — consumes, embeds in batches, bulk-writes to OpenSearch. The only writer to OpenSearch. Horizontally scalable by partition count.
- **OpenSearch** — a *derived index*. Can be rebuilt from Postgres at any time. This is why we tolerate a dual-write.
- **Redis** — query result cache, query-embedding cache, per-tenant token buckets.

---

## 3. Key decisions (ADRs)

### ADR-001 — OpenSearch, not Elasticsearch

Elasticsearch gates Reciprocal Rank Fusion behind a paid licence tier; self-hosted Basic returns a hard `403 security_exception: current license is non-compliant for [Reciprocal Rank Fusion (RRF)]`. OpenSearch is Apache 2.0 with no tier gating.

*Mitigation even if we were on ES:* we fuse in the application layer anyway (ADR-004), so we are not dependent on either vendor's fusion implementation.

### ADR-002 — One search engine, not two stores

**Considered:**

| Option | Verdict |
|---|---|
| Postgres + `pgvector` alone | **Rejected.** Transactionally clean and RLS gives DB-enforced tenant isolation — genuinely attractive at ~1M docs. But `ts_rank` is not BM25 (no proper IDF, no field boosting), there is no faceting/highlighting/fuzzy, and the HNSW index does not shard horizontally without Citus. Fails the 10M requirement. |
| OpenSearch + dedicated vector store (Qdrant/Milvus) | **Rejected for now.** Best ANN tuning, but introduces a dual-write across two *co-equal* stores and puts two failure domains on every read (p95 becomes `max(a, b)`, not the mean). Complexity not yet earned. |
| **Postgres (SoR) + OpenSearch (derived index)** | **Chosen.** One engine on the read path. The write path has a dual-write, but it is the well-understood *derived index* shape, not two stores fighting over truth — the index is rebuildable from the SoR. |

**Exit criterion:** extract the vector leg into Qdrant at ~100M vectors, or when vector memory pressure and lexical workload start contending for the same JVM heap. Qdrant scales via Raft-based sharding + replication, all in the OSS build. The `Retriever` interface (§4) makes this a swap of one adapter.

Milvus was evaluated. Since 2.5 it has native BM25 (Tantivy-backed sparse-BM25 with a built-in analyzer), so it is no longer disqualified on lexical grounds. It is rejected because it has **no fuzzy matching, no facets, and no highlighting** — three of the four bonus requirements — and no index-alias primitive for blue-green reindexing. It becomes the right answer at 100M+ vectors where disaggregated storage and DiskANN dominate.

### ADR-003 — Asynchronous ingestion, synchronous deletes

Indexing is async: `POST /documents` writes to Postgres + outbox in one transaction, returns **`202 Accepted`** with `indexing_status: "pending"`. This decouples write throughput from embedding cost.

Deletes are **synchronous** in both stores. Deletes are rare and cheap, and an async delete means a deleted document can still be returned by search for seconds — an unacceptable data-leak window in a multi-tenant product. This asymmetry is deliberate.

### ADR-004 — Fuse in the application, not in the engine

Two parallel queries (BM25, kNN) issued concurrently via `asyncio.gather`, fused in-process with RRF: `score(d) = Σ 1 / (k + rank_i(d))`, `k = 60`.

Why not the engine's native hybrid pipeline:
1. **Portability** — identical code works when the vector leg moves to Qdrant.
2. **Testability** — fusion becomes a pure function with unit tests.
3. **Graceful degradation** — if the vector leg fails, we serve lexical-only (ADR-005). Impossible if fusion is inside a single engine query.

RRF is rank-based, so it needs no score normalisation and no tuning — BM25 scores are unbounded while cosine scores are bounded, and naive score addition lets BM25 dominate.

### ADR-005 — Degrade, don't fail

Search is one of the few systems where graceful degradation is genuinely available: a slightly worse ranking beats a `503`.

| Failure | Behaviour |
|---|---|
| Embedding service slow/down | Circuit breaker opens → **lexical-only results**, `X-Degraded: vector` header set |
| Vector leg times out (>150ms) | Same |
| Lexical leg down | Fail — `503`. BM25 is the floor; we do not serve vector-only. |
| Redis down | Bypass cache, serve from OpenSearch. Rate limiting fails **open**. |
| Postgres down | Search still works (reads OpenSearch). Writes fail with `503`. |

### ADR-006 — Single index, tenant as a filter

**Not** index-per-tenant. Both Elastic and Qdrant explicitly warn against it: 5,000 small tenants means 5,000 shards, and shard overhead dominates. Qdrant's own production guidance is to partition by payload rather than creating a collection per user.

Instead: one index, `tenant_id` as an indexed `keyword`, applied as a **pre-filter**. Pre-filter, not post-filter — post-filtering an ANN query destroys recall (you get the global top-k, then throw most of it away) *and* leaks result counts across tenants.

**Tiering for scale:** whale tenants get a dedicated `routing` value pinning them to their own shards; the long tail shares. This is the mitigation for noisy-neighbour latency, and the benchmark (§8) is designed to demonstrate the problem before showing the fix.

---

## 4. Consistency model

| Operation | Consistency | Rationale |
|---|---|---|
| `GET /documents/{id}` | **Strong** — reads Postgres | Read-your-writes works immediately |
| `GET /search` | **Eventual** — target p99 lag < 5s | Async pipeline; lag is an SLI |
| `DELETE /documents/{id}` | **Strong in both stores** | Security (ADR-003) |
| `POST /documents` | Durable on `202`, not yet searchable | Outbox commits in the same txn as the document |

The `202` response carries an `indexing_status` field and the document is queryable by ID immediately. Clients that need read-your-writes on *search* must poll `GET /documents/{id}` for `indexing_status: "indexed"`.

**Exactly-once is not attempted.** The pipeline is at-least-once + idempotent writes, which is the achievable version:
- Index document ID is `sha256(tenant_id + ":" + doc_id)` — deterministic.
- Writes use OpenSearch external versioning with the Postgres `version` column, so a redelivered older event cannot overwrite a newer one.
- Result: a Kafka redelivery overwrites rather than duplicates.

---

## 5. Caching strategy

| Layer | Key | TTL | Why |
|---|---|---|---|
| Query result cache | `sr:{tenant}:{sha256(normalized_q + filters + page)}` | 60s | Search traffic is Zipfian — a small cache absorbs a large share of QPS. Biggest single lever. |
| Query embedding cache | `qe:{sha256(normalized_q)}` | 24h | Removes the model from the hot path on repeat queries. Not tenant-scoped: the embedding of a string is not tenant data. |
| OpenSearch shard request cache | native | — | Free; helps repeated filter/aggregation work |
| OS page cache | native | — | Why we mount SSD-backed volumes |

**Invalidation:** deletes and updates bump a per-tenant epoch counter (`epoch:{tenant}`) which is mixed into the cache key. Bumping the epoch invalidates that tenant's entire result cache atomically without scanning keys. Cheap, correct, and avoids serving a deleted document from cache — which is the whole point of ADR-003.

---

## 6. Multi-tenancy and security

1. **Tenant identity comes from a validated JWT claim, never from the request.** The assignment's `GET /search?q=...&tenant={tenantId}` is implemented for compatibility, but the query param is *validated against the token claim and rejected on mismatch* (`403`). Accepting a client-supplied tenant ID would be IDOR-as-a-feature.
2. **One chokepoint.** All OpenSearch queries are constructed by `QueryBuilder.build()`, which takes a `TenantContext` as a required first argument and unconditionally injects the tenant filter. No code path can construct a query without it. This is enforced by a contract test that asserts every generated query body contains the tenant term filter.
3. **Rate limiting** — Redis token bucket per `(tenant_id, endpoint_class)`, Lua-scripted for atomicity. Returns `429` with `Retry-After`. Fails open if Redis is down.
4. **Production additions** (documented, not built): mTLS between services, encryption at rest (dm-crypt / KMS-backed EBS), field-level encryption for sensitive doc bodies, OpenSearch fine-grained access control as defence in depth, audit log of every cross-tenant `403`.

---

## 7. Latency budget

Target: p95 < 500ms. Budget for a cache miss:

| Stage | Budget | Notes |
|---|---|---|
| Auth + rate limit (Redis) | 5ms | |
| Query embedding | 5–30ms | `fastembed` ONNX, in-process. Hard dependency → circuit breaker. |
| BM25 + kNN | 20–80ms | **Issued concurrently.** Cost is `max()`, not the sum. |
| RRF fusion | <1ms | Pure function over ≤200 ranks |
| Hydrate top-10 from OpenSearch `_source` | 5ms | |
| **Total (miss)** | **~35–120ms** | ~4x headroom on the 500ms target |
| **Total (hit)** | **~7ms** | |

**Deliberately excluded: cross-encoder reranking.** It costs 50–200ms and would consume the entire budget at 1000 QPS. It is the right *next* optimisation and is discussed in the production-readiness doc as a top-20-only, cache-fronted addition.

---

## 8. Benchmark plan

Two corpora, because they answer different questions:

| Corpus | Size | Answers |
|---|---|---|
| **Scale** | 1M docs, synthetic/precomputed vectors | p95 under load, memory footprint, shard behaviour |
| **Relevance** | ~20k real docs + 50 judged queries | Does hybrid actually beat BM25? |

**Seed at checkpoints — 100k / 500k / 1M — and measure p95 at each.** HNSW search is roughly logarithmic in corpus size, so the curve extrapolates to a defensible claim about 10M rather than a hand-wave.

**Tenant distribution is deliberately skewed** (power-law, like reality): one whale at 600k docs, a few mid-tenants at 50–100k, a long tail of ~50 tenants with hundreds each. This lets the benchmark demonstrate the **noisy-neighbour effect** — does a small tenant's p95 degrade because the whale shares its shards? — and then show `routing` fixing it. Demonstrating the problem before the fix is the point.

Relevance table for the README:

| Retriever | nDCG@10 | recall@50 | p95 |
|---|---|---|---|
| BM25 only | | | |
| Vector only | | | |
| Hybrid (RRF) | | | |

Sizing at 1M docs, 384 dims, fp32: ~1.5 GB raw vectors + HNSW graph overhead ≈ **3–4 GB**. Docker Desktop's default memory limit will OOM. Either raise it or enable int8 quantization (~4x memory reduction, sub-1% recall loss).

---

## 9. Scaling to 100x

| Bottleneck at 100x | Response |
|---|---|
| Vector memory | int8/int4 quantization; then extract to Qdrant (ADR-002 exit criterion) |
| Index write throughput | More Kafka partitions → more indexer workers. Consumer lag is the autoscale signal. |
| Query throughput | More API replicas (stateless) + more OpenSearch replica shards |
| Embedding cost | Extract `fastembed` into a separate autoscaled GPU service behind the same `Embedder` interface |
| Noisy neighbours | Shard-key routing for whale tenants; dedicated clusters for the top 1% |
| Reindexing | Index aliases: build `docs_v2` in parallel, atomic alias swap. This *is* the blue-green story. |

---

## 10. Interfaces (detail in LLD)

Abstract at the **capability** boundary, not the vendor boundary. An interface with one implementation is a guess; an interface with two is a design.

| Interface | Implementations today | Swappable? |
|---|---|---|
| `Retriever` | `BM25Retriever`, `VectorRetriever`, `HybridRetriever` | Yes — 3 live impls |
| `Fuser` | `RRFFuser`, `WeightedSumFuser` | Yes — 2 live impls |
| `Embedder` | `FastEmbedEmbedder`, `FakeEmbedder` (tests) | Yes |
| `IndexWriter` | `OpenSearchIndexWriter` | 1 impl — thin, justified by the Qdrant exit path |
| `DocumentStore` | Postgres | **Not abstracted.** Postgres is the system of record and always will be. An interface here is ceremony. |

**Seams deliberately not abstracted:** `DocumentStore`, the Kafka client, Redis. Abstracting them would buy nothing and cost readability. Restraint stated out loud.

Every `Retriever` implementation must pass one parametrized **contract test suite** (tenant isolation holds, deleted docs never surface, pagination is stable, empty query is safe). That suite *is* the interface; the ABC is documentation.
