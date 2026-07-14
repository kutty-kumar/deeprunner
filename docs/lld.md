# Low-Level Design — Distributed Document Search Service

> Implementation spec. Read `HLD.md` first for the *why*; this document is the *what*.
> Written to be executed by an agentic coding tool. Each phase in §10 has explicit acceptance criteria — do not proceed to the next phase until the current one's criteria pass.

---

## 1. Stack

| Concern | Choice | Notes |
|---|---|---|
| Language | Python 3.12 | |
| API | FastAPI + `uvicorn` | async throughout |
| Validation | Pydantic v2 | |
| DB | PostgreSQL 16, SQLAlchemy 2.0 async + `asyncpg` | |
| Migrations | Alembic | |
| Search | OpenSearch 2.x, `opensearch-py` (`AsyncOpenSearch`) | **not** Elasticsearch — see ADR-001 |
| Queue | Redpanda (Kafka API), `aiokafka` | single container, no ZooKeeper |
| Cache | Redis 7, `redis.asyncio` | |
| Embeddings | `fastembed`, `BAAI/bge-small-en-v1.5` (384 dim) | ONNX, CPU, ~50MB. **Do not use `sentence-transformers`** — pulls ~2GB of PyTorch. |
| Resilience | `tenacity` (retry), `pybreaker` (circuit breaker) | |
| Observability | `structlog`, `prometheus-fastapi-instrumentator`, OpenTelemetry | |
| Tests | `pytest`, `pytest-asyncio`, `testcontainers` | |
| Eval | `ranx` (nDCG, recall) | |
| Load test | `k6` | |
| Packaging | `uv` | fast, lockfile-based |

---

## 2. Repository layout

```
.
├── docker-compose.yml
├── pyproject.toml
├── CLAUDE.md
├── README.md
├── docs/{HLD.md,LLD.md,PRODUCTION_READINESS.md,EXPERIENCE.md}
├── alembic/
├── src/dss/
│   ├── main.py                  # FastAPI app factory, lifespan, DI wiring
│   ├── config.py                # pydantic-settings; all config via env
│   ├── api/
│   │   ├── deps.py              # get_tenant_context, rate_limit, auth
│   │   ├── documents.py         # POST /documents, GET/DELETE /documents/{id}
│   │   ├── search.py            # GET /search
│   │   └── health.py            # /health/live, /health/ready
│   ├── domain/
│   │   ├── models.py            # Document, SearchHit, RankedList, TenantContext
│   │   └── errors.py            # typed domain errors -> HTTP mapping
│   ├── interfaces/              # ← the seams. ABCs only, zero imports of adapters.
│   │   ├── retriever.py         # Retriever
│   │   ├── fuser.py             # Fuser
│   │   ├── embedder.py          # Embedder
│   │   └── index_writer.py      # IndexWriter
│   ├── adapters/
│   │   ├── opensearch/
│   │   │   ├── client.py
│   │   │   ├── mapping.py       # index mapping + settings
│   │   │   ├── query_builder.py # ← THE tenant chokepoint
│   │   │   ├── bm25.py          # BM25Retriever
│   │   │   ├── vector.py        # VectorRetriever
│   │   │   └── writer.py        # OpenSearchIndexWriter
│   │   ├── fusion/
│   │   │   ├── rrf.py           # RRFFuser
│   │   │   └── weighted.py      # WeightedSumFuser
│   │   ├── embedding/
│   │   │   ├── fastembed.py     # FastEmbedEmbedder (+ pybreaker)
│   │   │   └── fake.py          # FakeEmbedder — deterministic, for tests
│   │   ├── cache/redis_cache.py
│   │   ├── ratelimit/token_bucket.py  # + token_bucket.lua
│   │   └── db/{models.py,repository.py,outbox.py}
│   ├── services/
│   │   ├── search_service.py    # HybridRetriever lives here (composes BM25 + Vector + Fuser)
│   │   └── document_service.py
│   └── workers/
│       ├── outbox_poller.py     # Postgres outbox -> Kafka
│       └── indexer.py           # Kafka -> embed -> OpenSearch bulk
├── tests/
│   ├── contract/test_retriever_contract.py   # ← parametrized over ALL Retriever impls
│   ├── unit/
│   └── integration/
├── bench/
│   ├── seed.py                  # checkpointed seeding, skewed tenant distribution
│   ├── search.js                # k6 profile, ramp to 1000 QPS
│   └── relevance.py             # nDCG@10 / recall@50 per retriever -> markdown table
└── scripts/{curl-examples.sh, postman_collection.json}
```

**Dependency rule:** `interfaces/` imports nothing from `adapters/`. `services/` depends only on `interfaces/`. Adapters are injected in `main.py`. If an adapter type appears in a `services/` type hint, the seam is broken.

---

## 3. Data model

### 3.1 PostgreSQL (system of record)

```sql
CREATE TABLE tenants (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    tier          TEXT NOT NULL DEFAULT 'standard',   -- 'standard' | 'whale'
    routing_key   TEXT,                                -- non-null for whales -> dedicated shards
    rate_limit_rps INT NOT NULL DEFAULT 50,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       TEXT NOT NULL REFERENCES tenants(id),
    title           TEXT NOT NULL,
    body            TEXT NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}',
    version         BIGINT NOT NULL DEFAULT 1,      -- -> OpenSearch external version
    indexing_status TEXT NOT NULL DEFAULT 'pending', -- pending | indexed | failed
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX idx_documents_tenant ON documents(tenant_id);

-- Transactional outbox. Written in the SAME transaction as the document.
CREATE TABLE outbox (
    id           BIGSERIAL PRIMARY KEY,
    aggregate_id UUID NOT NULL,
    tenant_id    TEXT NOT NULL,
    event_type   TEXT NOT NULL,        -- 'document.upserted' | 'document.deleted'
    payload      JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    published_at TIMESTAMPTZ            -- NULL = unpublished
);
CREATE INDEX idx_outbox_unpublished ON outbox(id) WHERE published_at IS NULL;
```

The partial index on `published_at IS NULL` is what keeps the outbox poller's `SELECT ... FOR UPDATE SKIP LOCKED` cheap as the table grows.

### 3.2 OpenSearch index

Index name: `documents_v1`. **Always accessed through the alias `documents`** — never by concrete name. The alias is what makes blue-green reindexing a two-line atomic swap.

```python
SETTINGS = {
    "index": {
        "knn": True,
        "number_of_shards": 3,
        "number_of_replicas": 1,
        "refresh_interval": "1s",   # set to -1 during bulk seed, restore after
    }
}

MAPPING = {
    "properties": {
        "tenant_id": {"type": "keyword"},
        "doc_id":    {"type": "keyword"},
        "title":     {"type": "text", "analyzer": "english",
                      "fields": {"kw": {"type": "keyword"}}},
        "body":      {"type": "text", "analyzer": "english"},
        "metadata":  {"type": "object", "enabled": True},
        "embedding": {
            "type": "knn_vector",
            "dimension": 384,
            "method": {
                "name": "hnsw",
                "space_type": "cosinesimil",
                "engine": "lucene",
                "parameters": {"ef_construction": 128, "m": 16},
            },
        },
        "created_at": {"type": "date"},
        "version":    {"type": "long"},
    }
}
```

- Doc `_id` = `sha256(f"{tenant_id}:{doc_id}")` — deterministic, so redelivery overwrites rather than duplicates.
- Writes use `version_type=external` with the Postgres `version` column. An out-of-order redelivery of an older version is rejected by OpenSearch with a 409, which the consumer treats as success (idempotent no-op).
- Whale tenants pass `routing=<tenants.routing_key>` on both write and search.

---

## 4. Interfaces

```python
# interfaces/retriever.py
from abc import ABC, abstractmethod
from dss.domain.models import RankedList, SearchQuery, TenantContext

class Retriever(ABC):
    """Returns a ranked list of doc ids + scores. MUST enforce tenant isolation."""

    @abstractmethod
    async def retrieve(
        self, ctx: TenantContext, query: SearchQuery, k: int
    ) -> RankedList: ...

    @property
    @abstractmethod
    def name(self) -> str: ...
```

```python
# interfaces/fuser.py
class Fuser(ABC):
    @abstractmethod
    def fuse(self, lists: list[RankedList], k: int) -> RankedList: ...
```

```python
# interfaces/embedder.py
class Embedder(ABC):
    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]: ...

    @property
    @abstractmethod
    def dimension(self) -> int: ...
```

```python
# interfaces/index_writer.py
class IndexWriter(ABC):
    @abstractmethod
    async def bulk_upsert(self, docs: list[IndexableDocument]) -> BulkResult: ...

    @abstractmethod
    async def delete(self, ctx: TenantContext, doc_id: str) -> None: ...
```

### RRF

```python
# adapters/fusion/rrf.py — pure function, unit-testable, no I/O
class RRFFuser(Fuser):
    def __init__(self, rank_constant: int = 60):
        self.k = rank_constant

    def fuse(self, lists: list[RankedList], k: int) -> RankedList:
        scores: dict[str, float] = defaultdict(float)
        for rl in lists:
            for rank, hit in enumerate(rl.hits, start=1):
                scores[hit.doc_id] += 1.0 / (self.k + rank)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return RankedList(hits=[Hit(doc_id=d, score=s) for d, s in ranked])
```

Rank-based, so no score normalisation is needed. BM25 scores are unbounded; cosine is bounded to [0,2]. Naive summation lets BM25 bully the vector signal — that failure mode is well documented and RRF sidesteps it entirely.

### HybridRetriever (in `services/`, composes the others)

```python
class HybridRetriever(Retriever):
    def __init__(self, lexical: Retriever, vector: Retriever, fuser: Fuser,
                 vector_timeout_ms: int = 150):
        ...

    async def retrieve(self, ctx, query, k) -> RankedList:
        lex_task = self.lexical.retrieve(ctx, query, k * 5)
        vec_task = self._vector_with_breaker(ctx, query, k * 5)

        lex, vec = await asyncio.gather(lex_task, vec_task, return_exceptions=True)

        if isinstance(lex, Exception):
            raise LexicalRetrievalError from lex     # BM25 is the floor. Fail.

        if isinstance(vec, Exception):
            log.warning("vector_leg_degraded", error=str(vec))
            DEGRADED_COUNTER.labels(leg="vector").inc()
            return lex                                # ADR-005: degrade, don't fail

        return self.fuser.fuse([lex, vec], k)
```

`k * 5` over-fetch: RRF needs enough depth in each list for the fusion to have anything to work with. `rank_window_size` in engine-native RRF plays the same role.

---

## 5. The tenant chokepoint

**Every** OpenSearch query body is produced here. Nowhere else.

```python
# adapters/opensearch/query_builder.py
class QueryBuilder:
    @staticmethod
    def build(ctx: TenantContext, *, must: list[dict] | None = None,
              knn: dict | None = None, size: int = 10) -> dict:
        """ctx is a REQUIRED first positional arg. There is no way to omit it."""
        tenant_filter = {"term": {"tenant_id": ctx.tenant_id}}
        body = {
            "size": size,
            "query": {"bool": {"must": must or [], "filter": [tenant_filter]}},
            "_source": ["doc_id", "title", "metadata", "created_at"],
        }
        if knn:
            # PRE-filter. Post-filtering an ANN query destroys recall and leaks counts.
            body["query"]["bool"]["must"] = [{
                "knn": {"embedding": {**knn, "filter": {"bool": {"filter": [tenant_filter]}}}}
            }]
        return body
```

Enforced by `tests/contract/test_query_builder.py`: property-based test asserting that *every* body produced by `QueryBuilder.build` contains the tenant term filter, for arbitrary inputs.

### Tenant resolution

```python
# api/deps.py
async def get_tenant_context(
    authorization: str = Header(...),
    tenant: str | None = Query(None),   # assignment's query param
) -> TenantContext:
    claims = verify_jwt(authorization)          # HS256 w/ shared secret for the prototype
    tenant_from_token = claims["tenant_id"]

    # The assignment specifies ?tenant=. We accept it, but it is NOT authoritative.
    if tenant is not None and tenant != tenant_from_token:
        AUDIT.warning("cross_tenant_attempt", claimed=tenant, actual=tenant_from_token)
        raise HTTPException(403, "tenant mismatch")

    return TenantContext(tenant_id=tenant_from_token, tier=..., routing_key=...)
```

---

## 6. API contracts

### `POST /documents` → `202 Accepted`

```jsonc
// Request
{ "title": "Q3 revenue report", "body": "…", "metadata": {"dept": "finance"} }

// 202 — durable, NOT yet searchable (ADR-003)
{
  "id": "3f1a…",
  "indexing_status": "pending",
  "links": { "self": "/documents/3f1a…" }
}
```

`201` would be a lie: the document is not yet in the search index. `202` + `indexing_status` is the honest contract.

### `GET /search?q=…&tenant=…&size=10&cursor=…` → `200`

```jsonc
{
  "hits": [
    { "id": "3f1a…", "title": "Q3 revenue report", "score": 0.0312,
      "highlights": ["…<em>revenue</em> grew 12%…"], "metadata": {"dept": "finance"} }
  ],
  "total": 143,
  "took_ms": 41,
  "degraded": null,          // "vector" when the semantic leg is circuit-broken
  "cursor": "eyJzb3J0Ijp…"   // search_after, NOT from/size — deep paging kills OpenSearch
}
```

Response headers: `X-Cache: HIT|MISS`, `X-Degraded: vector` (when applicable), `X-RateLimit-Remaining`.

### `GET /documents/{id}` → `200`
Reads **Postgres**, not OpenSearch. Strongly consistent (§4 of HLD). `404` if not found *or* if it belongs to another tenant — never `403`, which would confirm existence.

### `DELETE /documents/{id}` → `204`
Synchronous in both stores, then bump `epoch:{tenant}` in Redis to invalidate cached results.

### `GET /health/ready` → `200 | 503`

```jsonc
{
  "status": "degraded",
  "dependencies": {
    "postgres":   {"status": "up",   "latency_ms": 2},
    "opensearch": {"status": "up",   "latency_ms": 8},
    "redis":      {"status": "up",   "latency_ms": 1},
    "kafka":      {"status": "up",   "consumer_lag": 412},
    "embedder":   {"status": "down", "circuit": "open"}
  }
}
```

`degraded` (embedder down, lexical still serving) returns **200** — the service is usable. Only a lexical-leg or Postgres failure returns `503`. Getting this distinction right is the difference between a load balancer that helps and one that black-holes a working service.

---

## 7. Workers

### Outbox poller
Loop: `SELECT … WHERE published_at IS NULL ORDER BY id LIMIT 500 FOR UPDATE SKIP LOCKED` → produce to Kafka (key = `tenant_id`, so a tenant's events stay ordered within a partition) → `UPDATE outbox SET published_at = now()`. `SKIP LOCKED` lets you run N pollers safely.

### Indexer
```
consume batch (max 256 msgs / 500ms linger)
  → dedupe by (tenant_id, doc_id) keeping highest version
  → embed titles+bodies in ONE batched call    ← the whole reason for batching
  → bulk upsert with version_type=external
  → on 409 (stale version): treat as success, it's an idempotent no-op
  → on 4xx (malformed): -> documents.dlq, do NOT block the partition
  → on 5xx: tenacity retry w/ exponential backoff + jitter, then DLQ
  → UPDATE documents SET indexing_status='indexed'
  → commit offsets ONLY after the bulk write succeeds  (at-least-once)
```

Batched embedding is not an optimisation, it is the design. Per-document embedding calls make 1M docs take hours; batches of 256 make it minutes.

**Autoscale signal:** Kafka consumer lag. Export it as a Prometheus gauge.

---

## 8. Rate limiting

Redis token bucket, Lua-scripted for atomicity (check-and-decrement must not race):

```lua
-- token_bucket.lua  KEYS[1]=bucket  ARGV={rate, capacity, now, requested}
local b = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens   = tonumber(b[1]) or tonumber(ARGV[2])
local last     = tonumber(b[2]) or tonumber(ARGV[3])
local elapsed  = math.max(0, tonumber(ARGV[3]) - last)
tokens = math.min(tonumber(ARGV[2]), tokens + elapsed * tonumber(ARGV[1]))
if tokens < tonumber(ARGV[4]) then
  return {0, tokens}
end
tokens = tokens - tonumber(ARGV[4])
redis.call('HMSET', KEYS[1], 'tokens', tokens, 'ts', ARGV[3])
redis.call('EXPIRE', KEYS[1], 3600)
return {1, tokens}
```

Key: `rl:{tenant_id}:{endpoint_class}`. Rate from `tenants.rate_limit_rps`. **Fails open** if Redis is unreachable — a rate limiter that takes down the API when it dies is worse than no rate limiter.

---

## 9. Testing

### The contract suite (this is the important one)

```python
# tests/contract/test_retriever_contract.py
@pytest.fixture(params=["bm25", "vector", "hybrid"])
def retriever(request, os_client, fake_embedder) -> Retriever: ...

class TestRetrieverContract:
    async def test_never_returns_other_tenants_documents(self, retriever): ...
    async def test_deleted_documents_never_surface(self, retriever): ...
    async def test_empty_query_does_not_explode(self, retriever): ...
    async def test_pagination_is_stable_across_calls(self, retriever): ...
    async def test_respects_k(self, retriever): ...
```

**Any new `Retriever` (e.g. a future `QdrantVectorRetriever`) must pass this suite unchanged.** That is what makes the "we can swap to Qdrant" claim in the HLD credible rather than aspirational. The suite is the interface; the ABC is documentation.

### Relevance eval
`bench/relevance.py`: 50 golden queries with judged relevant doc ids → runs each retriever → `ranx` → prints the nDCG@10 / recall@50 markdown table straight into the README. This is what turns "swap if there's a win" from a vibe into a measurement.

---

## 10. Build plan — phased, with acceptance criteria

> Execute in order. Do not start a phase until the previous phase's criteria pass.

**Phase 0 — Skeleton**
`docker-compose.yml` (postgres, opensearch, redis, redpanda, api, indexer), `pyproject.toml`, config, structlog, `/health/live`.
✅ `docker compose up` → all containers healthy → `curl /health/live` returns 200.

**Phase 1 — Write path (sync)**
Alembic migrations, `documents` + `outbox` tables, `POST /documents` writing both in one transaction, `GET /documents/{id}`, `DELETE /documents/{id}`.
✅ POST → 202 with `indexing_status: pending`; GET by id returns it; a row exists in `outbox` with `published_at IS NULL`.

**Phase 2 — Async pipeline**
Outbox poller, indexer worker, OpenSearch mapping + alias, `FastEmbedEmbedder`, batched embedding, idempotent bulk write, DLQ.
✅ POST a doc → within 5s `indexing_status` flips to `indexed` and it is present in OpenSearch. **Replay the same Kafka message 3x → still exactly one OpenSearch doc.**

**Phase 3 — Search**
`QueryBuilder` (chokepoint), `BM25Retriever`, `VectorRetriever`, `RRFFuser`, `HybridRetriever` with `asyncio.gather` + circuit breaker, `GET /search`, highlighting.
✅ Search returns fused results. **Kill the embedder → search still returns lexical results with `X-Degraded: vector` and a 200, not a 503.**

**Phase 4 — Cross-cutting**
Redis result cache + epoch invalidation, query-embedding cache, token-bucket rate limiting, JWT tenant resolution + mismatch `403`, full `/health/ready`.
✅ Second identical search → `X-Cache: HIT`. DELETE a doc → next search does not return it (epoch bump worked). Request with tenant B's token but `?tenant=A` → **403**.

**Phase 5 — Tests**
Parametrized retriever contract suite, `QueryBuilder` property test, RRF unit tests, integration tests with `testcontainers`.
✅ All three retrievers pass the same contract suite. Coverage on `services/` and `adapters/fusion/` > 80%.

**Phase 6 — Benchmarks (do not skip — this is bonus-point territory)**
`bench/seed.py` with checkpointed seeding (100k/500k/1M) and skewed tenant distribution; `bench/search.js` k6 ramp to 1000 QPS; `bench/relevance.py` nDCG table.
✅ README contains a real p95-vs-corpus-size table and a real nDCG table with your own numbers.

**Phase 7 — Bonus**
Fuzzy (`fuzziness: AUTO` on the BM25 leg), facets (`terms` aggregation on `metadata.*`), blue-green reindex script demonstrating the alias swap.

---

## 11. Config (all via env)

```
DSS_POSTGRES_DSN, DSS_OPENSEARCH_URL, DSS_REDIS_URL, DSS_KAFKA_BROKERS
DSS_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
DSS_EMBEDDING_DIM=384
DSS_VECTOR_TIMEOUT_MS=150
DSS_FUSER=rrf                  # rrf | weighted   <- the swap is a config change
DSS_RRF_RANK_CONSTANT=60
DSS_CACHE_TTL_S=60
DSS_JWT_SECRET
DSS_INDEX_ALIAS=documents
```

`DSS_FUSER` being a config toggle is the point: the interfaces exist so an experiment is an env var, not a refactor.
