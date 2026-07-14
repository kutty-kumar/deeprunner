# CLAUDE.md

Distributed multi-tenant document search service. **Read `docs/HLD.md` and `docs/LLD.md` before writing any code.**

## Build order
Follow the phased plan in `LLD.md` §10. Each phase has acceptance criteria. **Do not start a phase until the previous phase's criteria pass.** Run them and show the output.

## Non-negotiable invariants

These are load-bearing. Violating any of them silently breaks the design:

1. **Tenant isolation.** Every OpenSearch query body is built by `QueryBuilder.build(ctx, ...)`. `ctx` is a required first positional argument. If you find yourself constructing a raw query dict anywhere else, stop — that is the bug the whole design exists to prevent.
2. **Tenant identity comes from the JWT claim, never the query param.** `?tenant=` is accepted for assignment compatibility but validated against the token and `403`'d on mismatch.
3. **Pre-filter, never post-filter** on kNN. Post-filtering destroys ANN recall and leaks cross-tenant result counts.
4. **`interfaces/` imports nothing from `adapters/`.** `services/` depends only on `interfaces/`. Adapters are injected in `main.py`. An adapter type in a `services/` type hint means the seam is broken.
5. **Indexing is idempotent.** Doc `_id` = `sha256(f"{tenant_id}:{doc_id}")`, writes use `version_type=external`. Replaying a Kafka message must never duplicate a document.
6. **Deletes are synchronous in both stores.** Async deletes leave a window where a deleted doc is still searchable. Not acceptable in multi-tenant.
7. **Degrade, don't fail.** Embedder or vector leg down → serve lexical-only with `X-Degraded: vector` and a **200**. Only a lexical-leg or Postgres failure returns 503.

## Conventions

- Python 3.12, async everywhere. No sync I/O in a request path.
- `uv` for deps. `ruff` for lint+format. `mypy --strict` on `src/dss/interfaces` and `src/dss/services`.
- Pydantic v2 models at every boundary. No bare dicts crossing a module edge.
- `structlog` — structured JSON logs. **Every log line in a request path carries `tenant_id` and `request_id`.**
- Typed domain errors in `domain/errors.py`, mapped to HTTP in one exception handler. No `HTTPException` raised from `services/`.
- Config via `pydantic-settings` and env vars only. No hardcoded hosts, ports, or secrets.

## Do not

- **Do not use `sentence-transformers`.** Use `fastembed` (ONNX). `sentence-transformers` pulls ~2GB of PyTorch and makes `docker compose up` unusable for a reviewer.
- **Do not use Elasticsearch.** RRF is licence-gated there and returns a hard 403 on self-hosted Basic. We are on OpenSearch.
- **Do not use `from`/`size` pagination.** Use `search_after` cursors. Deep paging kills OpenSearch.
- **Do not add an interface with only one implementation** unless it is listed in LLD §10 as a deliberate seam. An interface with one impl is a guess; with two it is a design. `DocumentStore` is intentionally *not* abstracted — Postgres is the system of record and always will be.
- Do not add a DI container, a service locator, or an abstract factory. Constructor injection in `main.py` is sufficient and reads as competence rather than ceremony.
- Do not skip Phase 6 (benchmarks). The real numbers are the highest-value artifact in the whole submission.

## Testing

- The parametrized retriever contract suite (`tests/contract/`) is the spec. Every `Retriever` implementation must pass it unchanged.
- `testcontainers` for integration tests — no mocking OpenSearch.
- `FakeEmbedder` returns deterministic vectors so relevance tests are reproducible.
