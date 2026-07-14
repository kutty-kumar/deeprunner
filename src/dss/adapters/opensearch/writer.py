"""OpenSearchIndexWriter — the ONLY writer to OpenSearch.

Idempotency is the whole design here (CLAUDE.md invariant 5, HLD §4):

  * `_id` = sha256(tenant_id:doc_id) — deterministic, so a redelivered Kafka message targets
    the same document rather than creating a second one.
  * `version_type=external` with the Postgres `version` column — so a redelivery of an *older*
    event cannot overwrite newer content. OpenSearch rejects it with a 409, which we count as
    a success, because "the newer version is already there" is exactly the outcome we wanted.

Together those two give at-least-once delivery the same observable result as exactly-once,
without pretending to have solved exactly-once.
"""

from __future__ import annotations

from typing import Any

from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import NotFoundError as OSNotFoundError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from dss.domain.errors import IndexWriteError
from dss.domain.models import BulkResult, IndexableDocument, TenantContext, index_id_for
from dss.interfaces.index_writer import IndexWriter
from dss.observability.logging import get_logger
from dss.observability.metrics import INDEXED_COUNTER

log = get_logger(__name__)

# A version conflict is not a failure — it is the idempotency mechanism doing its job.
CONFLICT = 409


class OpenSearchIndexWriter(IndexWriter):
    def __init__(
        self,
        client: AsyncOpenSearch,
        *,
        alias: str,
        index_name: str,
        dimension: int,
        shards: int = 3,
        replicas: int = 1,
    ) -> None:
        self._os = client
        self._alias = alias
        self._index = index_name
        self._dimension = dimension
        self._shards = shards
        self._replicas = replicas

    # --- index lifecycle ---------------------------------------------------

    async def ensure_index(self) -> None:
        """Idempotent. Creates `documents_v1` and points the `documents` alias at it."""
        from dss.adapters.opensearch.mapping import index_body

        if not await self._os.indices.exists(index=self._index):
            await self._os.indices.create(
                index=self._index,
                body=index_body(
                    dimension=self._dimension, shards=self._shards, replicas=self._replicas
                ),
            )
            log.info("index_created", index=self._index)

        if not await self._os.indices.exists_alias(name=self._alias, index=self._index):
            await self._os.indices.put_alias(index=self._index, name=self._alias)
            log.info("alias_created", alias=self._alias, index=self._index)

    # --- writes ------------------------------------------------------------

    @retry(
        retry=retry_if_exception_type(IndexWriteError),
        stop=stop_after_attempt(3),
        wait=wait_exponential_jitter(initial=0.2, max=3.0),
        reraise=True,
    )
    async def bulk_upsert(self, docs: list[IndexableDocument]) -> BulkResult:
        if not docs:
            return BulkResult()

        actions: list[dict[str, Any]] = []
        for doc in docs:
            action: dict[str, Any] = {
                "index": {
                    "_index": self._alias,
                    "_id": doc.index_id,
                    "version": doc.version,
                    "version_type": "external",
                }
            }
            if doc.routing:
                action["index"]["routing"] = doc.routing
            actions.append(action)
            actions.append(
                {
                    "tenant_id": doc.tenant_id,
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "body": doc.body,
                    "metadata": doc.metadata,
                    "embedding": doc.embedding,
                    "created_at": doc.created_at.isoformat(),
                    "version": doc.version,
                }
            )

        try:
            resp = await self._os.bulk(body=actions, refresh=False)
        except Exception as exc:  # transport-level: retryable
            raise IndexWriteError(f"bulk request failed: {exc}") from exc

        return self._interpret(resp)

    def _interpret(self, resp: dict[str, Any]) -> BulkResult:
        result = BulkResult()
        if not resp.get("errors"):
            result.indexed = len(resp.get("items", []))
            INDEXED_COUNTER.labels(outcome="indexed").inc(result.indexed)
            return result

        retryable: list[str] = []
        for item in resp.get("items", []):
            outcome = item.get("index", {})
            status = outcome.get("status", 500)
            doc_id = outcome.get("_id", "?")

            if status < 300:
                result.indexed += 1
                INDEXED_COUNTER.labels(outcome="indexed").inc()
            elif status == CONFLICT:
                # A newer version is already indexed. Idempotent no-op — this is a success.
                result.conflicts += 1
                INDEXED_COUNTER.labels(outcome="conflict").inc()
            elif 400 <= status < 500:
                # Malformed. Retrying will fail identically forever, so it goes to the DLQ
                # rather than blocking the partition behind an infinite retry loop.
                reason = str(outcome.get("error", {}).get("reason", "unknown"))
                result.failed.append((doc_id, reason))
            else:
                retryable.append(doc_id)

        if retryable:
            # Raise so tenacity retries the whole batch. Idempotency is what makes retrying
            # the *entire* batch — including the parts that already succeeded — safe.
            raise IndexWriteError(f"{len(retryable)} docs failed with 5xx", doc_ids=retryable[:5])

        return result

    # --- deletes -----------------------------------------------------------

    async def delete(self, ctx: TenantContext, doc_id: str) -> None:
        """Synchronous (ADR-003). An async delete leaves a window in which a deleted document
        is still returned by search — a data-leak window we are not willing to accept.

        `refresh=True` is deliberate and is the point of the whole method: without it the
        delete is durable but the document stays visible to search until the next refresh
        (up to a second), which is precisely the window we are eliminating.
        """
        try:
            await self._os.delete(
                index=self._alias,
                id=index_id_for(ctx.tenant_id, doc_id),
                routing=ctx.routing,
                refresh=True,
            )
        except OSNotFoundError:
            # Already gone (or never indexed — the doc may still have been `pending`).
            # Delete is idempotent; a 404 here is a successful outcome.
            log.info("index_delete_noop", doc_id=doc_id)
        except Exception as exc:
            raise IndexWriteError(f"index delete failed: {exc}", doc_id=doc_id) from exc
