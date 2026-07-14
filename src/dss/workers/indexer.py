"""Indexer: Kafka -> embed -> OpenSearch bulk. The only writer to OpenSearch.

Per LLD §7:

    consume batch (max 256 msgs / 500ms linger)
      -> dedupe by (tenant_id, doc_id) keeping highest version
      -> embed titles+bodies in ONE batched call     <- the whole reason for batching
      -> bulk upsert with version_type=external
      -> on 409 (stale version): success, idempotent no-op
      -> on 4xx (malformed):     -> documents.dlq, do NOT block the partition
      -> on 5xx:                 tenacity retry w/ backoff+jitter, then DLQ
      -> UPDATE documents SET indexing_status='indexed'
      -> commit offsets ONLY after the bulk write succeeds   (at-least-once)

`enable_auto_commit=False` is load-bearing. Auto-commit would acknowledge messages on a timer,
independently of whether we actually indexed them — turning at-least-once into at-most-once and
silently losing documents on a crash. We commit after the write, so a crash replays the batch,
which idempotency makes harmless.

Batched embedding is the design, not an optimisation: per-document calls make 1M docs take
hours; batches of 256 make it minutes.
"""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from datetime import UTC, datetime
from typing import Any

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer, TopicPartition
from prometheus_client import start_http_server

from dss.adapters.db.engine import create_engine, create_session_factory, session_scope
from dss.adapters.db.repository import EVENT_DELETED, DocumentRepository
from dss.adapters.embedding.fastembed import FastEmbedEmbedder
from dss.adapters.opensearch.client import create_opensearch
from dss.adapters.opensearch.writer import OpenSearchIndexWriter
from dss.config import Settings, get_settings
from dss.domain.errors import EmbeddingError, IndexWriteError
from dss.domain.models import IndexableDocument, IndexingStatus, TenantContext, Tier
from dss.interfaces.embedder import Embedder
from dss.interfaces.index_writer import IndexWriter
from dss.observability.logging import configure_logging, get_logger
from dss.observability.metrics import CONSUMER_LAG, INDEXED_COUNTER

log = get_logger(__name__)

METRICS_PORT = 8001


class Indexer:
    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder,
        writer: IndexWriter,
    ) -> None:
        self._s = settings
        self._embedder = embedder
        self._writer = writer
        self._engine = create_engine(settings.postgres_dsn)
        self._sessions = create_session_factory(self._engine)
        self._consumer: AIOKafkaConsumer | None = None
        self._dlq: AIOKafkaProducer | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        await self._writer.ensure_index()

        self._consumer = AIOKafkaConsumer(
            self._s.kafka_topic,
            bootstrap_servers=self._s.kafka_brokers.split(","),
            group_id=self._s.kafka_consumer_group,
            value_deserializer=lambda v: json.loads(v.decode()),
            # See the module docstring: manual commit is what keeps this at-least-once.
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            max_poll_records=self._s.indexer_batch_max,
        )
        self._dlq = AIOKafkaProducer(
            bootstrap_servers=self._s.kafka_brokers.split(","),
            value_serializer=lambda v: json.dumps(v).encode(),
            acks="all",
        )
        await self._consumer.start()
        await self._dlq.start()
        log.info("indexer_started", topic=self._s.kafka_topic, group=self._s.kafka_consumer_group)

    async def stop(self) -> None:
        self._stop.set()
        if self._consumer:
            await self._consumer.stop()
        if self._dlq:
            await self._dlq.stop()
        await self._engine.dispose()
        log.info("indexer_stopped")

    async def run(self) -> None:
        assert self._consumer is not None
        while not self._stop.is_set():
            batches = await self._consumer.getmany(
                timeout_ms=self._s.indexer_linger_ms,
                max_records=self._s.indexer_batch_max,
            )
            if not batches:
                continue

            events = [msg.value for msgs in batches.values() for msg in msgs]
            try:
                await self.process(events)
            except Exception as exc:
                # Do NOT commit. The batch replays; idempotency makes the replay safe. The
                # alternative — commit anyway — would silently drop documents on every blip.
                log.error("indexer_batch_failed_will_retry", error=str(exc), count=len(events))
                await asyncio.sleep(2.0)
                continue

            await self._consumer.commit()
            await self._report_lag(batches)

    # --- the pipeline ------------------------------------------------------

    async def process(self, events: list[dict[str, Any]]) -> None:
        """Idempotent by construction: safe to call with the same events any number of times."""
        if not events:
            return

        upserts, deletes = self._dedupe(events)

        for ctx, doc_id in deletes:
            await self._writer.delete(ctx, doc_id)
        if deletes:
            log.info("indexer_deleted", count=len(deletes))

        if not upserts:
            return

        docs = await self._embed(upserts)
        if not docs:
            return

        try:
            result = await self._writer.bulk_upsert(docs)
        except IndexWriteError:
            raise  # 5xx after retries: let run() replay the batch rather than lose it

        if result.failed:
            # Malformed documents. Retrying is pointless — they will fail identically forever —
            # and blocking the partition on them would stall every other tenant behind one bad
            # payload. Park them in the DLQ and move on.
            failed_ids = {doc_id for doc_id, _ in result.failed}
            for doc in docs:
                if doc.index_id in failed_ids:
                    reason = next(r for i, r in result.failed if i == doc.index_id)
                    await self._to_dlq(doc, reason)
            await self._mark([d for d in docs if d.index_id in failed_ids], IndexingStatus.FAILED)

        ok = [d for d in docs if d.index_id not in {i for i, _ in result.failed}]
        await self._mark(ok, IndexingStatus.INDEXED)

        log.info(
            "indexer_batch_done",
            indexed=result.indexed,
            conflicts=result.conflicts,  # stale redeliveries — successful no-ops
            failed=len(result.failed),
        )

    def _dedupe(
        self, events: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[tuple[TenantContext, str]]]:
        """Collapse a batch to one event per (tenant_id, doc_id), keeping the highest version.

        Without this, a document updated five times inside one poll window gets embedded five
        times — and embedding is by far the most expensive thing in this loop. A delete always
        wins over an upsert for the same key regardless of version: resurrecting a deleted
        document because an older upsert sorted last would be a data-leak bug.
        """
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        deleted: set[tuple[str, str]] = set()

        for ev in events:
            tenant_id = ev.get("tenant_id")
            doc_id = ev.get("doc_id")
            if not tenant_id or not doc_id:
                # NOT `event=`: structlog reserves that key for the log message itself, and
                # passing it as a kwarg raises TypeError — which would crash the indexer on the
                # exact malformed payload this branch exists to survive.
                log.warning("indexer_skipping_malformed_event", payload=str(ev)[:200])
                continue

            key = (str(tenant_id), str(doc_id))
            if ev.get("event_type") == EVENT_DELETED:
                deleted.add(key)
                latest.pop(key, None)
                continue

            if key in deleted:
                continue  # a delete for this doc is in the same batch; do not resurrect it

            prev = latest.get(key)
            if prev is None or int(ev.get("version", 1)) >= int(prev.get("version", 1)):
                latest[key] = ev

        deletes = [(self._ctx(tid, None), did) for tid, did in deleted]
        return list(latest.values()), deletes

    async def _embed(self, events: list[dict[str, Any]]) -> list[IndexableDocument]:
        # ONE call for the whole batch. This is the line the batching exists for.
        texts = [f"{ev.get('title', '')}\n\n{ev.get('body', '')}" for ev in events]
        try:
            vectors = await self._embedder.embed(texts)
        except EmbeddingError as exc:
            # On the WRITE path there is no lexical fallback to degrade to — a document indexed
            # without an embedding is invisible to the vector leg forever, and nothing would
            # ever come back to fix it. Fail the batch and let it replay.
            log.error("indexer_embedding_failed", error=str(exc), count=len(events))
            raise

        docs: list[IndexableDocument] = []
        for ev, vec in zip(events, vectors, strict=True):
            docs.append(
                IndexableDocument(
                    tenant_id=str(ev["tenant_id"]),
                    doc_id=str(ev["doc_id"]),
                    title=str(ev.get("title", "")),
                    body=str(ev.get("body", "")),
                    metadata=ev.get("metadata") or {},
                    embedding=vec,
                    version=int(ev.get("version", 1)),
                    created_at=_parse_ts(ev.get("created_at")),
                    routing=ev.get("routing"),
                )
            )
        return docs

    async def _mark(self, docs: list[IndexableDocument], status: IndexingStatus) -> None:
        if not docs:
            return
        async with session_scope(self._sessions) as session:
            repo = DocumentRepository(session)
            for doc in docs:
                await repo.mark_indexed(doc.tenant_id, doc.doc_id, status, doc.version)

    async def _to_dlq(self, doc: IndexableDocument, reason: str) -> None:
        assert self._dlq is not None
        await self._dlq.send_and_wait(
            self._s.kafka_dlq_topic,
            value={
                "tenant_id": doc.tenant_id,
                "doc_id": doc.doc_id,
                "version": doc.version,
                "reason": reason,
                "failed_at": datetime.now(UTC).isoformat(),
            },
            key=doc.tenant_id.encode(),
        )
        INDEXED_COUNTER.labels(outcome="dlq").inc()
        log.error("indexer_dlq", doc_id=doc.doc_id, tenant_id=doc.tenant_id, reason=reason)

    async def _report_lag(self, batches: dict[TopicPartition, list[Any]]) -> None:
        """Consumer lag is the autoscale signal (LLD §7). Export it, or the indexer silently
        falls behind and the only symptom anyone notices is 'search feels stale'."""
        assert self._consumer is not None
        for tp in batches:
            try:
                end = (await self._consumer.end_offsets([tp]))[tp]
                position = await self._consumer.position(tp)
                CONSUMER_LAG.labels(topic=tp.topic, partition=str(tp.partition)).set(
                    max(0, end - position)
                )
            except Exception as exc:
                log.warning("lag_probe_failed", partition=tp.partition, error=str(exc))

    def _ctx(self, tenant_id: str, routing: str | None) -> TenantContext:
        return TenantContext(
            tenant_id=tenant_id,
            tier=Tier.WHALE if routing else Tier.STANDARD,
            routing_key=routing,
        )


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.now(UTC)


async def main() -> int:
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.log_json)

    # Prometheus scrape target. Consumer lag lives here — it is what you autoscale on.
    start_http_server(METRICS_PORT)

    embedder = FastEmbedEmbedder(
        settings.embedding_model,
        dimension=settings.embedding_dim,
        # The indexer is a batch job with no user waiting and no lexical fallback:
        # a 250ms read-path deadline here would DLQ perfectly good documents.
        timeout_s=settings.indexer_embedder_timeout_s,
        fail_max=settings.embedder_breaker_fail_max,
        reset_timeout_s=settings.embedder_breaker_reset_s,
        max_workers=settings.embedder_threads,
    )
    embedder.load()

    opensearch = create_opensearch(settings.opensearch_url)
    writer = OpenSearchIndexWriter(
        opensearch,
        alias=settings.index_alias,
        index_name=settings.index_name,
        dimension=settings.embedding_dim,
        shards=settings.index_shards,
        replicas=settings.index_replicas,
    )

    indexer = Indexer(settings, embedder=embedder, writer=writer)
    await indexer.start()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(indexer.stop()))

    try:
        await indexer.run()
    finally:
        await indexer.stop()
        await embedder.aclose()
        await opensearch.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
