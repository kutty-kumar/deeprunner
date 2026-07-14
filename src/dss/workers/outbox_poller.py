"""Outbox poller: Postgres outbox -> Kafka.

    SELECT ... WHERE published_at IS NULL ORDER BY id LIMIT 500 FOR UPDATE SKIP LOCKED
      -> produce to Kafka
      -> UPDATE outbox SET published_at = now()

`SKIP LOCKED` is what makes this safely horizontally scalable: N pollers can run against the
same table and each claims a disjoint set of rows instead of deadlocking or double-publishing.

Ordering: the Kafka message key is `tenant_id`, so all events for one tenant land on the same
partition and stay in order relative to each other. Cross-tenant ordering is meaningless and
we do not pay for it.

Delivery is at-least-once by construction. The publish happens before the `published_at`
update, so a crash between the two republishes the event on restart. That is fine, and it is
*why* the indexer had to be made idempotent rather than merely careful.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import sys
from typing import Any

from aiokafka import AIOKafkaProducer

from dss.adapters.db.engine import create_engine, create_session_factory, session_scope
from dss.adapters.db.repository import OutboxRepository
from dss.config import Settings, get_settings
from dss.observability.logging import configure_logging, get_logger
from dss.observability.metrics import OUTBOX_BACKLOG

log = get_logger(__name__)


class OutboxPoller:
    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._engine = create_engine(settings.postgres_dsn)
        self._sessions = create_session_factory(self._engine)
        self._producer: AIOKafkaProducer | None = None
        self._stop = asyncio.Event()

    async def start(self) -> None:
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self._s.kafka_brokers.split(","),
            value_serializer=lambda v: json.dumps(v).encode(),
            key_serializer=lambda k: k.encode() if k else None,
            # acks=all: the event is only "published" once every in-sync replica has it. With
            # acks=1 a broker failover could lose an event we have already marked published,
            # and that document would silently never be indexed.
            acks="all",
            enable_idempotence=True,
            linger_ms=20,
            compression_type="lz4",
        )
        await self._producer.start()
        log.info("outbox_poller_started", brokers=self._s.kafka_brokers, topic=self._s.kafka_topic)

    async def stop(self) -> None:
        self._stop.set()
        if self._producer:
            await self._producer.stop()
        await self._engine.dispose()
        log.info("outbox_poller_stopped")

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                published = await self.drain_once()
            except Exception as exc:
                # A poller that dies on a transient Postgres blip stops the whole pipeline.
                # Log, back off, keep going.
                log.error("outbox_poll_failed", error=str(exc))
                await self._sleep(2.0)
                continue

            # Only idle when there was nothing to do. A full batch means there is a backlog,
            # so loop straight back round rather than sleeping through it.
            if published < self._s.outbox_poll_batch:
                await self._sleep(self._s.outbox_poll_interval_s)

    async def drain_once(self) -> int:
        assert self._producer is not None

        async with session_scope(self._sessions) as session:
            repo = OutboxRepository(session)
            # The row lock is held for the lifetime of this transaction, which is what stops a
            # second poller publishing the same events while we are mid-send.
            rows = await repo.claim_batch(self._s.outbox_poll_batch)
            if not rows:
                OUTBOX_BACKLOG.set(0)
                return 0

            futures = []
            for row in rows:
                payload: dict[str, Any] = dict(row.payload)
                payload.setdefault("event_type", row.event_type)
                futures.append(
                    await self._producer.send(
                        self._s.kafka_topic,
                        value=payload,
                        key=row.tenant_id,  # same tenant -> same partition -> ordered
                    )
                )

            # Wait for the broker to ACK every message BEFORE marking them published. Marking
            # first and sending after would drop events on a crash — the one thing the outbox
            # pattern exists to prevent.
            await asyncio.gather(*futures)
            await repo.mark_published([r.id for r in rows])

            backlog = await repo.backlog()

        OUTBOX_BACKLOG.set(backlog)
        log.info("outbox_published", count=len(rows), backlog=backlog)
        return len(rows)

    async def _sleep(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)


async def main() -> int:
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.log_json)

    poller = OutboxPoller(settings)
    await poller.start()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(poller.stop()))

    try:
        await poller.run()
    finally:
        await poller.stop()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
