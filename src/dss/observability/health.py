"""Dependency probing for /health/ready.

Deliberately NOT in `services/`: readiness is an operational concern about HTTP status codes
and concrete clients, not domain logic. Putting it in services/ would force adapter types into
services/ type hints and break the dependency rule for no benefit.

The severity table (LLD §6 / ADR-005) is the entire point of this module:

    postgres    down -> unavailable (503)   writes are dead
    opensearch  down -> unavailable (503)   BM25 is the floor; there is no fallback below it
    redis       down -> degraded    (200)   bypass cache; rate limiter fails open
    kafka       down -> degraded    (200)   ingest backs up in the outbox; search is unaffected
    embedder    down -> degraded    (200)   lexical-only, X-Degraded: vector

A note on `consumer_lag`: it is the *indexer's* number, not the API's. The API cannot observe
it without joining the consumer group, so it is exported as the `dss_kafka_consumer_lag` gauge
from the indexer's own /metrics endpoint. What the API *can* honestly report is the outbox
backlog — its own view of pipeline health — so that is what it reports here.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from dss.api.health import DependencyHealth, ReadyResponse
from dss.observability.logging import get_logger

if TYPE_CHECKING:
    from opensearchpy import AsyncOpenSearch
    from redis.asyncio import Redis
    from sqlalchemy.ext.asyncio import AsyncEngine

    from dss.interfaces.embedder import Embedder

log = get_logger(__name__)

PROBE_TIMEOUT_S = 2.0

# Dependencies whose loss takes the replica out of rotation. Everything else degrades.
FATAL = frozenset({"postgres", "opensearch"})

Probe = Callable[[], Awaitable[DependencyHealth | None]]


class HealthChecker:
    def __init__(
        self,
        *,
        engine: AsyncEngine,
        opensearch: AsyncOpenSearch,
        redis: Redis | None = None,
        embedder: Embedder | None = None,
        kafka_brokers: str | None = None,
    ) -> None:
        self._engine = engine
        self._os = opensearch
        self._redis = redis
        self._embedder = embedder
        self._kafka_brokers = kafka_brokers

    async def check(self) -> ReadyResponse:
        probes: dict[str, Probe] = {
            "postgres": self._postgres,
            "opensearch": self._opensearch,
            "redis": self._redis_probe,
            "kafka": self._kafka_probe,
            "embedder": self._embedder_probe,
        }
        results = await asyncio.gather(*(self._timed(p) for p in probes.values()))
        deps = dict(zip(probes.keys(), results, strict=True))

        if any(deps[name].status == "down" for name in FATAL):
            status = "unavailable"
        elif any(d.status != "up" for d in deps.values()):
            status = "degraded"
        else:
            status = "ok"

        return ReadyResponse(status=status, dependencies=deps)

    async def _timed(self, probe: Probe) -> DependencyHealth:
        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(probe(), timeout=PROBE_TIMEOUT_S)
        except TimeoutError:
            return DependencyHealth(status="down", detail=f"timeout after {PROBE_TIMEOUT_S}s")
        except Exception as exc:
            return DependencyHealth(status="down", detail=str(exc)[:200])
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        health = result or DependencyHealth(status="up")
        health.latency_ms = elapsed
        return health

    # --- probes ------------------------------------------------------------

    async def _postgres(self) -> DependencyHealth:
        from sqlalchemy import text

        async with self._engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            # Backlog is a nice-to-have, not the liveness signal: before migrations have run
            # the table does not exist, and that must not read as "Postgres is down".
            try:
                backlog = await conn.scalar(
                    text("SELECT count(*) FROM outbox WHERE published_at IS NULL")
                )
            except Exception:
                await conn.rollback()
                return DependencyHealth(status="up", detail="outbox not migrated")
        return DependencyHealth(status="up", outbox_unpublished=int(backlog or 0))

    async def _opensearch(self) -> DependencyHealth:
        info = await self._os.cluster.health()
        colour = str(info.get("status", "red"))
        # A single-node dev cluster is permanently yellow (replicas unassigned). Yellow serves.
        return DependencyHealth(status="down" if colour == "red" else "up", detail=colour)

    async def _redis_probe(self) -> DependencyHealth:
        if self._redis is None:
            return DependencyHealth(status="up", detail="disabled")
        await self._redis.ping()
        return DependencyHealth(status="up")

    async def _kafka_probe(self) -> DependencyHealth:
        """Bootstrap + fetch cluster metadata. Cheap, and it is a real connection rather than
        an assumption. Kafka being down does not stop search — the outbox holds the writes."""
        if not self._kafka_brokers:
            return DependencyHealth(status="up", detail="disabled")

        from aiokafka.client import AIOKafkaClient

        client = AIOKafkaClient(bootstrap_servers=self._kafka_brokers.split(","))
        try:
            await client.bootstrap()
            brokers = len(client.cluster.brokers())
        finally:
            await client.close()
        return DependencyHealth(status="up", detail=f"{brokers} broker(s)")

    async def _embedder_probe(self) -> DependencyHealth:
        if self._embedder is None:
            return DependencyHealth(status="up", detail="not wired")
        if not self._embedder.healthy:
            # Circuit open: degraded, NOT down. We serve lexical-only and return 200.
            return DependencyHealth(status="degraded", circuit="open")
        return DependencyHealth(status="up", circuit="closed")
