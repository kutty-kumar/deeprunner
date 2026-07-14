"""Redis result cache + query-embedding cache.

**Epoch invalidation** is the load-bearing idea here. Cache keys embed a per-tenant epoch
counter:

    sr:{tenant}:{epoch}:{sha256(normalized_q + filters + page)}

A delete or update does `INCR epoch:{tenant}`. Every existing key for that tenant is now
unreachable — atomically, in O(1), with no key scanning and no tag index. The orphaned entries
age out on their own TTL.

The alternative — `SCAN`ning for `sr:{tenant}:*` and deleting — is O(keyspace) on a shared
Redis, blocks other tenants, and is *not* atomic: a search in flight can repopulate a key you
already deleted. Getting this wrong means serving a deleted document out of cache, which
would quietly undo ADR-003's whole reason for making deletes synchronous.

Every method fails OPEN. Redis is a performance component, not a correctness one: if it is
down we bypass it and serve from OpenSearch. A cache that takes down the API when it dies is
strictly worse than no cache.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import orjson

from dss.domain.models import SearchResult, TenantContext
from dss.observability.logging import get_logger

if TYPE_CHECKING:
    from redis.asyncio import Redis

log = get_logger(__name__)


class RedisCache:
    def __init__(
        self,
        redis: Redis,
        *,
        result_ttl_s: int = 60,
        embedding_ttl_s: int = 86_400,
        tenant_ttl_s: int = 300,
    ) -> None:
        self._r = redis
        self._result_ttl = result_ttl_s
        self._embedding_ttl = embedding_ttl_s
        self._tenant_ttl = tenant_ttl_s

    # --- tenant cache ------------------------------------------------------

    async def get_tenant(self, tenant_id: str) -> TenantContext | None:
        """Cached tenant policy (tier, routing, rate limit).

        This is what keeps Postgres off the search read path. Without it, every single search
        pays a database round trip just to look up a row that changes when an operator
        promotes a tenant — i.e. approximately never — and ADR-005's promise that "Postgres
        down -> search still works" is false, because auth itself would 500.
        """
        try:
            raw = await self._r.get(f"tenant:{tenant_id}")
        except Exception as exc:  # fail open
            log.warning("tenant_cache_get_failed", tenant_id=tenant_id, error=str(exc))
            return None
        if raw is None:
            return None
        try:
            return TenantContext.model_validate(orjson.loads(raw))
        except Exception:
            return None

    async def set_tenant(self, ctx: TenantContext) -> None:
        try:
            await self._r.set(
                f"tenant:{ctx.tenant_id}",
                orjson.dumps(ctx.model_dump(mode="json")),
                ex=self._tenant_ttl,
            )
        except Exception as exc:
            log.warning("tenant_cache_set_failed", tenant_id=ctx.tenant_id, error=str(exc))

    # --- epoch -------------------------------------------------------------

    async def bump_epoch(self, tenant_id: str) -> int:
        """Invalidate this tenant's entire result cache. O(1), atomic, no scanning."""
        epoch = int(await self._r.incr(f"epoch:{tenant_id}"))
        log.info("cache_epoch_bumped", tenant_id=tenant_id, epoch=epoch)
        return epoch

    async def _epoch(self, tenant_id: str) -> int:
        raw = await self._r.get(f"epoch:{tenant_id}")
        return int(raw) if raw else 0

    # --- result cache ------------------------------------------------------

    async def get_results(self, ctx: TenantContext, key: str) -> SearchResult | None:
        try:
            redis_key = await self._result_key(ctx, key)
            raw = await self._r.get(redis_key)
        except Exception as exc:
            log.warning("cache_get_failed_bypassing", error=str(exc))
            return None

        if raw is None:
            return None
        try:
            return SearchResult.model_validate(orjson.loads(raw))
        except Exception as exc:
            # A poisoned or stale-shape entry (e.g. after a deploy that changed the model) must
            # not 500 the request. Treat it as a miss; it will be overwritten.
            log.warning("cache_entry_unreadable", error=str(exc))
            return None

    async def set_results(self, ctx: TenantContext, key: str, result: SearchResult) -> None:
        try:
            redis_key = await self._result_key(ctx, key)
            # cache_hit is a property of THIS response, not of the cached value. Persisting it
            # as True would make every subsequent miss claim to be a hit.
            payload = result.model_copy(update={"cache_hit": False})
            await self._r.set(
                redis_key,
                orjson.dumps(payload.model_dump(mode="json")),
                ex=self._result_ttl,
            )
        except Exception as exc:
            log.warning("cache_set_failed", error=str(exc))

    async def _result_key(self, ctx: TenantContext, key: str) -> str:
        epoch = await self._epoch(ctx.tenant_id)
        digest = hashlib.sha256(key.encode()).hexdigest()[:32]
        return f"sr:{ctx.tenant_id}:{epoch}:{digest}"

    # --- embedding cache ---------------------------------------------------

    async def get_embedding(self, text: str) -> list[float] | None:
        try:
            raw = await self._r.get(self._embedding_key(text))
        except Exception as exc:
            log.warning("embedding_cache_get_failed", error=str(exc))
            return None
        if raw is None:
            return None
        try:
            return list(orjson.loads(raw))
        except Exception:
            return None

    async def set_embedding(self, text: str, vector: list[float]) -> None:
        try:
            await self._r.set(
                self._embedding_key(text), orjson.dumps(vector), ex=self._embedding_ttl
            )
        except Exception as exc:
            log.warning("embedding_cache_set_failed", error=str(exc))

    @staticmethod
    def _embedding_key(text: str) -> str:
        """Deliberately NOT tenant-scoped, and deliberately NOT epoch-scoped.

        The embedding of a string is a property of the string and the model — it is not tenant
        data, and no tenant's documents influence it. Scoping it per tenant would multiply the
        cache footprint by the tenant count and hand every tenant a cold cache for the same
        common queries, which is pure waste. It also must survive an epoch bump: deleting a
        document does not change what "quarterly revenue" means.
        """
        return f"qe:{hashlib.sha256(text.encode()).hexdigest()}"
