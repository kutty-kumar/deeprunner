"""Document write path.

Asymmetric on purpose (ADR-003):

  * WRITE is async. POST commits document + outbox in one transaction and returns 202. The
    document is durable but not yet searchable, and `indexing_status: pending` says so. A 201
    would be a lie.
  * DELETE is synchronous in BOTH stores. Deletes are rare and cheap, and an async delete
    leaves a window in which a deleted document is still returned by search. In a
    multi-tenant product that window is a data leak, not a latency optimisation.

Raises typed domain errors. Never raises HTTPException — that mapping happens in exactly one
place, in the API layer.
"""

from __future__ import annotations

from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from dss.adapters.db.engine import session_scope
from dss.adapters.db.repository import DocumentRepository
from dss.domain.errors import NotFoundError
from dss.domain.models import Document, TenantContext
from dss.interfaces.index_writer import IndexWriter
from dss.observability.logging import get_logger

log = get_logger(__name__)


class CacheInvalidator(Protocol):
    """Structural type for the one cache operation this service actually needs.

    The service must not depend on the Redis adapter — it depends on the *capability* of
    invalidating a tenant's cached results. A Protocol keeps that dependency structural, so
    `services/` still imports nothing from `adapters/`. `None` is a valid collaborator too:
    with no cache wired, there is nothing to invalidate.
    """

    async def bump_epoch(self, tenant_id: str) -> int: ...  # pragma: no cover


class DocumentService:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        index_writer: IndexWriter,
        cache: CacheInvalidator | None = None,
    ) -> None:
        self._sessions = sessions
        self._index = index_writer
        self._cache = cache

    async def create(
        self,
        ctx: TenantContext,
        *,
        title: str,
        body: str,
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        async with session_scope(self._sessions) as session:
            doc = await DocumentRepository(session).create_document(
                ctx, title=title, body=body, metadata=metadata or {}
            )
        # Committed => the outbox row is committed too => this WILL be indexed, even if the
        # process dies on the next line. That guarantee is the entire reason for the outbox.
        log.info("document_created", doc_id=doc.id, tenant_id=ctx.tenant_id)
        return doc

    async def get(self, ctx: TenantContext, doc_id: str) -> Document:
        async with session_scope(self._sessions) as session:
            doc = await DocumentRepository(session).get_document(ctx, doc_id)
        if doc is None:
            # 404, not 403 — even when the document exists but belongs to another tenant.
            # A 403 here would confirm the id is real, which is an enumeration oracle.
            raise NotFoundError("document not found", doc_id=doc_id)
        return doc

    async def update(
        self,
        ctx: TenantContext,
        doc_id: str,
        *,
        title: str,
        body: str,
        metadata: dict[str, Any] | None = None,
    ) -> Document:
        async with session_scope(self._sessions) as session:
            doc = await DocumentRepository(session).update_document(
                ctx, doc_id, title=title, body=body, metadata=metadata or {}
            )
        if doc is None:
            raise NotFoundError("document not found", doc_id=doc_id)

        await self._invalidate(ctx)
        log.info("document_updated", doc_id=doc.id, tenant_id=ctx.tenant_id, version=doc.version)
        return doc

    async def delete(self, ctx: TenantContext, doc_id: str) -> None:
        """Order matters. Index first, then Postgres.

        Index-then-DB: a crash in between leaves the document in Postgres but not the index —
        it is retrievable by id, not searchable. Stale, visible, recoverable.

        DB-then-index: a crash in between leaves the document searchable but with no row
        behind it — a deleted document still surfacing in results. That is the exact failure
        ADR-003 exists to prevent, so we take the recoverable direction.
        """
        await self._index.delete(ctx, doc_id)

        async with session_scope(self._sessions) as session:
            deleted = await DocumentRepository(session).delete_document(ctx, doc_id)

        if not deleted:
            raise NotFoundError("document not found", doc_id=doc_id)

        # Bump the tenant epoch LAST: cached result sets that still name this document are
        # invalidated only once it is genuinely gone from both stores. Bumping earlier would
        # open a window where a fresh cache entry re-captures the doc mid-delete.
        await self._invalidate(ctx)
        log.info("document_deleted", doc_id=doc_id, tenant_id=ctx.tenant_id)

    async def _invalidate(self, ctx: TenantContext) -> None:
        if self._cache is None:
            return
        try:
            await self._cache.bump_epoch(ctx.tenant_id)
        except Exception as exc:
            # Redis being down must not fail a delete that already succeeded in both stores.
            # The cache TTL (60s) bounds the staleness; a 503 here would be a worse outcome.
            log.warning("epoch_bump_failed", tenant_id=ctx.tenant_id, error=str(exc))
