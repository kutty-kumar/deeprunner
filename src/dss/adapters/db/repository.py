"""DocumentRepository — data access against the system of record.

Deliberately NOT behind an interface (LLD §11, CLAUDE.md). Postgres is the system of record
and always will be; a `DocumentStore` ABC with one implementation and no prospect of a second
is ceremony, and the LLD says so out loud. This is the one adapter `services/` imports by
name, and that exemption is stated in the design rather than smuggled in.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete as sa_delete
from sqlalchemy import select, text, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from dss.adapters.db.models import DocumentRow, OutboxRow, Tenant
from dss.domain.errors import StorageError
from dss.domain.models import Document, IndexingStatus, TenantContext, Tier
from dss.observability.logging import get_logger

log = get_logger(__name__)

EVENT_UPSERTED = "document.upserted"
EVENT_DELETED = "document.deleted"


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    # --- tenants -----------------------------------------------------------

    async def get_tenant(self, tenant_id: str) -> TenantContext | None:
        row = await self._s.get(Tenant, tenant_id)
        if row is None:
            return None
        return TenantContext(
            tenant_id=row.id,
            tier=Tier(row.tier),
            routing_key=row.routing_key,
            rate_limit_rps=row.rate_limit_rps,
        )

    # --- writes ------------------------------------------------------------

    async def create_document(
        self,
        ctx: TenantContext,
        *,
        title: str,
        body: str,
        metadata: dict[str, Any],
    ) -> Document:
        """Insert the document AND its outbox event. The caller commits — one transaction.

        This is the entire basis of the "durable on 202" contract. Publishing to Kafka after
        the commit instead would leave a crash window in which the document exists but its
        indexing event does not, and it would never become searchable.
        """
        row = DocumentRow(
            id=uuid.uuid4(),
            tenant_id=ctx.tenant_id,
            title=title,
            body=body,
            doc_metadata=metadata,
            version=1,
            indexing_status=IndexingStatus.PENDING.value,
        )
        self._s.add(row)
        await self._s.flush()  # populate server defaults (created_at) without committing

        self._s.add(self._event(ctx, row, EVENT_UPSERTED))
        return self._to_domain(row)

    async def update_document(
        self,
        ctx: TenantContext,
        doc_id: str,
        *,
        title: str,
        body: str,
        metadata: dict[str, Any],
    ) -> Document | None:
        row = await self._fetch(ctx, doc_id)
        if row is None:
            return None

        row.title = title
        row.body = body
        row.doc_metadata = metadata
        # Monotonic bump feeds OpenSearch external versioning: this is what lets a delayed
        # redelivery of the *previous* version be rejected instead of resurrecting stale text.
        row.version += 1
        row.indexing_status = IndexingStatus.PENDING.value
        row.updated_at = datetime.now(UTC)

        await self._s.flush()
        self._s.add(self._event(ctx, row, EVENT_UPSERTED))
        return self._to_domain(row)

    async def delete_document(self, ctx: TenantContext, doc_id: str) -> bool:
        """Deletes from Postgres only. The caller (DocumentService) also deletes from the
        index synchronously — see ADR-003 for why that is not a background job."""
        row = await self._fetch(ctx, doc_id)
        if row is None:
            return False

        self._s.add(self._event(ctx, row, EVENT_DELETED))
        await self._s.execute(sa_delete(DocumentRow).where(DocumentRow.id == row.id))
        return True

    async def mark_indexed(
        self, tenant_id: str, doc_id: str, status: IndexingStatus, version: int
    ) -> None:
        """Flip pending -> indexed. Guarded on `version` so a slow worker finishing an old
        batch cannot mark a document 'indexed' when a newer version is still pending."""
        try:
            await self._s.execute(
                update(DocumentRow)
                .where(
                    DocumentRow.id == uuid.UUID(doc_id),
                    DocumentRow.tenant_id == tenant_id,
                    DocumentRow.version <= version,
                )
                .values(indexing_status=status.value)
            )
        except SQLAlchemyError as exc:
            raise StorageError(f"mark_indexed failed: {exc}") from exc

    # --- reads -------------------------------------------------------------

    async def get_document(self, ctx: TenantContext, doc_id: str) -> Document | None:
        row = await self._fetch(ctx, doc_id)
        return self._to_domain(row) if row else None

    async def _fetch(self, ctx: TenantContext, doc_id: str) -> DocumentRow | None:
        try:
            uid = uuid.UUID(doc_id)
        except ValueError:
            return None  # a malformed id is a 404, not a 500

        # The tenant_id predicate is not decoration: without it this is an IDOR. Every read of
        # the SoR is tenant-scoped, exactly as every read of the index is.
        stmt = select(DocumentRow).where(
            DocumentRow.id == uid, DocumentRow.tenant_id == ctx.tenant_id
        )
        try:
            return (await self._s.execute(stmt)).scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise StorageError(f"get_document failed: {exc}") from exc

    # --- outbox ------------------------------------------------------------

    def _event(self, ctx: TenantContext, row: DocumentRow, event_type: str) -> OutboxRow:
        payload: dict[str, Any] = {
            "tenant_id": ctx.tenant_id,
            "doc_id": str(row.id),
            "event_type": event_type,
            "version": row.version,
            "routing": ctx.routing,
        }
        if event_type == EVENT_UPSERTED:
            payload |= {
                "title": row.title,
                "body": row.body,
                "metadata": row.doc_metadata,
                "created_at": (row.created_at or datetime.now(UTC)).isoformat(),
            }
        return OutboxRow(
            aggregate_id=row.id,
            tenant_id=ctx.tenant_id,
            event_type=event_type,
            payload=payload,
        )

    @staticmethod
    def _to_domain(row: DocumentRow) -> Document:
        return Document(
            id=str(row.id),
            tenant_id=row.tenant_id,
            title=row.title,
            body=row.body,
            metadata=row.doc_metadata or {},
            version=row.version,
            indexing_status=IndexingStatus(row.indexing_status),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


class OutboxRepository:
    """Used by the outbox poller only. `FOR UPDATE SKIP LOCKED` is what lets you run N pollers
    concurrently without them fighting over the same rows or double-publishing."""

    def __init__(self, session: AsyncSession) -> None:
        self._s = session

    async def claim_batch(self, limit: int) -> list[OutboxRow]:
        stmt = (
            select(OutboxRow)
            .where(OutboxRow.published_at.is_(None))
            .order_by(OutboxRow.id)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        return list((await self._s.execute(stmt)).scalars().all())

    async def mark_published(self, ids: list[int]) -> None:
        if not ids:
            return
        await self._s.execute(
            update(OutboxRow).where(OutboxRow.id.in_(ids)).values(published_at=datetime.now(UTC))
        )

    async def backlog(self) -> int:
        result = await self._s.execute(
            text("SELECT count(*) FROM outbox WHERE published_at IS NULL")
        )
        return int(result.scalar_one())
