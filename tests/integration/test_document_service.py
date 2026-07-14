"""DocumentService against a real Postgres.

Real database, not a mock, because the two things worth asserting here are *transactional*:
that the document and its outbox row commit together, and that a delete hits both stores in the
right order. A mocked session would happily confirm both while neither was true.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from testcontainers.postgres import PostgresContainer

from dss.adapters.db.engine import create_engine, create_session_factory
from dss.adapters.db.models import Base
from dss.domain.errors import IndexWriteError, NotFoundError
from dss.domain.models import BulkResult, IndexableDocument, IndexingStatus, TenantContext
from dss.interfaces.index_writer import IndexWriter
from dss.services.document_service import DocumentService

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

CTX = TenantContext(tenant_id="acme")
OTHER = TenantContext(tenant_id="globex")


class SpyIndexWriter(IndexWriter):
    """Records the order of operations so we can assert ADR-003's index-then-DB ordering."""

    def __init__(self, *, fail_delete: bool = False) -> None:
        self.deleted: list[str] = []
        self.upserted: list[IndexableDocument] = []
        self.fail_delete = fail_delete

    async def bulk_upsert(self, docs: list[IndexableDocument]) -> BulkResult:
        self.upserted.extend(docs)
        return BulkResult(indexed=len(docs))

    async def delete(self, ctx: TenantContext, doc_id: str) -> None:
        if self.fail_delete:
            raise IndexWriteError("index delete failed")
        self.deleted.append(doc_id)

    async def ensure_index(self) -> None:
        return None


class SpyCache:
    def __init__(self) -> None:
        self.bumps: list[str] = []

    async def bump_epoch(self, tenant_id: str) -> int:
        self.bumps.append(tenant_id)
        return len(self.bumps)


@pytest.fixture(scope="session")
def pg_container() -> Iterator[PostgresContainer]:
    with PostgresContainer("postgres:16-alpine", driver="asyncpg") as pg:
        yield pg


@pytest_asyncio.fixture(scope="session")
async def sessions(
    pg_container: PostgresContainer,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(pg_container.get_connection_url())
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgcrypto"))
        await conn.run_sync(Base.metadata.create_all)
        for tid in ("acme", "globex"):
            await conn.execute(
                text("INSERT INTO tenants (id, name) VALUES (:id, :id) ON CONFLICT DO NOTHING"),
                {"id": tid},
            )
    yield create_session_factory(engine)
    await engine.dispose()


@pytest_asyncio.fixture
async def clean(sessions: async_sessionmaker[AsyncSession]) -> AsyncIterator[None]:
    yield
    async with sessions() as s:
        await s.execute(text("DELETE FROM outbox"))
        await s.execute(text("DELETE FROM documents"))
        await s.commit()


class TestCreate:
    async def test_document_and_outbox_commit_together(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """The transactional outbox in one assertion. If these could commit separately, a crash
        between them would leave a document that is durable but never becomes searchable — and
        nothing would ever come back to fix it."""
        svc = DocumentService(sessions, SpyIndexWriter())

        doc = await svc.create(CTX, title="Q3 revenue", body="Revenue grew.", metadata={"d": "fin"})

        assert doc.indexing_status is IndexingStatus.PENDING
        assert doc.version == 1

        async with sessions() as s:
            rows = (
                await s.execute(
                    text(
                        "SELECT event_type, published_at IS NULL AS unpublished "
                        "FROM outbox WHERE aggregate_id = :id"
                    ),
                    {"id": doc.id},
                )
            ).all()

        assert len(rows) == 1
        assert rows[0].event_type == "document.upserted"
        assert rows[0].unpublished is True

    async def test_202_means_pending_not_indexed(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """A 201 would be a lie — the document is durable but not yet searchable (ADR-003)."""
        svc = DocumentService(sessions, SpyIndexWriter())
        doc = await svc.create(CTX, title="t", body="b")
        assert doc.indexing_status is IndexingStatus.PENDING


class TestGet:
    async def test_reads_the_system_of_record(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """Read-your-writes: GET by id must find a document that search cannot see yet."""
        svc = DocumentService(sessions, SpyIndexWriter())
        created = await svc.create(CTX, title="Fresh", body="Just written.")

        fetched = await svc.get(CTX, created.id)

        assert fetched.id == created.id
        assert fetched.title == "Fresh"

    async def test_another_tenants_document_is_404_not_403(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """A 403 would confirm the id exists — an enumeration oracle. It must be indistinguishable
        from a document that was never there."""
        svc = DocumentService(sessions, SpyIndexWriter())
        doc = await svc.create(CTX, title="Secret", body="acme only")

        with pytest.raises(NotFoundError):
            await svc.get(OTHER, doc.id)

    async def test_missing_document_is_404(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        svc = DocumentService(sessions, SpyIndexWriter())
        with pytest.raises(NotFoundError):
            await svc.get(CTX, "3f1a0000-0000-0000-0000-000000000000")

    async def test_malformed_id_is_404_not_500(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        svc = DocumentService(sessions, SpyIndexWriter())
        with pytest.raises(NotFoundError):
            await svc.get(CTX, "not-a-uuid")


class TestUpdate:
    async def test_version_is_bumped_and_status_resets(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """The version bump feeds OpenSearch external versioning — it is what lets a delayed
        redelivery of the OLD version be rejected instead of resurrecting stale text."""
        svc = DocumentService(sessions, SpyIndexWriter())
        doc = await svc.create(CTX, title="v1", body="first")

        updated = await svc.update(CTX, doc.id, title="v2", body="second")

        assert updated.version == 2
        assert updated.indexing_status is IndexingStatus.PENDING

    async def test_update_emits_an_outbox_event(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        svc = DocumentService(sessions, SpyIndexWriter())
        doc = await svc.create(CTX, title="v1", body="first")
        await svc.update(CTX, doc.id, title="v2", body="second")

        async with sessions() as s:
            count = await s.scalar(
                text("SELECT count(*) FROM outbox WHERE aggregate_id = :id"), {"id": doc.id}
            )
        assert count == 2

    async def test_update_invalidates_the_cache(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        cache = SpyCache()
        svc = DocumentService(sessions, SpyIndexWriter(), cache=cache)
        doc = await svc.create(CTX, title="v1", body="first")

        await svc.update(CTX, doc.id, title="v2", body="second")

        assert cache.bumps == ["acme"]

    async def test_updating_another_tenants_document_is_404(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        svc = DocumentService(sessions, SpyIndexWriter())
        doc = await svc.create(CTX, title="t", body="b")

        with pytest.raises(NotFoundError):
            await svc.update(OTHER, doc.id, title="hacked", body="hacked")


class TestDelete:
    async def test_deletes_from_both_stores(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        writer = SpyIndexWriter()
        svc = DocumentService(sessions, writer)
        doc = await svc.create(CTX, title="doomed", body="x")

        await svc.delete(CTX, doc.id)

        assert writer.deleted == [doc.id], "the index delete must happen, synchronously"
        with pytest.raises(NotFoundError):
            await svc.get(CTX, doc.id)

    async def test_index_is_deleted_before_postgres(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """Ordering is the whole ADR-003 argument.

        Index-then-DB: a crash in between leaves the doc in Postgres but not the index —
        fetchable by id, not searchable. Recoverable.

        DB-then-index: a crash in between leaves a deleted document still SEARCHABLE with no row
        behind it. That is the data-leak window the synchronous delete exists to close, so a
        failing index delete must abort the whole operation and leave Postgres untouched.
        """
        writer = SpyIndexWriter(fail_delete=True)
        svc = DocumentService(sessions, writer)
        doc = await svc.create(CTX, title="doomed", body="x")

        with pytest.raises(IndexWriteError):
            await svc.delete(CTX, doc.id)

        # Postgres row survives: we failed in the recoverable direction.
        assert (await svc.get(CTX, doc.id)).id == doc.id

    async def test_delete_bumps_the_epoch(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """Without this, a cached result set keeps serving the deleted document for the full
        TTL — silently undoing the entire point of making the delete synchronous."""
        cache = SpyCache()
        svc = DocumentService(sessions, SpyIndexWriter(), cache=cache)
        doc = await svc.create(CTX, title="doomed", body="x")

        await svc.delete(CTX, doc.id)

        assert cache.bumps == ["acme"]

    async def test_delete_emits_an_outbox_event(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        svc = DocumentService(sessions, SpyIndexWriter())
        doc = await svc.create(CTX, title="doomed", body="x")

        await svc.delete(CTX, doc.id)

        async with sessions() as s:
            events = (
                (
                    await s.execute(
                        text("SELECT event_type FROM outbox WHERE aggregate_id = :id ORDER BY id"),
                        {"id": doc.id},
                    )
                )
                .scalars()
                .all()
            )

        assert list(events) == ["document.upserted", "document.deleted"]

    async def test_deleting_another_tenants_document_is_404(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        svc = DocumentService(sessions, SpyIndexWriter())
        doc = await svc.create(CTX, title="t", body="b")

        with pytest.raises(NotFoundError):
            await svc.delete(OTHER, doc.id)

        assert (await svc.get(CTX, doc.id)).id == doc.id, "it must still be there"

    async def test_deleting_a_missing_document_is_404(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        svc = DocumentService(sessions, SpyIndexWriter())
        with pytest.raises(NotFoundError):
            await svc.delete(CTX, "3f1a0000-0000-0000-0000-000000000000")

    async def test_a_dead_cache_does_not_fail_a_successful_delete(
        self, sessions: async_sessionmaker[AsyncSession], clean: None
    ) -> None:
        """Redis is a performance component. The delete already succeeded in both stores; a 503
        here would be a worse outcome than 60 seconds of a stale cache entry."""

        class BrokenCache:
            async def bump_epoch(self, tenant_id: str) -> int:
                raise ConnectionError("redis is down")

        svc = DocumentService(sessions, SpyIndexWriter(), cache=BrokenCache())
        doc = await svc.create(CTX, title="doomed", body="x")

        await svc.delete(CTX, doc.id)  # must not raise

        with pytest.raises(NotFoundError):
            await svc.get(CTX, doc.id)
