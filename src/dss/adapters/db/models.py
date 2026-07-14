"""SQLAlchemy models — the Postgres system of record (LLD §3.1)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    # 'whale' tenants get a routing_key pinning them to their own shards (ADR-006). This is
    # the noisy-neighbour mitigation the benchmark is built to demonstrate.
    tier: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'standard'"))
    routing_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    rate_limit_rps: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("50"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    tenant_id: Mapped[str] = mapped_column(Text, ForeignKey("tenants.id"), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    doc_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    # Feeds OpenSearch external versioning. Bumped on every update, which is what lets a
    # stale Kafka redelivery be rejected as a 409 instead of clobbering newer content.
    version: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("1"))
    indexing_status: Mapped[str] = mapped_column(
        String, nullable=False, server_default=text("'pending'")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (Index("idx_documents_tenant", "tenant_id"),)


class OutboxRow(Base):
    """Transactional outbox. Written in the SAME transaction as the document.

    This is what makes "durable on 202" true: either both the document and its indexing
    intent commit, or neither does. A plain publish-after-commit would lose the event on a
    crash in between, and the document would silently never become searchable.
    """

    __tablename__ = "outbox"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    aggregate_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False)
    tenant_id: Mapped[str] = mapped_column(Text, nullable=False)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        # Partial index. This is what keeps the poller's `FOR UPDATE SKIP LOCKED` scan cheap
        # as the outbox grows to millions of published rows it will never look at again.
        Index(
            "idx_outbox_unpublished",
            "id",
            postgresql_where=text("published_at IS NULL"),
        ),
    )
