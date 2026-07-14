"""The IndexWriter seam. One implementation today (OpenSearchIndexWriter).

Justified by the ADR-002 exit path: when the vector leg moves to Qdrant at ~100M vectors,
this is the interface the new writer implements. Listed in LLD §11 as a deliberate seam,
which is the only reason a single-impl interface is allowed to exist here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from dss.domain.models import BulkResult, IndexableDocument, TenantContext


class IndexWriter(ABC):
    @abstractmethod
    async def bulk_upsert(self, docs: list[IndexableDocument]) -> BulkResult:
        """Idempotent. Deterministic _id + external versioning means a redelivery
        overwrites rather than duplicates, and a stale redelivery is a no-op 409."""
        ...

    @abstractmethod
    async def delete(self, ctx: TenantContext, doc_id: str) -> None:
        """Synchronous (ADR-003). An async delete leaves a window where a deleted document
        is still searchable — not acceptable in multi-tenant."""
        ...

    @abstractmethod
    async def ensure_index(self) -> None:
        """Create index + alias if absent. Idempotent."""
        ...
