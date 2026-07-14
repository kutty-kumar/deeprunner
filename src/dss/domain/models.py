"""Domain models. Pydantic v2 at every boundary — no bare dicts cross a module edge."""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Tier(StrEnum):
    STANDARD = "standard"
    WHALE = "whale"


class IndexingStatus(StrEnum):
    PENDING = "pending"
    INDEXED = "indexed"
    FAILED = "failed"


class TenantContext(BaseModel):
    """The tenant identity, resolved from a validated JWT claim — never from the request.

    This object is the capability. Holding one is proof that auth ran. It is the required
    first positional argument to QueryBuilder.build(), which is what makes tenant isolation
    structurally unbypassable rather than a rule people have to remember.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: str
    tier: Tier = Tier.STANDARD
    routing_key: str | None = None
    rate_limit_rps: int = 50

    @property
    def routing(self) -> str | None:
        """Whales get pinned to their own shards (HLD ADR-006). The long tail shares."""
        return self.routing_key if self.tier is Tier.WHALE else None


class Document(BaseModel):
    """A document as it lives in Postgres — the system of record."""

    id: str
    tenant_id: str
    title: str
    body: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    version: int = 1
    indexing_status: IndexingStatus = IndexingStatus.PENDING
    created_at: datetime
    updated_at: datetime


class IndexableDocument(BaseModel):
    """A document on its way into OpenSearch, with its embedding attached."""

    tenant_id: str
    doc_id: str
    title: str
    body: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None
    version: int = 1
    created_at: datetime
    routing: str | None = None

    @property
    def index_id(self) -> str:
        """Deterministic _id => a Kafka redelivery overwrites rather than duplicates."""
        return index_id_for(self.tenant_id, self.doc_id)


def index_id_for(tenant_id: str, doc_id: str) -> str:
    """sha256(tenant:doc). The single definition — used by the writer, the deleter, and tests."""
    return hashlib.sha256(f"{tenant_id}:{doc_id}".encode()).hexdigest()


DegradedLeg = Literal["vector"]


class FacetBucket(BaseModel):
    key: str
    count: int


class Facet(BaseModel):
    field: str
    buckets: list[FacetBucket] = Field(default_factory=list)


class Hit(BaseModel):
    """One retrieved document. `score` is retriever-local and NOT comparable across
    retrievers — which is precisely why fusion is rank-based (RRF), not score-based."""

    doc_id: str
    score: float
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    highlights: list[str] = Field(default_factory=list)
    sort: list[Any] | None = None  # search_after cursor payload


class RankedList(BaseModel):
    """The output of a Retriever. Order is the signal; `score` is only a tiebreak."""

    hits: list[Hit] = Field(default_factory=list)
    total: int = 0
    retriever: str = ""
    # Set by HybridRetriever when it served on one leg. Carried on the RankedList rather than
    # inferred by the caller from `retriever` — "did this degrade?" is a fact the retriever
    # knows and everyone else would have to guess at.
    degraded: DegradedLeg | None = None
    facets: list[Facet] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.hits)


class SearchQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    q: str = ""
    size: int = 10
    cursor: list[Any] | None = None  # search_after — NOT from/size (deep paging kills OS)
    filters: dict[str, Any] = Field(default_factory=dict)
    fuzzy: bool = False
    facets: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None  # attached by the service, not the caller

    @property
    def is_empty(self) -> bool:
        return not self.q.strip()


class BulkResult(BaseModel):
    """Outcome of a bulk upsert. `conflicts` are version conflicts — idempotent no-ops,
    counted as success (LLD §7)."""

    indexed: int = 0
    conflicts: int = 0
    failed: list[tuple[str, str]] = Field(default_factory=list)  # (doc_id, reason)

    @property
    def ok(self) -> bool:
        return not self.failed


class SearchResult(BaseModel):
    """What GET /search returns. `degraded` is not an error — it is an honest 200."""

    hits: list[Hit] = Field(default_factory=list)
    total: int = 0
    took_ms: int = 0
    degraded: DegradedLeg | None = None
    cursor: str | None = None
    facets: list[Facet] = Field(default_factory=list)
    cache_hit: bool = False
