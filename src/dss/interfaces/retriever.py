"""The Retriever seam.

Three live implementations: BM25Retriever, VectorRetriever, HybridRetriever.
An interface with one impl is a guess; with three it is a design.

The ABC below is *documentation*. The real interface is
`tests/contract/test_retriever_contract.py` — a parametrized suite every implementation
must pass unchanged. A future QdrantVectorRetriever is only credible if it passes it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from dss.domain.models import RankedList, SearchQuery, TenantContext


class Retriever(ABC):
    """Returns a ranked list of doc ids + scores. MUST enforce tenant isolation.

    `ctx` is the required first positional argument on purpose: there is no overload,
    no default, and no keyword-only form that lets a caller forget it.
    """

    @abstractmethod
    async def retrieve(self, ctx: TenantContext, query: SearchQuery, k: int) -> RankedList:
        """Retrieve the top-`k` documents for `query`, scoped to `ctx.tenant_id`.

        Contract (enforced by tests/contract/):
          - never returns another tenant's documents
          - never returns deleted documents
          - an empty query does not explode
          - pagination is stable across identical calls
          - returns at most `k` hits
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier. Appears in RankedList.retriever and in benchmark tables."""
        ...
