"""VectorRetriever — the semantic leg.

Everything about this leg is designed around the fact that it is *allowed to fail*. It is
wrapped in a timeout and a circuit breaker by HybridRetriever, and when it dies the search
still returns 200 with `X-Degraded: vector`. That is only a safe posture because the lexical
leg is unconditionally the floor.

The query embedding is attached by the service (SearchService), not computed here: the service
owns the embedding cache, and doing it here would mean either a cache lookup per retriever or
embedding the same string twice.
"""

from __future__ import annotations

from typing import Any

from opensearchpy import AsyncOpenSearch

from dss.adapters.opensearch.query_builder import QueryBuilder
from dss.adapters.opensearch.results import parse_hits
from dss.domain.errors import VectorRetrievalError
from dss.domain.models import RankedList, SearchQuery, TenantContext
from dss.interfaces.retriever import Retriever
from dss.observability.logging import get_logger
from dss.observability.metrics import RETRIEVER_LATENCY

log = get_logger(__name__)


class VectorRetriever(Retriever):
    def __init__(self, client: AsyncOpenSearch, *, alias: str) -> None:
        self._os = client
        self._alias = alias

    @property
    def name(self) -> str:
        return "vector"

    async def retrieve(self, ctx: TenantContext, query: SearchQuery, k: int) -> RankedList:
        if query.embedding is None:
            # No vector => nothing to search. This is not an error: it is the degraded path,
            # and returning empty lets RRF fuse "lexical + nothing" into "lexical".
            return RankedList(hits=[], retriever=self.name)

        body: dict[str, Any] = QueryBuilder.build(
            ctx,
            knn=QueryBuilder.knn_clause(query.embedding, k),
            size=k,
            search_after=query.cursor,
            filters=query.filters,
        )

        try:
            with RETRIEVER_LATENCY.labels(retriever=self.name).time():
                resp = await self._os.search(
                    index=self._alias,
                    body=body,
                    routing=ctx.routing,
                    preference=ctx.tenant_id,
                )
        except Exception as exc:
            # Caught by HybridRetriever and turned into a degraded 200 — never a client error.
            raise VectorRetrievalError(f"vector retrieval failed: {exc}") from exc

        return parse_hits(resp, retriever=self.name)
