"""BM25Retriever — the lexical leg.

This leg is the floor. When the vector leg fails we degrade to lexical-only and return 200;
when *this* leg fails we return 503. We never serve vector-only results: dense retrieval alone
silently misses exact-match queries (product codes, error strings, names), and a search box
that cannot find `ERR_CONN_REFUSED` when you paste it in is broken regardless of its nDCG.
"""

from __future__ import annotations

from typing import Any

from opensearchpy import AsyncOpenSearch

from dss.adapters.opensearch.query_builder import QueryBuilder
from dss.adapters.opensearch.results import parse_facets, parse_hits
from dss.domain.errors import LexicalRetrievalError
from dss.domain.models import RankedList, SearchQuery, TenantContext
from dss.interfaces.retriever import Retriever
from dss.observability.logging import get_logger
from dss.observability.metrics import RETRIEVER_LATENCY

log = get_logger(__name__)


class BM25Retriever(Retriever):
    def __init__(self, client: AsyncOpenSearch, *, alias: str, highlight: bool = True) -> None:
        self._os = client
        self._alias = alias
        self._highlight = highlight

    @property
    def name(self) -> str:
        return "bm25"

    async def retrieve(self, ctx: TenantContext, query: SearchQuery, k: int) -> RankedList:
        body: dict[str, Any] = QueryBuilder.build(
            ctx,
            must=QueryBuilder.lexical_clause(query.q, fuzzy=query.fuzzy),
            size=k,
            search_after=query.cursor,
            highlight=self._highlight,
            facets=query.facets,
            filters=query.filters,
        )

        try:
            with RETRIEVER_LATENCY.labels(retriever=self.name).time():
                resp = await self._os.search(
                    index=self._alias,
                    body=body,
                    routing=ctx.routing,  # whales read only their own shards
                    preference=ctx.tenant_id,  # stable shard choice => stable ties => stable paging
                )
        except Exception as exc:
            # No fallback below this. Raise, and let the API return 503.
            raise LexicalRetrievalError(f"bm25 retrieval failed: {exc}") from exc

        ranked = parse_hits(resp, retriever=self.name)
        # The aggregation was requested in the body; it also has to be read back out. Parsing
        # only the hits silently drops every facet, and the endpoint returns `"facets": []`
        # while OpenSearch happily computed them.
        return ranked.model_copy(update={"facets": parse_facets(resp)})
