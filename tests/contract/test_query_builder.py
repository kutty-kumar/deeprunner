"""Property-based test on the tenant chokepoint.

An example-based test proves the filter is present for the handful of inputs someone thought
of. This proves it for inputs nobody thought of — which is the failure mode that matters, since
the leak will not be in the code path you remembered to test.

The property: **every** body `QueryBuilder.build` can produce contains the tenant term filter,
for arbitrary combinations of query text, kNN vectors, filters, facets, paging and highlighting.
"""

from __future__ import annotations

import inspect
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from dss.adapters.opensearch.query_builder import QueryBuilder
from dss.domain.models import TenantContext, Tier

tenant_ids = st.text(
    alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="-_"),
    min_size=1,
    max_size=40,
)
queries = st.text(max_size=60)
sizes = st.integers(min_value=1, max_value=100)
vectors = st.lists(
    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=8
)
filter_dicts = st.dictionaries(
    st.sampled_from(["dept", "year", "region", "status"]),
    st.text(min_size=1, max_size=12),
    max_size=3,
)
facet_lists = st.lists(st.sampled_from(["dept", "year", "region"]), max_size=3, unique=True)
cursors = st.one_of(
    st.none(), st.lists(st.floats(allow_nan=False) | st.text(max_size=8), min_size=1, max_size=2)
)


def contexts(tenant_id: str) -> TenantContext:
    return TenantContext(tenant_id=tenant_id)


def _find_tenant_filters(node: Any, tenant_id: str) -> int:
    """Walk the whole body and count tenant term filters, wherever they are nested.

    Deliberately structural rather than a substring check on `str(body)`: a substring match
    would happily pass if the tenant id appeared inside a `should` clause, or in a `must_not`,
    or as part of the user's query text — none of which isolate anything.
    """
    found = 0
    if isinstance(node, dict):
        if node.get("term") == {"tenant_id": tenant_id}:
            found += 1
        for value in node.values():
            found += _find_tenant_filters(value, tenant_id)
    elif isinstance(node, list):
        for item in node:
            found += _find_tenant_filters(item, tenant_id)
    return found


class TestTenantChokepoint:
    @settings(max_examples=250, deadline=None)
    @given(
        tenant_id=tenant_ids,
        q=queries,
        size=sizes,
        fuzzy=st.booleans(),
        highlight=st.booleans(),
        filters=filter_dicts,
        facets=facet_lists,
        cursor=cursors,
    )
    def test_lexical_body_always_carries_the_tenant_filter(
        self,
        tenant_id: str,
        q: str,
        size: int,
        fuzzy: bool,
        highlight: bool,
        filters: dict[str, str],
        facets: list[str],
        cursor: list[Any] | None,
    ) -> None:
        ctx = contexts(tenant_id)
        body = QueryBuilder.build(
            ctx,
            must=QueryBuilder.lexical_clause(q, fuzzy=fuzzy),
            size=size,
            search_after=cursor,
            highlight=highlight,
            facets=facets,
            filters=filters,
        )

        assert _find_tenant_filters(body, tenant_id) >= 1
        assert body["query"]["bool"]["filter"][0] == {"term": {"tenant_id": tenant_id}}

    @settings(max_examples=250, deadline=None)
    @given(
        tenant_id=tenant_ids,
        vector=vectors,
        size=sizes,
        filters=filter_dicts,
        cursor=cursors,
    )
    def test_knn_body_pre_filters_by_tenant(
        self,
        tenant_id: str,
        vector: list[float],
        size: int,
        filters: dict[str, str],
        cursor: list[Any] | None,
    ) -> None:
        """The kNN path is the one that matters most and is the easiest to get wrong.

        The tenant filter must live INSIDE the knn clause (a pre-filter, so the HNSW traversal
        only ever visits this tenant's vectors). A post-filter would return the global top-k
        and then discard other tenants' hits — destroying recall AND leaking the discarded
        count as a side channel.
        """
        ctx = contexts(tenant_id)
        body = QueryBuilder.build(
            ctx,
            knn=QueryBuilder.knn_clause(vector, size),
            size=size,
            search_after=cursor,
            filters=filters,
        )

        knn = body["query"]["bool"]["must"][0]["knn"]["embedding"]
        assert "filter" in knn, "kNN query has NO filter — this is a post-filter, i.e. a leak"

        inner = _find_tenant_filters(knn["filter"], tenant_id)
        assert inner >= 1, "tenant filter is not inside the kNN clause — recall + isolation bug"

        # And still on the outer bool, belt and braces.
        assert body["query"]["bool"]["filter"][0] == {"term": {"tenant_id": tenant_id}}

    @settings(max_examples=100, deadline=None)
    @given(tenant_id=tenant_ids, filters=filter_dicts)
    def test_count_body_is_also_filtered(self, tenant_id: str, filters: dict[str, str]) -> None:
        """A count is a query. It gets no exemption — an unfiltered count leaks the size of
        another tenant's corpus."""
        body = QueryBuilder.build_count(contexts(tenant_id), filters=filters)
        assert _find_tenant_filters(body, tenant_id) >= 1

    @settings(max_examples=100, deadline=None)
    @given(tenant_id=tenant_ids, q=queries)
    def test_embedding_is_never_returned_in_source(self, tenant_id: str, q: str) -> None:
        """384 floats per hit is ~6KB of JSON nobody asked for. At size=100 that is 600KB of
        pure waste on every search."""
        body = QueryBuilder.build(contexts(tenant_id), must=QueryBuilder.lexical_clause(q))
        assert "embedding" not in body["_source"]

    def test_never_uses_from_size_pagination(self) -> None:
        """`from`/`size` deep paging makes every shard collect and sort `from + size` hits and
        throw nearly all away. CLAUDE.md forbids it; this is the executable form of that rule."""
        body = QueryBuilder.build(contexts("t"), must=QueryBuilder.lexical_clause("x"), size=10)
        assert "from" not in body
        assert "sort" in body, "search_after requires a deterministic sort"

    def test_sort_has_a_deterministic_tiebreak(self) -> None:
        """Without a unique tiebreak, equal-scoring docs can swap order between calls and
        `search_after` will skip or repeat rows across pages."""
        body = QueryBuilder.build(contexts("t"), must=QueryBuilder.lexical_clause("x"))
        sort_fields = [next(iter(clause)) for clause in body["sort"]]
        assert sort_fields[-1] == "doc_id"

    def test_ctx_is_a_required_positional_argument(self) -> None:
        """The structural guarantee. If someone 'helpfully' gives `ctx` a default or makes it
        keyword-only, tenant isolation becomes something a caller can forget — and this test is
        what stops that landing."""
        sig = inspect.signature(QueryBuilder.build)
        first = next(iter(sig.parameters.values()))

        assert first.name == "ctx"
        assert first.default is inspect.Parameter.empty, "ctx must not have a default"
        assert first.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD

        # Every other parameter is keyword-only, so nothing can be positionally mistaken for ctx.
        others = list(sig.parameters.values())[1:]
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in others)

    def test_whale_routing_is_derived_not_supplied(self) -> None:
        """Routing comes from the tenant's tier in the DB, never from the request."""
        whale = TenantContext(tenant_id="w", tier=Tier.WHALE, routing_key="w")
        standard = TenantContext(tenant_id="s", tier=Tier.STANDARD, routing_key="ignored")

        assert whale.routing == "w"
        assert standard.routing is None, "a standard tenant must not get routing, even if set"
