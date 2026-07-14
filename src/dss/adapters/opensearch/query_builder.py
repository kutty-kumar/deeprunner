"""THE tenant chokepoint. Every OpenSearch query body in this service is produced here.

If you are reading this file because you want to run a query and it does not quite fit — add a
parameter. Do NOT build a dict somewhere else. A raw query dict constructed anywhere but this
module is the exact bug this whole design exists to prevent, and it will not be caught by a
code review that is looking at a diff instead of the system.

Three properties this module guarantees, and which `tests/contract/test_query_builder.py`
enforces with a property-based test over arbitrary inputs:

1. `ctx` is a required first positional argument. There is no default, no keyword-only form,
   and no overload without it. You cannot forget it; you can only delete it, which the test
   catches.

2. The tenant term filter is present in EVERY body — the lexical path, the kNN path, the facet
   aggregation, and the count.

3. kNN filtering is a PRE-filter. Post-filtering an ANN query means asking for the global
   top-k and then discarding whatever belongs to other tenants: recall collapses (you may keep
   3 of 100 results), and the number you discard is itself a cross-tenant information leak.
"""

from __future__ import annotations

from typing import Any

from dss.domain.models import TenantContext

# `_source` never includes `embedding`. A 384-float array per hit is ~6KB of JSON that no
# caller wants, and at size=100 that is 600KB of pure waste on every single search.
SOURCE_FIELDS = ["doc_id", "title", "metadata", "created_at"]

HIGHLIGHT = {
    "fields": {
        "body": {"fragment_size": 150, "number_of_fragments": 2},
        "title": {"number_of_fragments": 0},
    },
    "pre_tags": ["<em>"],
    "post_tags": ["</em>"],
}


class QueryBuilder:
    @staticmethod
    def tenant_filter(ctx: TenantContext) -> dict[str, Any]:
        """The one clause that must appear in every query. Public so the contract test can
        assert on the exact shape rather than a stringly-typed guess."""
        return {"term": {"tenant_id": ctx.tenant_id}}

    @staticmethod
    def build(
        ctx: TenantContext,
        *,
        must: list[dict[str, Any]] | None = None,
        knn: dict[str, Any] | None = None,
        size: int = 10,
        search_after: list[Any] | None = None,
        highlight: bool = False,
        facets: list[str] | None = None,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a search body scoped to `ctx`. `ctx` is a REQUIRED first positional arg.

        `search_after` — never `from`/`size`. Deep paging with `from` makes OpenSearch collect
        and sort `from + size` hits *on every shard* and throw nearly all of them away; at page
        1000 that is a cluster-wide sort of a million documents to return ten. `search_after`
        is O(size) at any depth.
        """
        tenant = QueryBuilder.tenant_filter(ctx)

        # Every user-supplied filter is a `term` on a keyword field. It cannot introduce a
        # `should`, and it cannot widen the result set beyond the tenant filter, because
        # `filter` clauses are ANDed.
        filter_clauses: list[dict[str, Any]] = [tenant]
        for field, value in (filters or {}).items():
            filter_clauses.append({"term": {f"metadata.{field}": value}})

        body: dict[str, Any] = {
            "size": size,
            "query": {"bool": {"must": must or [], "filter": filter_clauses}},
            "_source": SOURCE_FIELDS,
            # A total beyond 10k costs a full scan to produce a number nobody reads past the
            # first page. 10k is "10,000+" in the UI, and that is enough.
            "track_total_hits": 10_000,
            # Deterministic tiebreak. Without `doc_id` here, two documents with identical
            # scores can swap places between calls, and `search_after` would then skip or
            # repeat rows across pages — the classic "item 11 appears on page 1 and page 2" bug.
            "sort": [{"_score": "desc"}, {"doc_id": "asc"}],
        }

        if knn:
            # PRE-filter: the tenant term is pushed INSIDE the knn clause, so the HNSW graph
            # traversal only ever visits this tenant's vectors. The outer `filter` keeps the
            # tenant clause too — belt and braces, and it keeps property (2) above true no
            # matter which branch we took.
            body["query"]["bool"]["must"] = [
                {
                    "knn": {
                        "embedding": {
                            **knn,
                            "filter": {"bool": {"filter": filter_clauses}},
                        }
                    }
                }
            ]

        if search_after:
            body["search_after"] = search_after

        if highlight:
            body["highlight"] = HIGHLIGHT

        if facets:
            # Facet counts are computed AFTER the tenant filter, so a tenant can never infer
            # another tenant's cardinality from a bucket count.
            body["aggs"] = {
                f"facet_{field}": {"terms": {"field": f"metadata.{field}", "size": 20}}
                for field in facets
            }

        return body

    @staticmethod
    def build_count(ctx: TenantContext, *, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        """Count body. Also tenant-filtered — a count is a query and gets no exemption."""
        filter_clauses: list[dict[str, Any]] = [QueryBuilder.tenant_filter(ctx)]
        for field, value in (filters or {}).items():
            filter_clauses.append({"term": {f"metadata.{field}": value}})
        return {"query": {"bool": {"filter": filter_clauses}}}

    # --- leg-specific clauses ---------------------------------------------
    # These produce the `must` / `knn` fragments that get handed back into build().
    # They are clause factories, not query builders: none of them can emit a body.

    @staticmethod
    def lexical_clause(q: str, *, fuzzy: bool = False) -> list[dict[str, Any]]:
        """BM25 over title + body. Title is boosted 3x — a query term in the title is a much
        stronger relevance signal than the same term buried in paragraph nine."""
        if not q.strip():
            # match_all, NOT an empty `must`. An empty query is a legitimate "browse this
            # tenant" request (the contract suite asserts it does not explode), and it must
            # still return this tenant's documents rather than everything or nothing.
            return [{"match_all": {}}]

        return [
            {
                "multi_match": {
                    "query": q,
                    "fields": ["title^3", "body"],
                    "type": "best_fields",
                    # AUTO: 1-2 char terms are matched exactly, 3-5 allow one edit, 6+ allow
                    # two. A flat fuzziness of 2 turns "cat" into a match for "car", "bat",
                    # "cab"... and precision falls off a cliff.
                    **({"fuzziness": "AUTO", "prefix_length": 1} if fuzzy else {}),
                }
            }
        ]

    @staticmethod
    def knn_clause(vector: list[float], k: int) -> dict[str, Any]:
        """kNN clause fragment. `build()` is what attaches the tenant pre-filter to it —
        this function deliberately cannot produce a filterless query on its own."""
        return {"vector": vector, "k": k}
