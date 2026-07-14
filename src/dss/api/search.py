"""GET /search — hybrid retrieval.

    GET /search?q=...&tenant=...&size=10&cursor=...

`?tenant=` is accepted because the assignment specifies it. It is NOT authoritative: it is
validated against the JWT claim in `get_tenant_context` and 403'd on mismatch.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field

from dss.api.deps import LimitedTenantCtx
from dss.domain.errors import ValidationError
from dss.domain.models import DegradedLeg, Facet, SearchQuery
from dss.services.search_service import SearchService, decode_cursor

router = APIRouter(tags=["search"])

MAX_Q_LEN = 1024


class HitOut(BaseModel):
    id: str
    title: str | None = None
    score: float
    highlights: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchOut(BaseModel):
    hits: list[HitOut]
    total: int
    took_ms: int
    # null normally; "vector" when the semantic leg was circuit-broken or timed out. This is
    # reported in the body AND the X-Degraded header, and the status stays 200 — the result is
    # usable, just ranked with one signal instead of two (ADR-005).
    degraded: DegradedLeg | None = None
    cursor: str | None = None
    facets: list[Facet] = Field(default_factory=list)


@router.get("/search", response_model=SearchOut, summary="Hybrid search (BM25 + kNN, RRF)")
async def search(
    request: Request,
    response: Response,
    ctx: LimitedTenantCtx,
    q: Annotated[str, Query(max_length=MAX_Q_LEN, description="Query text.")] = "",
    size: Annotated[int, Query(ge=1, le=100)] = 10,
    cursor: Annotated[str | None, Query(description="Opaque search_after cursor.")] = None,
    fuzzy: Annotated[bool, Query(description="Typo tolerance on the lexical leg.")] = False,
    facets: Annotated[list[str] | None, Query(description="metadata fields to facet on.")] = None,
    filters: Annotated[
        list[str] | None, Query(description="Repeatable `field:value` metadata filter.")
    ] = None,
    # Declared so it appears in the OpenAPI schema and is not rejected as an unknown param.
    # The real handling is in get_tenant_context, which 403s if it disagrees with the token.
    tenant: Annotated[
        str | None, Query(description="Compat only. Validated against the JWT.")
    ] = None,
) -> SearchOut:
    service: SearchService = request.app.state.search_service

    decoded = decode_cursor(cursor)
    if cursor and decoded is None:
        raise ValidationError("malformed cursor")

    query = SearchQuery(
        q=q,
        size=size,
        cursor=decoded,
        filters=_parse_filters(filters),
        fuzzy=fuzzy,
        facets=facets or [],
    )

    result = await service.search(ctx, query)

    response.headers["X-Cache"] = "HIT" if result.cache_hit else "MISS"
    if result.degraded:
        response.headers["X-Degraded"] = result.degraded
    remaining = getattr(request.state, "rate_limit_remaining", None)
    if remaining is not None:
        response.headers["X-RateLimit-Remaining"] = str(remaining)

    return SearchOut(
        hits=[
            HitOut(
                id=h.doc_id,
                title=h.title,
                score=h.score,
                highlights=h.highlights,
                metadata=h.metadata,
            )
            for h in result.hits
        ],
        total=result.total,
        took_ms=result.took_ms,
        degraded=result.degraded,
        cursor=result.cursor,
        facets=result.facets,
    )


def _parse_filters(raw: list[str] | None) -> dict[str, Any]:
    """`?filters=dept:finance&filters=year:2024` -> {"dept": "finance", "year": "2024"}."""
    parsed: dict[str, Any] = {}
    for item in raw or []:
        field, sep, value = item.partition(":")
        if not sep or not field.strip():
            raise ValidationError(f"malformed filter {item!r}; expected field:value")
        parsed[field.strip()] = value.strip()
    return parsed
