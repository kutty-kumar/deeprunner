"""Search orchestration. `HybridRetriever` lives here because it is a *composition* of
retrievers, not an adapter to anything — it talks to no external system of its own.

Note the type hints: `Retriever`, `Fuser`, `Embedder` — interfaces, all of them. Nothing in
this module knows that OpenSearch exists. That is the seam working, and it is what makes the
"swap the vector leg for Qdrant" claim in ADR-002 a one-adapter change rather than a rewrite.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import re
import time
from typing import Any, Protocol

from dss.domain.errors import LexicalRetrievalError
from dss.domain.models import RankedList, SearchQuery, SearchResult, TenantContext
from dss.interfaces.embedder import Embedder
from dss.interfaces.fuser import Fuser
from dss.interfaces.retriever import Retriever
from dss.observability.logging import get_logger
from dss.observability.metrics import CACHE_COUNTER, DEGRADED_COUNTER, SEARCH_LATENCY

log = get_logger(__name__)

_WHITESPACE = re.compile(r"\s+")


class SearchCache(Protocol):
    """Only what the service needs. Not the Redis adapter's full surface — depending on that
    would drag an adapter type into a services/ signature and break the dependency rule."""

    async def get_results(self, ctx: TenantContext, key: str) -> SearchResult | None: ...
    async def set_results(self, ctx: TenantContext, key: str, result: SearchResult) -> None: ...
    async def get_embedding(self, text: str) -> list[float] | None: ...
    async def set_embedding(self, text: str, vector: list[float]) -> None: ...


# ---------------------------------------------------------------- HybridRetriever


class HybridRetriever(Retriever):
    """BM25 + kNN, issued concurrently, fused with RRF.

    Concurrency is not a micro-optimisation here — it is the latency budget. Sequential legs
    cost `bm25 + vector`; `asyncio.gather` costs `max(bm25, vector)`. At the HLD's numbers
    (20-80ms each) that is the difference between ~160ms and ~80ms on the retrieval stage.
    """

    def __init__(
        self,
        lexical: Retriever,
        vector: Retriever,
        fuser: Fuser,
        *,
        vector_timeout_ms: int = 150,
        overfetch: int = 5,
    ) -> None:
        self._lexical = lexical
        self._vector = vector
        self._fuser = fuser
        self._vector_timeout_s = vector_timeout_ms / 1000.0
        self._overfetch = overfetch

    @property
    def name(self) -> str:
        return "hybrid"

    async def retrieve(self, ctx: TenantContext, query: SearchQuery, k: int) -> RankedList:
        # Over-fetch. RRF needs depth in each list to have anything to fuse: if both legs
        # return exactly the top 10, fusion can only reorder 10 documents and the whole point
        # of hybrid — one leg surfacing something the other missed — cannot happen.
        depth = k * self._overfetch

        lex, vec = await asyncio.gather(
            self._lexical.retrieve(ctx, query, depth),
            self._vector_leg(ctx, query, depth),
            return_exceptions=True,
        )

        if isinstance(lex, BaseException):
            # BM25 is the floor. There is nothing to degrade to, so this is a 503.
            raise LexicalRetrievalError("lexical leg failed") from lex

        if isinstance(vec, BaseException):
            # ADR-005: degrade, don't fail. A slightly worse ranking beats a 503.
            reason = type(vec).__name__
            log.warning("vector_leg_degraded", error=str(vec), reason=reason)
            DEGRADED_COUNTER.labels(leg="vector", reason=reason).inc()
            return lex.model_copy(update={"degraded": "vector"})

        fused = self._fuser.fuse([lex, vec], k)
        # Facets come from the lexical leg — it is the one that runs the aggregation.
        #
        # `total` is deliberately NOT overridden with `lex.total`. The recall set of a hybrid
        # search is the *union* of both legs, and the vector leg routinely surfaces documents
        # the lexical leg never matched (that is the entire reason it is there). Reporting the
        # lexical count would produce the incoherent `"total": 1` next to three returned hits.
        # The fuser already takes max() across the legs, which is the honest floor.
        return fused.model_copy(update={"facets": lex.facets})

    async def _vector_leg(self, ctx: TenantContext, query: SearchQuery, k: int) -> RankedList:
        if query.embedding is None:
            # Either the query was empty or the embedder is circuit-broken. Nothing to search;
            # an empty list fuses cleanly into "lexical only".
            return RankedList(hits=[], retriever="vector")

        # The timeout is enforced HERE, not inside the retriever, because this is the layer
        # that owns the latency budget. A vector leg that takes 400ms has already lost — the
        # lexical results are sitting there ready to serve.
        async with asyncio.timeout(self._vector_timeout_s):
            return await self._vector.retrieve(ctx, query, k)


# ---------------------------------------------------------------- SearchService


class SearchService:
    def __init__(
        self,
        retriever: Retriever,
        embedder: Embedder,
        *,
        cache: SearchCache | None = None,
        max_page_size: int = 100,
    ) -> None:
        self._retriever = retriever
        self._embedder = embedder
        self._cache = cache
        self._max_page_size = max_page_size

    async def search(self, ctx: TenantContext, query: SearchQuery) -> SearchResult:
        started = time.perf_counter()
        query = query.model_copy(update={"size": min(query.size, self._max_page_size)})

        cache_key = self._cache_key(query)
        if self._cache is not None:
            cached = await self._cache.get_results(ctx, cache_key)
            if cached is not None:
                CACHE_COUNTER.labels(cache="results", outcome="hit").inc()
                SEARCH_LATENCY.labels(cache="hit", degraded="none").observe(
                    time.perf_counter() - started
                )
                return cached.model_copy(update={"cache_hit": True})
            CACHE_COUNTER.labels(cache="results", outcome="miss").inc()

        embedding, embed_failed = await self._embed(query)
        query = query.model_copy(update={"embedding": embedding})

        ranked = await self._retriever.retrieve(ctx, query, query.size)

        # Two distinct ways the vector leg can go missing, and BOTH must surface as degraded:
        #   * the retriever timed out / errored  -> HybridRetriever sets ranked.degraded
        #   * the embedder failed, so there was no vector to search with at all -> embed_failed
        # Only the first was reported originally, which meant an embedder outage degraded the
        # results *silently*: a 200 with lexical-only hits, no X-Degraded header, and — worse —
        # the thin result cached as if it were healthy. An empty query is NOT degraded: there
        # is simply nothing to embed.
        degraded = ranked.degraded or ("vector" if embed_failed else None)

        result = SearchResult(
            hits=ranked.hits,
            total=ranked.total,
            took_ms=int((time.perf_counter() - started) * 1000),
            degraded=degraded,
            cursor=_encode_cursor(ranked.hits[-1].sort if ranked.hits else None),
            facets=ranked.facets,
            cache_hit=False,
        )

        # Never cache a degraded result. It would pin a worse ranking in front of every caller
        # for the full TTL, long after the embedder recovered — turning a 30-second blip into
        # a minute of bad results for everyone who shares that cache key.
        if self._cache is not None and result.degraded is None:
            await self._cache.set_results(ctx, cache_key, result)

        SEARCH_LATENCY.labels(cache="miss", degraded=result.degraded or "none").observe(
            time.perf_counter() - started
        )
        return result

    async def _embed(self, query: SearchQuery) -> tuple[list[float] | None, bool]:
        """Returns `(vector, degraded)`. Never raises.

        An embedder failure is not a search failure (ADR-005) — but it is not a *non-event*
        either. The caller has to distinguish "no vector because the query was empty" from
        "no vector because the embedder is down", because only the second is degradation the
        client must be told about. Collapsing both to a bare `None` is what made an embedder
        outage silent.
        """
        if query.is_empty:
            # An empty query is a browse. There is nothing to embed, and a vector search
            # against a zero-information query returns arbitrary neighbours. Not degraded.
            return None, False

        text = _normalize(query.q)

        if self._cache is not None:
            cached = await self._cache.get_embedding(text)
            if cached is not None:
                CACHE_COUNTER.labels(cache="embedding", outcome="hit").inc()
                return cached, False
            CACHE_COUNTER.labels(cache="embedding", outcome="miss").inc()

        try:
            vectors = await self._embedder.embed([text])
        except Exception as exc:
            log.warning("query_embedding_failed_degrading", error=str(exc))
            DEGRADED_COUNTER.labels(leg="vector", reason="embed_failed").inc()
            return None, True

        if not vectors:
            return None, True

        if self._cache is not None:
            await self._cache.set_embedding(text, vectors[0])
        return vectors[0], False

    def _cache_key(self, query: SearchQuery) -> str:
        """The cache key must cover everything that changes the result — the normalised query,
        the filters, the page, the flags. Omitting `cursor` here would serve page 1 for page 2,
        which is the kind of bug that only shows up in production."""
        payload = {
            "q": _normalize(query.q),
            "size": query.size,
            "cursor": query.cursor,
            "filters": dict(sorted(query.filters.items())),
            "fuzzy": query.fuzzy,
            "facets": sorted(query.facets),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _normalize(q: str) -> str:
    """Case-fold and collapse whitespace. `  Hello   World ` and `hello world` are the same
    query and must share a cache entry — otherwise the Zipfian head fragments across dozens of
    keys and the result cache stops absorbing the load it exists to absorb."""
    return _WHITESPACE.sub(" ", q).strip().lower()


def _encode_cursor(sort: list[Any] | None) -> str | None:
    if not sort:
        return None
    raw = json.dumps(sort, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode()


def decode_cursor(cursor: str | None) -> list[Any] | None:
    """Opaque to the client on purpose: it is a `search_after` sort tuple, and letting callers
    construct one by hand would make the pagination contract impossible to change."""
    if not cursor:
        return None
    try:
        return list(json.loads(base64.urlsafe_b64decode(cursor.encode())))
    except (ValueError, binascii.Error, UnicodeDecodeError):
        # A malformed cursor is a client error, not a 500. The API layer turns this into a 400.
        return None
