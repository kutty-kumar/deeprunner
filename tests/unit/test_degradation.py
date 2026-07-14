"""ADR-005 — degrade, don't fail. These are the tests for the behaviour that most distinguishes
this service from one that returns a 503 the moment a model container wobbles.

Pure unit tests: fake retrievers, no containers. The degradation policy is control flow, and
control flow deserves fast tests.
"""

from __future__ import annotations

import asyncio

import pytest

from dss.adapters.embedding.fake import FakeEmbedder
from dss.adapters.fusion.rrf import RRFFuser
from dss.domain.errors import LexicalRetrievalError, VectorRetrievalError
from dss.domain.models import Hit, RankedList, SearchQuery, TenantContext
from dss.interfaces.retriever import Retriever
from dss.services.search_service import HybridRetriever, SearchService

pytestmark = pytest.mark.asyncio

CTX = TenantContext(tenant_id="acme")


class StubRetriever(Retriever):
    def __init__(self, name: str, hits: list[str], *, fail=None, delay_s: float = 0.0) -> None:
        self._name = name
        self._hits = hits
        self._fail = fail
        self._delay = delay_s
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    async def retrieve(self, ctx: TenantContext, query: SearchQuery, k: int) -> RankedList:
        self.calls += 1
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._fail:
            raise self._fail
        return RankedList(
            hits=[
                # `sort` is populated the way OpenSearch populates it — QueryBuilder always
                # sorts on (_score, doc_id), so every real hit carries one. Omitting it here
                # would make the stub silently unable to produce a cursor, and the paging tests
                # would pass against a stub that cannot page.
                Hit(
                    doc_id=d, score=float(len(self._hits) - i), sort=[float(len(self._hits) - i), d]
                )
                for i, d in enumerate(self._hits)
            ],
            total=len(self._hits),
            retriever=self._name,
        )


def hybrid(lex: Retriever, vec: Retriever, *, timeout_ms: int = 150) -> HybridRetriever:
    return HybridRetriever(lex, vec, RRFFuser(), vector_timeout_ms=timeout_ms)


class TestVectorLegDegrades:
    async def test_vector_failure_serves_lexical_results(self) -> None:
        lex = StubRetriever("bm25", ["a", "b"])
        vec = StubRetriever("vector", [], fail=VectorRetrievalError("boom"))

        result = await hybrid(lex, vec).retrieve(CTX, SearchQuery(q="x", embedding=[0.1]), k=10)

        assert [h.doc_id for h in result.hits] == ["a", "b"]
        assert result.degraded == "vector", "the degradation must be announced, not silent"

    async def test_vector_timeout_serves_lexical_results(self) -> None:
        """A vector leg that takes 400ms has already lost — the lexical results are sitting
        right there. We do not wait for it."""
        lex = StubRetriever("bm25", ["a"])
        slow = StubRetriever("vector", ["v"], delay_s=1.0)

        result = await hybrid(lex, slow, timeout_ms=50).retrieve(
            CTX, SearchQuery(q="x", embedding=[0.1]), k=10
        )

        assert [h.doc_id for h in result.hits] == ["a"]
        assert result.degraded == "vector"

    async def test_lexical_failure_is_fatal(self) -> None:
        """BM25 is the floor. We never serve vector-only: dense retrieval silently misses exact
        matches (error codes, product SKUs, names), so a "successful" vector-only response would
        quietly change the meaning of the results."""
        lex = StubRetriever("bm25", [], fail=LexicalRetrievalError("down"))
        vec = StubRetriever("vector", ["v1", "v2"])

        with pytest.raises(LexicalRetrievalError):
            await hybrid(lex, vec).retrieve(CTX, SearchQuery(q="x", embedding=[0.1]), k=10)

    async def test_both_legs_are_issued_concurrently(self) -> None:
        """The latency budget depends on this being max(a, b), not a + b. Two 100ms legs must
        finish in ~100ms, not ~200ms."""
        lex = StubRetriever("bm25", ["a"], delay_s=0.1)
        vec = StubRetriever("vector", ["v"], delay_s=0.1)

        start = asyncio.get_running_loop().time()
        await hybrid(lex, vec, timeout_ms=5_000).retrieve(
            CTX, SearchQuery(q="x", embedding=[0.1]), k=10
        )
        elapsed = asyncio.get_running_loop().time() - start

        assert elapsed < 0.18, f"legs appear to run sequentially: took {elapsed:.3f}s"

    async def test_healthy_path_fuses_and_is_not_degraded(self) -> None:
        lex = StubRetriever("bm25", ["shared", "lex"])
        vec = StubRetriever("vector", ["shared", "vec"])

        result = await hybrid(lex, vec).retrieve(CTX, SearchQuery(q="x", embedding=[0.1]), k=10)

        assert result.degraded is None
        assert result.hits[0].doc_id == "shared", "both legs agreed; it must win"

    async def test_overfetch_gives_rrf_depth_to_work_with(self) -> None:
        """RRF needs more than the top-k from each leg, or fusion can only reorder what both
        legs already agreed on."""
        lex = StubRetriever("bm25", ["a"])
        vec = StubRetriever("vector", ["b"])
        h = HybridRetriever(lex, vec, RRFFuser(), overfetch=5)

        captured: list[int] = []
        original = lex.retrieve

        async def spy(ctx, query, k):
            captured.append(k)
            return await original(ctx, query, k)

        lex.retrieve = spy  # type: ignore[method-assign]
        await h.retrieve(CTX, SearchQuery(q="x", embedding=[0.1]), k=10)

        assert captured == [50], "expected k*overfetch = 10*5 = 50"


class TestEmbedderDegrades:
    async def test_embedder_failure_is_reported_not_swallowed(self) -> None:
        """The bug this test was written for: an embedder outage produced lexical-only results
        with `degraded: null` and no X-Degraded header — a silently worse ranking that also got
        written into the cache as if it were healthy."""
        lex = StubRetriever("bm25", ["a", "b"])
        vec = StubRetriever("vector", ["v"])
        service = SearchService(hybrid(lex, vec), FakeEmbedder(fail=True))

        result = await service.search(CTX, SearchQuery(q="revenue", size=10))

        assert [h.doc_id for h in result.hits] == ["a", "b"]
        assert result.degraded == "vector"
        assert vec.calls == 0, "no vector to search with; the leg must be skipped entirely"

    async def test_empty_query_is_not_degraded(self) -> None:
        """An empty query is a browse. There is nothing to embed, and that is not a failure —
        reporting it as degraded would cry wolf on every browse request."""
        lex = StubRetriever("bm25", ["a"])
        vec = StubRetriever("vector", ["v"])
        service = SearchService(hybrid(lex, vec), FakeEmbedder())

        result = await service.search(CTX, SearchQuery(q="", size=10))

        assert result.degraded is None

    async def test_healthy_embedder_reaches_the_vector_leg(self) -> None:
        lex = StubRetriever("bm25", ["a"])
        vec = StubRetriever("vector", ["v"])
        service = SearchService(hybrid(lex, vec), FakeEmbedder())

        result = await service.search(CTX, SearchQuery(q="revenue", size=10))

        assert vec.calls == 1
        assert result.degraded is None
