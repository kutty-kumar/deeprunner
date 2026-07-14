"""SearchService: cache keys, cursors, and the caching policy."""

from __future__ import annotations

import pytest

from dss.adapters.embedding.fake import FakeEmbedder
from dss.adapters.fusion.rrf import RRFFuser
from dss.domain.models import Hit, RankedList, SearchQuery, SearchResult, TenantContext
from dss.interfaces.retriever import Retriever
from dss.services.search_service import (
    HybridRetriever,
    SearchService,
    _normalize,
    decode_cursor,
)
from tests.unit.test_degradation import StubRetriever

pytestmark = pytest.mark.asyncio

CTX = TenantContext(tenant_id="acme")
OTHER = TenantContext(tenant_id="globex")


class SpyCache:
    """An in-memory stand-in with the same epoch semantics as the Redis adapter."""

    def __init__(self) -> None:
        self.results: dict[str, SearchResult] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.epochs: dict[str, int] = {}
        self.sets = 0

    def _key(self, ctx: TenantContext, key: str) -> str:
        return f"{ctx.tenant_id}:{self.epochs.get(ctx.tenant_id, 0)}:{key}"

    async def get_results(self, ctx: TenantContext, key: str) -> SearchResult | None:
        return self.results.get(self._key(ctx, key))

    async def set_results(self, ctx: TenantContext, key: str, result: SearchResult) -> None:
        self.sets += 1
        self.results[self._key(ctx, key)] = result

    async def get_embedding(self, text: str) -> list[float] | None:
        return self.embeddings.get(text)

    async def set_embedding(self, text: str, vector: list[float]) -> None:
        self.embeddings[text] = vector

    async def bump_epoch(self, tenant_id: str) -> int:
        self.epochs[tenant_id] = self.epochs.get(tenant_id, 0) + 1
        return self.epochs[tenant_id]


def service(cache: SpyCache | None = None, embedder: FakeEmbedder | None = None) -> SearchService:
    lex: Retriever = StubRetriever("bm25", ["a", "b"])
    vec: Retriever = StubRetriever("vector", ["a", "c"])
    hybrid = HybridRetriever(lex, vec, RRFFuser(), vector_timeout_ms=5_000)
    return SearchService(hybrid, embedder or FakeEmbedder(), cache=cache)


class TestResultCache:
    async def test_second_identical_search_is_a_hit(self) -> None:
        cache = SpyCache()
        svc = service(cache)

        first = await svc.search(CTX, SearchQuery(q="revenue", size=10))
        second = await svc.search(CTX, SearchQuery(q="revenue", size=10))

        assert first.cache_hit is False
        assert second.cache_hit is True

    async def test_cache_is_tenant_scoped(self) -> None:
        """The single most dangerous cache bug available: serving tenant A's results to B."""
        cache = SpyCache()
        svc = service(cache)

        await svc.search(CTX, SearchQuery(q="revenue", size=10))
        other = await svc.search(OTHER, SearchQuery(q="revenue", size=10))

        assert other.cache_hit is False

    async def test_epoch_bump_invalidates_the_tenant(self) -> None:
        cache = SpyCache()
        svc = service(cache)

        await svc.search(CTX, SearchQuery(q="revenue", size=10))
        assert (await svc.search(CTX, SearchQuery(q="revenue", size=10))).cache_hit is True

        await cache.bump_epoch(CTX.tenant_id)  # what DELETE /documents does

        assert (await svc.search(CTX, SearchQuery(q="revenue", size=10))).cache_hit is False

    async def test_degraded_results_are_never_cached(self) -> None:
        """Caching a degraded result would pin a worse ranking in front of every caller for the
        full TTL — long after the embedder recovered. A 30-second blip becomes a minute of bad
        results for everyone sharing that key."""
        cache = SpyCache()
        svc = service(cache, embedder=FakeEmbedder(fail=True))

        result = await svc.search(CTX, SearchQuery(q="revenue", size=10))

        assert result.degraded == "vector"
        assert cache.sets == 0

    async def test_paging_does_not_collide_in_the_cache(self) -> None:
        """Omitting the cursor from the cache key serves page 1 in response to page 2."""
        cache = SpyCache()
        svc = service(cache)

        await svc.search(CTX, SearchQuery(q="revenue", size=10))
        page2 = await svc.search(CTX, SearchQuery(q="revenue", size=10, cursor=[1.0, "a"]))

        assert page2.cache_hit is False

    async def test_filters_are_part_of_the_key(self) -> None:
        cache = SpyCache()
        svc = service(cache)

        await svc.search(CTX, SearchQuery(q="revenue", size=10))
        filtered = await svc.search(
            CTX, SearchQuery(q="revenue", size=10, filters={"dept": "finance"})
        )

        assert filtered.cache_hit is False


class TestEmbeddingCache:
    async def test_repeat_query_skips_the_model(self) -> None:
        cache = SpyCache()
        embedder = FakeEmbedder()
        svc = service(cache, embedder)

        await svc.search(CTX, SearchQuery(q="revenue", size=10))
        await svc.search(OTHER, SearchQuery(q="revenue", size=10))  # different tenant!

        assert len(embedder.calls) == 1, (
            "the embedding of a string is not tenant data — it must be shared across tenants"
        )


class TestNormalisation:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("  Hello   World ", "hello world"),
            ("REVENUE", "revenue"),
            ("a\t\nb", "a b"),
        ],
    )
    def test_queries_are_normalised(self, raw: str, expected: str) -> None:
        """Without this the Zipfian head fragments across dozens of keys and the result cache
        stops absorbing the load it exists to absorb."""
        assert _normalize(raw) == expected


class TestCursor:
    async def test_cursor_round_trips(self) -> None:
        svc = service()
        result = await svc.search(CTX, SearchQuery(q="revenue", size=10))
        assert result.cursor is not None
        assert decode_cursor(result.cursor) is not None

    def test_malformed_cursor_is_rejected_not_crashed(self) -> None:
        """A bad cursor is a client error (400), never a 500."""
        assert decode_cursor("!!!not-base64!!!") is None
        assert decode_cursor("YWJj") is None  # valid base64, not valid JSON
        assert decode_cursor(None) is None

    async def test_no_hits_means_no_cursor(self) -> None:
        lex: Retriever = StubRetriever("bm25", [])
        vec: Retriever = StubRetriever("vector", [])
        svc = SearchService(
            HybridRetriever(lex, vec, RRFFuser(), vector_timeout_ms=5_000), FakeEmbedder()
        )

        result = await svc.search(CTX, SearchQuery(q="nothing", size=10))

        assert result.cursor is None


class TestPageSizeClamp:
    async def test_size_is_clamped(self) -> None:
        """An unclamped `size` lets a caller ask for 10,000 hits and take the cluster with them."""
        svc = SearchService(
            HybridRetriever(StubRetriever("bm25", ["a"]), StubRetriever("vector", []), RRFFuser()),
            FakeEmbedder(),
            max_page_size=25,
        )

        # Pydantic caps at the API edge; the service enforces it again as defence in depth.
        result = await svc.search(CTX, SearchQuery(q="x", size=10_000))
        assert len(result.hits) <= 25


class TestFakeEmbedderDeterminism:
    async def test_same_text_same_vector(self) -> None:
        """The property the whole test suite's reproducibility rests on."""
        e = FakeEmbedder()
        first = await e.embed(["quarterly revenue"])
        second = await e.embed(["quarterly revenue"])
        assert first == second

    async def test_vectors_are_unit_normalised(self) -> None:
        """OpenSearch's `cosinesimil` space assumes it."""
        e = FakeEmbedder()
        (vec,) = await e.embed(["anything at all"])
        assert sum(v * v for v in vec) == pytest.approx(1.0, abs=1e-6)

    async def test_empty_text_does_not_produce_a_zero_vector(self) -> None:
        """A zero vector has no direction — cosine similarity against it is undefined."""
        e = FakeEmbedder()
        (vec,) = await e.embed([""])
        assert sum(v * v for v in vec) == pytest.approx(1.0, abs=1e-6)


class TestRankedListShape:
    def test_hit_carries_its_sort_key(self) -> None:
        rl = RankedList(hits=[Hit(doc_id="a", score=1.0, sort=[1.0, "a"])], retriever="bm25")
        assert rl.hits[0].sort == [1.0, "a"]
