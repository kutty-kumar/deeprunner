"""THE contract suite.

Every `Retriever` implementation must pass this file **unchanged**. It is parametrized over
all three live implementations (bm25, vector, hybrid) via the `retriever` fixture, and a future
`QdrantVectorRetriever` is only a credible drop-in if it passes here too. That is what turns
"we could swap the vector leg" (ADR-002) from an aspiration into a testable claim.

The ABC in `interfaces/retriever.py` is documentation. *This* is the interface.

Note what is NOT asserted: ranking quality. That is `bench/relevance.py`'s job (nDCG/recall),
because "is this ranking good?" is a measurement, not a boolean. What is asserted here are the
properties that must hold for every retriever no matter how it ranks — above all, that a tenant
can never see another tenant's data.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dss.domain.models import IndexableDocument
from dss.interfaces.embedder import Embedder
from dss.interfaces.retriever import Retriever
from tests.conftest import TENANT_A, TENANT_B, make_query

pytestmark = [pytest.mark.contract, pytest.mark.integration, pytest.mark.asyncio]


class TestRetrieverContract:
    # --- tenant isolation: the one that actually matters ------------------

    async def test_never_returns_other_tenants_documents(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        """The whole design exists to make this test impossible to fail.

        `b1` is byte-for-byte identical to `a1`, so if isolation leaked it would not just
        appear — it would rank *first*, looking entirely legitimate.
        """
        query = await make_query(fake_embedder, "quarterly revenue report")

        result = await retriever.retrieve(TENANT_A, query, k=50)

        returned = {hit.doc_id for hit in result.hits}
        b_docs = {"b1", "b2", "b3"}
        assert not (returned & b_docs), (
            f"{retriever.name} leaked tenant-b documents into tenant-a's results: "
            f"{returned & b_docs}"
        )
        assert returned, "tenant-a should still get its own documents"

    async def test_isolation_holds_for_the_other_tenant_too(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        """Isolation is symmetric. A filter that happens to be right for tenant-a but wrong for
        tenant-b (e.g. a hardcoded default) would pass the test above and fail this one."""
        query = await make_query(fake_embedder, "quarterly revenue report")

        result = await retriever.retrieve(TENANT_B, query, k=50)

        returned = {hit.doc_id for hit in result.hits}
        assert not (returned & {"a1", "a2", "a3", "a4", "a5", "a6"})

    async def test_empty_query_still_isolates(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        """An empty query is a `match_all` browse — the single easiest way to accidentally
        return the entire index."""
        query = await make_query(fake_embedder, "")

        result = await retriever.retrieve(TENANT_A, query, k=100)

        assert not ({h.doc_id for h in result.hits} & {"b1", "b2", "b3"})

    # --- deletes ----------------------------------------------------------

    async def test_deleted_documents_never_surface(
        self,
        retriever: Retriever,
        fake_embedder: Embedder,
        index_writer,
        os_client,
        seeded_index: str,
    ) -> None:
        """ADR-003: deletes are synchronous in both stores precisely so this holds immediately,
        not eventually. A doc deleted a millisecond ago must not come back.

        The doc_id is per-retriever, and that is not incidental. OpenSearch retains a deleted
        document's version number for `index.gc_deletes` (60s by default), so re-creating the
        same _id at version=1 inside that window is rejected as a *version conflict* — the
        second and third parametrizations would silently fail to seed and then fail their own
        precondition. Distinct ids sidestep the tombstone entirely.
        """
        doc_id = f"doomed-{retriever.name}"
        title = "Temporary document about kubernetes"

        doomed = IndexableDocument(
            tenant_id=TENANT_A.tenant_id,
            doc_id=doc_id,
            title=title,
            body="This will be deleted and must never surface again.",
            embedding=(await fake_embedder.embed([title]))[0],
            version=1,
            created_at=datetime.now(UTC),
        )
        await index_writer.bulk_upsert([doomed])
        await os_client.indices.refresh(index=seeded_index)

        query = await make_query(fake_embedder, title)
        before = await retriever.retrieve(TENANT_A, query, k=50)
        assert doc_id in {h.doc_id for h in before.hits}, "precondition: it should be findable"

        await index_writer.delete(TENANT_A, doc_id)  # synchronous, refresh=True

        after = await retriever.retrieve(TENANT_A, query, k=50)
        assert doc_id not in {h.doc_id for h in after.hits}

    # --- robustness --------------------------------------------------------

    async def test_empty_query_does_not_explode(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        """An empty `q` is a legitimate browse request, not an error. It must not raise.

        It must NOT, however, be asserted to return hits — and that distinction is the contract
        being honest about what is universal. A pure vector leg has nothing to search with when
        there is no query to embed (a kNN search against a zero-information vector returns
        arbitrary neighbours, which is worse than nothing), so it correctly returns an empty
        list. BM25 and hybrid serve the browse. Demanding hits from every implementation would
        be encoding *BM25's* behaviour into the shared contract.
        """
        query = await make_query(fake_embedder, "")

        result = await retriever.retrieve(TENANT_A, query, k=10)

        assert result.hits is not None
        # Whatever comes back — including nothing — is still this tenant's.
        assert not ({h.doc_id for h in result.hits} & {"b1", "b2", "b3"})

    async def test_browse_returns_documents_when_the_lexical_leg_is_present(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        """The other half of the empty-query story: for any retriever with a lexical leg, an
        empty query is a browse and must return this tenant's documents rather than an empty
        page that reads as "you have no documents"."""
        if retriever.name == "vector":
            pytest.skip("a vector-only retriever has nothing to browse with; see the test above")

        result = await retriever.retrieve(TENANT_A, await make_query(fake_embedder, ""), k=10)

        assert result.hits

    async def test_nonsense_query_does_not_explode(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        query = await make_query(fake_embedder, "zzzz qqqq xxxx nonexistentterm")
        result = await retriever.retrieve(TENANT_A, query, k=10)
        assert not ({h.doc_id for h in result.hits} & {"b1", "b2", "b3"})

    async def test_respects_k(self, retriever: Retriever, fake_embedder: Embedder) -> None:
        query = await make_query(fake_embedder, "revenue")

        for k in (1, 2, 3):
            result = await retriever.retrieve(TENANT_A, query, k=k)
            assert len(result.hits) <= k, f"{retriever.name} returned more than k={k} hits"

    async def test_pagination_is_stable_across_calls(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        """The same query issued twice must produce the same order.

        Non-determinism here is not cosmetic: `search_after` cursors are built from the sort
        key of the last hit, so an unstable order silently skips or repeats documents between
        pages. This is why QueryBuilder always sorts on (_score, doc_id) and pins `preference`
        to the tenant — without the doc_id tiebreak, equal-scoring documents swap places
        between calls.
        """
        query = await make_query(fake_embedder, "deployment cluster")

        first = await retriever.retrieve(TENANT_A, query, k=5)
        second = await retriever.retrieve(TENANT_A, query, k=5)

        assert [h.doc_id for h in first.hits] == [h.doc_id for h in second.hits]

    async def test_scores_are_descending(
        self, retriever: Retriever, fake_embedder: Embedder
    ) -> None:
        """Order IS the output. A retriever that returns hits out of score order is broken
        regardless of what its scores mean."""
        query = await make_query(fake_embedder, "revenue growth")
        result = await retriever.retrieve(TENANT_A, query, k=10)

        scores = [h.score for h in result.hits]
        assert scores == sorted(scores, reverse=True)

    async def test_name_is_stable(self, retriever: Retriever) -> None:
        assert retriever.name
        assert retriever.name == retriever.name
