"""Indexer dedupe + idempotency logic.

`_dedupe` is where the pipeline's correctness under at-least-once delivery is decided, and it
is pure — so it gets fast unit tests rather than a Kafka round trip.
"""

from __future__ import annotations

from dss.config import Settings
from dss.domain.models import index_id_for
from dss.workers.indexer import Indexer


def indexer() -> Indexer:
    # The dedupe logic touches neither collaborator, so passing None keeps this a pure test.
    return Indexer.__new__(Indexer)  # type: ignore[call-overload]


def upsert(tenant: str, doc: str, version: int = 1, **extra: object) -> dict[str, object]:
    return {
        "tenant_id": tenant,
        "doc_id": doc,
        "event_type": "document.upserted",
        "version": version,
        **extra,
    }


def delete(tenant: str, doc: str) -> dict[str, object]:
    return {"tenant_id": tenant, "doc_id": doc, "event_type": "document.deleted"}


class TestDedupe:
    def test_keeps_the_highest_version(self) -> None:
        """A document updated five times inside one poll window must be embedded ONCE, at its
        newest version. Embedding is by far the most expensive thing in the loop."""
        events = [upsert("t", "d", 1), upsert("t", "d", 3), upsert("t", "d", 2)]

        upserts, deletes = indexer()._dedupe(events)

        assert len(upserts) == 1
        assert upserts[0]["version"] == 3
        assert deletes == []

    def test_delete_always_beats_upsert_for_the_same_doc(self) -> None:
        """Regardless of version order. If an older upsert could win, a deleted document would
        be resurrected into the index — a data-leak bug, not a staleness bug."""
        events = [delete("t", "d"), upsert("t", "d", 99)]

        upserts, deletes = indexer()._dedupe(events)

        assert upserts == []
        assert [d for _, d in deletes] == ["d"]

    def test_delete_after_upsert_in_the_same_batch(self) -> None:
        events = [upsert("t", "d", 1), delete("t", "d")]

        upserts, deletes = indexer()._dedupe(events)

        assert upserts == []
        assert [d for _, d in deletes] == ["d"]

    def test_same_doc_id_across_tenants_is_not_collapsed(self) -> None:
        """doc_id is only unique WITHIN a tenant. Deduping on doc_id alone would let one
        tenant's write silently drop another's."""
        events = [upsert("a", "same", 1), upsert("b", "same", 1)]

        upserts, _ = indexer()._dedupe(events)

        assert len(upserts) == 2
        assert {e["tenant_id"] for e in upserts} == {"a", "b"}

    def test_malformed_events_are_skipped_not_fatal(self) -> None:
        """One bad payload must not stall the partition for every other tenant on it."""
        events = [{"garbage": True}, upsert("t", "d", 1), {"tenant_id": "t"}]

        upserts, _ = indexer()._dedupe(events)

        assert len(upserts) == 1

    def test_empty_batch(self) -> None:
        assert indexer()._dedupe([]) == ([], [])

    def test_whale_routing_is_carried_through(self) -> None:
        events = [delete("whale", "d")]
        _, deletes = indexer()._dedupe(events)
        ctx, _ = deletes[0]
        assert ctx.tenant_id == "whale"


class TestIndexId:
    def test_is_deterministic(self) -> None:
        """The property that makes a Kafka redelivery overwrite rather than duplicate."""
        assert index_id_for("acme", "doc-1") == index_id_for("acme", "doc-1")

    def test_is_tenant_scoped(self) -> None:
        """Two tenants can legitimately hold the same doc_id. They must not collide onto one
        OpenSearch _id, or one tenant's write would clobber the other's document."""
        assert index_id_for("acme", "doc-1") != index_id_for("globex", "doc-1")

    def test_has_no_delimiter_ambiguity(self) -> None:
        """sha256("a:bc") vs sha256("ab:c") — a naive concat without a delimiter would collide."""
        assert index_id_for("a", "bc") != index_id_for("ab", "c")


class TestSettings:
    def test_fuser_is_a_config_toggle(self) -> None:
        """LLD §11: swapping the fuser is an env var, not a refactor."""
        assert Settings(fuser="weighted").fuser == "weighted"
        assert Settings().fuser == "rrf"
