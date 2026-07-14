"""OpenSearch response -> domain models. Shared by both retrieval legs so a change to the
hit shape cannot drift between them."""

from __future__ import annotations

from typing import Any

from dss.domain.models import Facet, FacetBucket, Hit, RankedList


def parse_hits(resp: dict[str, Any], *, retriever: str) -> RankedList:
    raw = resp.get("hits", {})
    hits: list[Hit] = []

    for h in raw.get("hits", []):
        source = h.get("_source", {})
        hits.append(
            Hit(
                doc_id=source.get("doc_id") or h["_id"],
                score=float(h.get("_score") or 0.0),
                title=source.get("title"),
                metadata=source.get("metadata") or {},
                highlights=_highlights(h.get("highlight", {})),
                # Carried through fusion so the last surviving hit can mint the next cursor.
                sort=h.get("sort"),
            )
        )

    total = raw.get("total", {})
    return RankedList(
        hits=hits,
        total=int(total.get("value", 0)) if isinstance(total, dict) else int(total or 0),
        retriever=retriever,
    )


def _highlights(highlight: dict[str, list[str]]) -> list[str]:
    # Title fragments first — a title match is the more informative snippet to show.
    return [*highlight.get("title", []), *highlight.get("body", [])]


def parse_facets(resp: dict[str, Any]) -> list[Facet]:
    facets: list[Facet] = []
    for key, agg in (resp.get("aggregations") or {}).items():
        if not key.startswith("facet_"):
            continue
        facets.append(
            Facet(
                field=key.removeprefix("facet_"),
                buckets=[
                    FacetBucket(key=str(b["key"]), count=int(b["doc_count"]))
                    for b in agg.get("buckets", [])
                ],
            )
        )
    return facets
