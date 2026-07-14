#!/usr/bin/env python
"""Relevance evaluation: nDCG@10 / recall@50 per retriever, straight into a markdown table.

    uv run --extra bench bench/relevance.py

This is what turns "hybrid is better, probably" into a number you can argue with. It is also
the test that would tell us to *revert* to BM25-only if the vector leg were not earning its
latency — which is the whole reason for measuring rather than asserting.

**Real embeddings, not the FakeEmbedder.** The scale benchmark (seed.py) uses synthetic vectors
because HNSW does not care what a vector means. Relevance is the exact opposite: it is entirely
about what the vectors mean, so this runs the real BAAI/bge-small-en-v1.5 model over a small
corpus. Two corpora, two questions (HLD §8).

**The query set is built to be honest about where hybrid helps.** It has three kinds of query:

  * `lexical`   — the query terms appear verbatim in the relevant documents. BM25 should win or
                  tie. If the vector leg beat BM25 here something is wrong with the test.
  * `semantic`  — paraphrases that share almost NO vocabulary with the relevant documents
                  ("staff joining process" vs "employee onboarding"). BM25 is structurally
                  incapable of these; this is the gap the vector leg exists to close.
  * `mixed`     — one anchor term plus paraphrase. Realistic search traffic.

A query set made only of `semantic` queries would make hybrid look like a miracle. One made only
of `lexical` queries would make it look pointless. The mix is roughly what a real query log looks
like, and it is stated here so the reader can discount it if they disagree.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
from dataclasses import dataclass
from datetime import UTC, datetime

from opensearchpy import AsyncOpenSearch

from dss.adapters.embedding.fastembed import FastEmbedEmbedder
from dss.adapters.fusion.rrf import RRFFuser
from dss.adapters.fusion.weighted import WeightedSumFuser
from dss.adapters.opensearch.bm25 import BM25Retriever
from dss.adapters.opensearch.mapping import index_body
from dss.adapters.opensearch.vector import VectorRetriever
from dss.adapters.opensearch.writer import OpenSearchIndexWriter
from dss.config import get_settings
from dss.domain.models import IndexableDocument, SearchQuery, TenantContext
from dss.interfaces.retriever import Retriever
from dss.services.search_service import HybridRetriever

REL_INDEX = "relevance_v1"
REL_ALIAS = "relevance"
CTX = TenantContext(tenant_id="eval")
# A second tenant holding a copy of the SAME documents. Isolation must hold under evaluation
# too — if it leaked, every metric below would be inflated by duplicate relevant documents.
NOISE = TenantContext(tenant_id="eval-noise")


@dataclass(frozen=True)
class Topic:
    name: str
    docs: list[tuple[str, str]]  # (title, body)


TOPICS: list[Topic] = [
    Topic(
        "onboarding",
        [
            (
                "Employee onboarding checklist",
                "New hires receive a laptop, a badge and payroll enrolment during their first week.",
            ),
            (
                "First week orientation",
                "Orientation covers the buddy programme, benefits enrolment and the staff handbook.",
            ),
            (
                "New starter paperwork",
                "Signed contracts, tax forms and emergency contacts must be collected before day one.",
            ),
        ],
    ),
    Topic(
        "incident",
        [
            (
                "Incident postmortem: cascading retries",
                "A retry storm saturated the connection pool and the service stopped responding.",
            ),
            (
                "Outage review process",
                "Every severity one event gets a blameless writeup with a timeline and action items.",
            ),
            (
                "On-call escalation policy",
                "Pages route to the primary responder, then the secondary after ten minutes.",
            ),
        ],
    ),
    Topic(
        "revenue",
        [
            (
                "Q3 revenue report",
                "Revenue grew twelve percent year over year, driven by cloud subscription growth.",
            ),
            (
                "Annual earnings summary",
                "Total income rose and profit margins expanded across all business units.",
            ),
            (
                "Sales forecast 2026",
                "Bookings are projected to increase in the enterprise segment next fiscal year.",
            ),
        ],
    ),
    Topic(
        "sharding",
        [
            (
                "Database sharding strategy",
                "Horizontal partitioning of Postgres by tenant identifier to scale writes beyond one node.",
            ),
            (
                "Scaling the write path",
                "Splitting a single primary into multiple shards keyed on customer id.",
            ),
            (
                "Partitioning large tables",
                "Range and hash partitioning trade off rebalancing cost against query locality.",
            ),
        ],
    ),
    Topic(
        "deployment",
        [
            (
                "Kubernetes deployment guide",
                "Rolling out a service to the cluster using blue-green deploys and health probes.",
            ),
            (
                "Release rollback procedure",
                "If error rates spike after a release, shift traffic back to the previous version.",
            ),
            (
                "Canary release checklist",
                "Send one percent of traffic to the new build and watch latency before ramping.",
            ),
        ],
    ),
    # Every document here carries a unique identifier — an error code, a ticket, a SKU. This is
    # the retrieval case dense vectors are worst at: an embedding of "ERR_POOL_EXHAUSTED" lands
    # near other angry-looking strings, not near the one document that actually contains it.
    # It is precisely why BM25 is the floor and why we never serve vector-only (ADR-005).
    Topic(
        "identifiers",
        [
            (
                "Runbook ERR_POOL_EXHAUSTED",
                "When the connection pool is exhausted the service emits ERR_POOL_EXHAUSTED and sheds load.",
            ),
            (
                "Runbook ERR_CONN_REFUSED",
                "ERR_CONN_REFUSED means the upstream listener is not accepting new sockets.",
            ),
            (
                "Change ticket CHG-88421",
                "CHG-88421 authorises the index alias swap during the Tuesday maintenance window.",
            ),
        ],
    ),
    Topic(
        "security",
        [
            (
                "Access control review",
                "Quarterly audit of who can reach production systems and why.",
            ),
            (
                "Credential rotation policy",
                "Secrets are rotated every ninety days and on any suspected compromise.",
            ),
            (
                "Least privilege guidelines",
                "Grant the narrowest permission that lets the job succeed, and expire it.",
            ),
        ],
    ),
]


@dataclass(frozen=True)
class Query:
    text: str
    topic: str
    kind: str  # lexical | semantic | mixed | exact
    # Exact-identifier queries are relevant to ONE specific document, not to a whole topic.
    # Grading them topically would score a retriever as "right" for returning two documents
    # that do not contain the identifier the user pasted in.
    doc_ids: tuple[str, ...] = ()


QUERIES: list[Query] = [
    # --- lexical: the words are IN the documents. BM25's home turf. -------------------
    Query("employee onboarding checklist", "onboarding", "lexical"),
    Query("payroll enrolment new hires", "onboarding", "lexical"),
    Query("incident postmortem", "incident", "lexical"),
    Query("on-call escalation policy", "incident", "lexical"),
    Query("quarterly revenue report", "revenue", "lexical"),
    Query("profit margins earnings", "revenue", "lexical"),
    Query("database sharding strategy", "sharding", "lexical"),
    Query("horizontal partitioning postgres", "sharding", "lexical"),
    Query("kubernetes deployment blue-green", "deployment", "lexical"),
    Query("canary release checklist", "deployment", "lexical"),
    Query("credential rotation policy", "security", "lexical"),
    Query("least privilege permissions", "security", "lexical"),
    # --- semantic: paraphrases sharing almost no vocabulary with the docs. -----------
    # BM25 cannot answer these at all. This is the gap the vector leg is bought to close.
    Query("what happens when someone joins the company", "onboarding", "semantic"),
    Query("getting a new team member set up", "onboarding", "semantic"),
    Query("writing up what went wrong after a failure", "incident", "semantic"),
    Query("who gets woken up when things break", "incident", "semantic"),
    Query("how much money did the business make", "revenue", "semantic"),
    Query("financial performance this year", "revenue", "semantic"),
    Query("splitting data across many machines", "sharding", "semantic"),
    Query("making the database handle more writes", "sharding", "semantic"),
    Query("shipping code safely to production", "deployment", "semantic"),
    Query("undoing a bad release", "deployment", "semantic"),
    Query("limiting who can touch production", "security", "semantic"),
    Query("changing passwords regularly", "security", "semantic"),
    # --- exact: paste-the-identifier queries. BM25 must win these; vectors cannot. --------
    Query("ERR_POOL_EXHAUSTED", "identifiers", "exact", doc_ids=("identifiers-0",)),
    Query("ERR_CONN_REFUSED", "identifiers", "exact", doc_ids=("identifiers-1",)),
    Query("CHG-88421", "identifiers", "exact", doc_ids=("identifiers-2",)),
    # --- mixed: one anchor term + paraphrase. What real traffic mostly looks like. ----
    Query("onboarding new staff process", "onboarding", "mixed"),
    Query("incident review after an outage", "incident", "mixed"),
    Query("revenue growth cloud business", "revenue", "mixed"),
    Query("sharding to scale writes", "sharding", "mixed"),
    Query("deployment rollback after errors", "deployment", "mixed"),
    Query("security access audit production", "security", "mixed"),
]


# Distractor vocabulary — topically adjacent business/eng prose that is NOT relevant to any
# judged query. Without these the corpus is 18 documents against a k of 50, every vector-based
# retriever trivially scores recall@50 = 1.000, and the benchmark discriminates between nothing.
# A relevance eval where every retriever wins is not a measurement, it is a formality.
DISTRACTOR_TERMS = (
    "meeting notes vendor contract procurement invoice travel policy expense claim office "
    "facilities parking desk booking printer supplies catering handbook timesheet holiday "
    "roadmap backlog sprint retrospective standup estimate story epic ticket triage "
    "monitoring dashboard alert threshold metric gauge counter histogram tracing span "
    "cache queue worker scheduler cron batch stream topic partition offset consumer "
    "encryption certificate rotation firewall proxy gateway router subnet ingress egress"
).split()


def make_distractors(n: int, rng: random.Random) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for i in range(n):
        title = " ".join(rng.sample(DISTRACTOR_TERMS, 3)).title()
        body = " ".join(rng.sample(DISTRACTOR_TERMS, 12))
        out.append((f"distractor-{i}", title, body))
    return out


async def build_corpus(
    client: AsyncOpenSearch, embedder: FastEmbedEmbedder, n_distractors: int
) -> dict[str, str]:
    settings = get_settings()

    await client.indices.delete(index=REL_INDEX, ignore=[404])
    await client.indices.create(
        index=REL_INDEX,
        body=index_body(dimension=settings.embedding_dim, shards=1, replicas=0),
    )
    await client.indices.put_alias(index=REL_INDEX, name=REL_ALIAS)

    writer = OpenSearchIndexWriter(
        client,
        alias=REL_ALIAS,
        index_name=REL_INDEX,
        dimension=settings.embedding_dim,
        shards=1,
        replicas=0,
    )

    flat: list[tuple[str, str, str, str]] = []  # (doc_id, topic, title, body)
    for topic in TOPICS:
        for i, (title, body) in enumerate(topic.docs):
            flat.append((f"{topic.name}-{i}", topic.name, title, body))

    rng = random.Random(7)
    for doc_id, title, body in make_distractors(n_distractors, rng):
        flat.append((doc_id, "distractor", title, body))

    # Real embeddings, batched — the same call the indexer makes in production.
    vectors = await embedder.embed([f"{t}\n\n{b}" for _, _, t, b in flat])

    docs: list[IndexableDocument] = []
    for (doc_id, topic, title, body), vec in zip(flat, vectors, strict=True):
        for ctx in (CTX, NOISE):
            docs.append(
                IndexableDocument(
                    tenant_id=ctx.tenant_id,
                    doc_id=doc_id,
                    title=title,
                    body=body,
                    metadata={"topic": topic},
                    embedding=vec,
                    version=1,
                    created_at=datetime.now(UTC),
                )
            )

    result = await writer.bulk_upsert(docs)
    assert result.ok, result.failed
    await client.indices.refresh(index=REL_ALIAS)

    # Distractors are deliberately absent from the ground truth: they are relevant to nothing.
    return {doc_id: topic for doc_id, topic, _, _ in flat if topic != "distractor"}


def build_retrievers(client: AsyncOpenSearch) -> dict[str, Retriever]:
    settings = get_settings()
    bm25 = BM25Retriever(client, alias=REL_ALIAS)
    vector = VectorRetriever(client, alias=REL_ALIAS)
    return {
        "BM25 only": bm25,
        "Vector only": vector,
        "Hybrid (RRF)": HybridRetriever(
            bm25,
            vector,
            RRFFuser(rank_constant=settings.rrf_rank_constant),
            vector_timeout_ms=10_000,
        ),
        "Hybrid (weighted)": HybridRetriever(
            bm25, vector, WeightedSumFuser(lexical_weight=0.5), vector_timeout_ms=10_000
        ),
    }


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG. Every relevant document counts the same — we have no graded
    judgements, and inventing a grading scale would be dressing up a guess as data."""
    import math

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


async def evaluate(
    retrievers: dict[str, Retriever], truth: dict[str, str], embedder: FastEmbedEmbedder
) -> dict[str, dict[str, float]]:
    by_topic: dict[str, set[str]] = {}
    for doc_id, topic in truth.items():
        by_topic.setdefault(topic, set()).add(doc_id)

    # Embed every query once and reuse across retrievers, exactly as SearchService does. Also
    # keeps the comparison fair: no retriever pays a different embedding cost.
    vectors = await embedder.embed([q.text for q in QUERIES])

    results: dict[str, dict[str, float]] = {}

    for name, retriever in retrievers.items():
        scores: dict[str, list[float]] = {
            "ndcg@10": [],
            "recall@50": [],
            "ndcg@10:lexical": [],
            "ndcg@10:semantic": [],
            "ndcg@10:mixed": [],
            "ndcg@10:exact": [],
        }
        latencies: list[float] = []

        for query, vec in zip(QUERIES, vectors, strict=True):
            relevant = set(query.doc_ids) if query.doc_ids else by_topic[query.topic]
            sq = SearchQuery(q=query.text, size=50, embedding=vec)

            import time

            start = time.perf_counter()
            ranked = await retriever.retrieve(CTX, sq, k=50)
            latencies.append((time.perf_counter() - start) * 1000)

            ids = [h.doc_id for h in ranked.hits]

            # Isolation check, inside the eval. If the noise tenant's copies leaked in, the
            # metrics would be quietly inflated and every number below would be a lie.
            assert len(ids) == len(set(ids)), f"{name} returned duplicate doc_ids — tenant leak?"

            n = ndcg_at_k(ids, relevant, 10)
            scores["ndcg@10"].append(n)
            scores["recall@50"].append(recall_at_k(ids, relevant, 50))
            scores[f"ndcg@10:{query.kind}"].append(n)

        latencies.sort()
        p95 = latencies[max(0, int(0.95 * len(latencies)) - 1)]
        results[name] = {k: (sum(v) / len(v) if v else 0.0) for k, v in scores.items()}
        results[name]["p95_ms"] = p95

    return results


def print_table(results: dict[str, dict[str, float]], n_docs: int) -> None:
    print(f"\n### Relevance ({len(QUERIES)} judged queries, {n_docs:,} documents)\n")
    print("| Retriever | nDCG@10 | recall@50 | p95 |")
    print("|---|---|---|---|")
    for name, r in results.items():
        print(f"| {name} | {r['ndcg@10']:.3f} | {r['recall@50']:.3f} | {r['p95_ms']:.0f} ms |")

    print("\n### nDCG@10 broken down by query type\n")
    print("| Retriever | lexical | semantic | mixed | exact |")
    print("|---|---|---|---|---|")
    for name, r in results.items():
        print(
            f"| {name} | {r['ndcg@10:lexical']:.3f} "
            f"| {r['ndcg@10:semantic']:.3f} | {r['ndcg@10:mixed']:.3f} "
            f"| {r['ndcg@10:exact']:.3f} |"
        )
    print(
        "\n`semantic` justifies the vector leg: those queries share almost no vocabulary with the\n"
        "documents they should match, and BM25 cannot retrieve them at any k.\n"
        "`exact` justifies the lexical leg, and is why we never serve vector-only: an embedding of\n"
        "`ERR_POOL_EXHAUSTED` lands near other angry-looking strings, not near the one document\n"
        "that contains it. Hybrid is the only column that is strong in BOTH."
    )


async def main_async(keep: bool, n_distractors: int) -> int:
    settings = get_settings()
    client = AsyncOpenSearch(hosts=[settings.opensearch_url], timeout=60)

    embedder = FastEmbedEmbedder(
        settings.embedding_model,
        dimension=settings.embedding_dim,
        timeout_s=60.0,  # a batch job with nobody waiting; the read-path deadline is irrelevant
    )
    embedder.load()

    try:
        print(f"building relevance corpus with REAL embeddings (+{n_distractors} distractors)...")
        truth = await build_corpus(client, embedder, n_distractors)
        print(
            f"  {len(truth)} judged documents across {len(TOPICS)} topics "
            f"+ {n_distractors} distractors, x2 tenants"
        )

        results = await evaluate(build_retrievers(client), truth, embedder)
        print_table(results, 18 + n_distractors)
    finally:
        if not keep:
            await client.indices.delete(index=REL_INDEX, ignore=[404])
        await embedder.aclose()
        await client.close()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keep", action="store_true", help="keep the relevance index afterwards")
    p.add_argument(
        "--distractors",
        type=int,
        default=2000,
        help="irrelevant documents the retrievers must sift through; 0 makes the eval trivial",
    )
    args = p.parse_args()
    return asyncio.run(main_async(args.keep, args.distractors))


if __name__ == "__main__":
    sys.exit(main())
