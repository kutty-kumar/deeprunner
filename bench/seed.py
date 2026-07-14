#!/usr/bin/env python
"""Checkpointed corpus seeder with a deliberately skewed tenant distribution.

    uv run --extra bench bench/seed.py --target 100000
    uv run --extra bench bench/seed.py --target 1000000 --checkpoints 100000,500000,1000000

Two design decisions worth stating up front, because both look like shortcuts and neither is:

**Synthetic vectors, not real embeddings.** HLD §8 calls for this explicitly. Embedding 1M
documents with the real ONNX model takes hours of CPU and measures *fastembed's* throughput,
which is not the question. The scale corpus exists to answer "what does p95 do as the corpus
grows, and how much memory does the HNSW graph eat" — and HNSW does not care whether a vector
came from a language model or a hash, only how many there are and how they are distributed.
Relevance is measured separately, on a real corpus, in `relevance.py`. Two corpora, two
questions (HLD §8).

**The tenant distribution is a power law, not uniform.** One whale at ~60% of the corpus, a few
mid-size tenants, and a long tail of ~50 small ones. A uniform distribution would make the
benchmark look great and tell you nothing: the interesting question in a shared-index design is
whether the whale's shards drag a small tenant's p95 down with them (the noisy-neighbour
effect), and you cannot observe that in a corpus where every tenant is the same size.

Writes go straight to OpenSearch via the bulk API, bypassing Kafka and the embedder. That is
deliberate: this seeds the *search* benchmark, and pushing 1M documents through the async
pipeline would be measuring the indexer, which has its own numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from opensearchpy import AsyncOpenSearch
from opensearchpy.helpers import async_bulk

from dss.adapters.opensearch.mapping import index_body
from dss.config import get_settings
from dss.domain.models import index_id_for

# --- corpus vocabulary -----------------------------------------------------
# Zipfian-ish: a few very common terms, a long tail of rare ones. A uniform vocabulary makes
# BM25's IDF meaningless and every query match everything, which would flatter the benchmark.
COMMON = "revenue report quarterly annual summary growth strategy plan review update".split()
MID = (
    "kubernetes postgres latency throughput migration incident postmortem deployment cluster "
    "shard replica index pipeline throughput budget forecast compliance audit vendor"
).split()
RARE = (
    "hnsw quantization tokenizer idempotency backpressure circuitbreaker reconciliation "
    "provisioning observability canary rollback saturation eviction cardinality"
).split()

DEPTS = ["finance", "eng", "hr", "legal", "sales", "ops"]
YEARS = ["2022", "2023", "2024", "2025", "2026"]


@dataclass
class TenantSpec:
    tenant_id: str
    weight: float
    tier: str
    routing_key: str | None = None


@dataclass
class Checkpoint:
    docs: int
    seconds: float
    index_size_mb: float
    heap_used_pct: float
    # p95 measured AT this corpus size. HLD §8: "seed at checkpoints and measure p95 at each" —
    # HNSW search is roughly logarithmic in corpus size, so three points on the curve extrapolate
    # to a defensible claim about 10M instead of a hand-wave.
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    whale_p95_ms: float = 0.0
    small_p95_ms: float = 0.0
    docs_per_s: float = field(init=False)

    def __post_init__(self) -> None:
        self.docs_per_s = self.docs / self.seconds if self.seconds else 0.0


def tenant_distribution(n_small: int = 50) -> list[TenantSpec]:
    """One whale, a few mid-tenants, a long tail. Weights sum to 1.0.

    This shape is the point of the benchmark, not decoration — see the module docstring.
    """
    specs = [
        # The whale gets a routing key: its documents are pinned to a single shard, so its
        # traffic cannot drag the long tail's p95 down with it (ADR-006). Toggle this off to
        # reproduce the noisy-neighbour problem the routing exists to fix.
        TenantSpec("whale-co", 0.60, "whale", routing_key="whale-co"),
        TenantSpec("mid-1", 0.10, "standard"),
        TenantSpec("mid-2", 0.08, "standard"),
        TenantSpec("mid-3", 0.07, "standard"),
    ]
    tail_weight = 1.0 - sum(s.weight for s in specs)
    for i in range(n_small):
        specs.append(TenantSpec(f"small-{i:03d}", tail_weight / n_small, "standard"))
    return specs


def pick_tenant(specs: list[TenantSpec], rng: random.Random) -> TenantSpec:
    r = rng.random()
    cumulative = 0.0
    for spec in specs:
        cumulative += spec.weight
        if r <= cumulative:
            return spec
    return specs[-1]


def synthetic_vector(rng: random.Random, dim: int) -> list[float]:
    """A random unit vector.

    Unit-normalised because the index uses `cosinesimil`, which assumes it. Random direction
    because HNSW's search cost depends on graph connectivity and corpus size, not on whether
    the vectors carry meaning — and pretending otherwise would be measuring the wrong thing.
    """
    vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def make_document(i: int, spec: TenantSpec, rng: random.Random, dim: int) -> dict:
    title_terms = rng.sample(COMMON, 2) + rng.sample(MID, 1)
    body_terms = rng.sample(COMMON, 3) + rng.sample(MID, 5) + rng.sample(RARE, rng.randint(1, 3))
    doc_id = f"{spec.tenant_id}-{i}"

    source = {
        "tenant_id": spec.tenant_id,
        "doc_id": doc_id,
        "title": " ".join(title_terms).title(),
        "body": " ".join(body_terms * 3),  # ~30 terms, a realistic short document
        "metadata": {"dept": rng.choice(DEPTS), "year": rng.choice(YEARS)},
        "embedding": synthetic_vector(rng, dim),
        "created_at": datetime.now(UTC).isoformat(),
        "version": 1,
    }

    # `_source` explicitly, NOT `**source`. Spreading it puts a bare `version` key at the top
    # level of the action, where opensearch-py's bulk helper reads it as the *optimistic
    # concurrency* directive rather than a document field — and the whole bulk request 400s with
    # "internal versioning can not be used for optimistic concurrency control".
    action = {
        "_op_type": "index",
        "_index": "documents",
        "_id": index_id_for(spec.tenant_id, doc_id),
        "_source": source,
    }
    if spec.routing_key:
        action["_routing"] = spec.routing_key
    return action


def mint_token(tenant_id: str) -> str:
    """Mint a bearer token for the benchmark.

    Local rather than imported from scripts/dev.py: `bench/` and `scripts/` are sibling script
    directories, not packages, so neither is importable from the other. Duplicating six lines
    beats making them both packages to share them.
    """
    import jwt

    settings = get_settings()
    now = datetime.now(UTC)
    claims = {
        "sub": f"bench@{tenant_id}",
        "tenant_id": tenant_id,
        "iat": now,
        "exp": now + timedelta(hours=6),
    }
    return jwt.encode(claims, settings.jwt_secret, algorithm=settings.jwt_algorithm)


async def register_tenants(specs: list[TenantSpec]) -> None:
    """The API resolves tenant policy from Postgres, so the benchmark tenants must exist there
    or every request 401s with 'unknown tenant'."""
    from sqlalchemy import text as sql

    from dss.adapters.db.engine import create_engine

    engine = create_engine(get_settings().postgres_dsn)
    async with engine.begin() as conn:
        for spec in specs:
            await conn.execute(
                sql(
                    """
                    INSERT INTO tenants (id, name, tier, routing_key, rate_limit_rps)
                    VALUES (:id, :id, :tier, :routing, 100000)
                    ON CONFLICT (id) DO UPDATE
                       SET tier = EXCLUDED.tier,
                           routing_key = EXCLUDED.routing_key,
                           rate_limit_rps = EXCLUDED.rate_limit_rps
                    """
                ),
                {"id": spec.tenant_id, "tier": spec.tier, "routing": spec.routing_key},
            )
    await engine.dispose()


async def probe_latency(
    api_url: str, tenant_id: str, rng: random.Random, n: int = 120, concurrency: int = 8
) -> list[float]:
    """Measure end-to-end search latency at the CURRENT corpus size.

    Cache-busting is essential: a repeated query would hit the Redis result cache and report a
    7ms p95 that says nothing about how OpenSearch behaves as the corpus grows. Every probe
    query is unique, so every one of these is a cache MISS — the number we actually care about.
    """
    import httpx

    token = mint_token(tenant_id)
    latencies: list[float] = []
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=30) as http:

        async def one(i: int) -> None:
            terms = rng.sample(COMMON, 1) + rng.sample(MID, 1)
            async with sem:
                start = time.perf_counter()
                r = await http.get(
                    f"{api_url}/search",
                    params={"q": " ".join(terms), "size": 10, "nonce": f"{i}-{rng.random()}"},
                    headers={"Authorization": f"Bearer {token}"},
                )
                elapsed = (time.perf_counter() - start) * 1000
            if r.status_code == 200:
                latencies.append(elapsed)

        await asyncio.gather(*(one(i) for i in range(n)))

    return sorted(latencies)


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    idx = min(len(values) - 1, math.ceil(p / 100 * len(values)) - 1)
    return values[max(0, idx)]


async def measure(
    client: AsyncOpenSearch,
    docs: int,
    elapsed: float,
    *,
    api_url: str | None,
    rng: random.Random,
) -> Checkpoint:
    await client.indices.refresh(index="documents")
    stats = await client.indices.stats(index="documents", metric="store")
    size_bytes = stats["_all"]["primaries"]["store"]["size_in_bytes"]

    nodes = await client.nodes.stats(metric="jvm")
    node = next(iter(nodes["nodes"].values()))
    heap_pct = float(node["jvm"]["mem"]["heap_used_percent"])

    cp = Checkpoint(
        docs=docs, seconds=elapsed, index_size_mb=size_bytes / 1e6, heap_used_pct=heap_pct
    )

    if api_url:
        overall = await probe_latency(api_url, "whale-co", rng)
        cp.p50_ms, cp.p95_ms, cp.p99_ms = pct(overall, 50), pct(overall, 95), pct(overall, 99)
        cp.whale_p95_ms = cp.p95_ms
        # The noisy-neighbour question: does a small tenant's p95 suffer because the whale shares
        # the index? Measuring only the aggregate would hide exactly the effect we care about.
        small = await probe_latency(api_url, "small-001", rng)
        cp.small_p95_ms = pct(small, 95)

    return cp


async def seed(
    target: int, checkpoints: list[int], batch: int, seed_value: int, api_url: str | None
) -> list[Checkpoint]:
    settings = get_settings()
    client = AsyncOpenSearch(hosts=[settings.opensearch_url], timeout=120)
    rng = random.Random(seed_value)
    specs = tenant_distribution()

    await register_tenants(specs)

    if not await client.indices.exists(index=settings.index_name):
        await client.indices.create(
            index=settings.index_name,
            body=index_body(dimension=settings.embedding_dim, shards=3, replicas=0),
        )
        await client.indices.put_alias(index=settings.index_name, name=settings.index_alias)

    # refresh_interval=-1 for the duration of the seed. Refreshing once a second while writing a
    # million documents rebuilds the searchable segments over and over for an audience of nobody.
    # Restored in the `finally` below, or the index would stay unsearchable.
    await client.indices.put_settings(
        index=settings.index_name, body={"index": {"refresh_interval": "-1"}}
    )

    results: list[Checkpoint] = []
    written = 0
    started = time.perf_counter()

    try:
        pending = sorted(c for c in checkpoints if c <= target)
        while written < target:
            next_stop = pending[0] if pending else target
            chunk_target = min(next_stop, target)

            while written < chunk_target:
                n = min(batch, chunk_target - written)
                actions = [
                    make_document(written + i, pick_tenant(specs, rng), rng, settings.embedding_dim)
                    for i in range(n)
                ]
                _ok, errors = await async_bulk(
                    client, actions, chunk_size=batch, request_timeout=180, raise_on_error=False
                )
                if errors:
                    print(f"  ! {len(errors)} errors, first: {str(errors[0])[:160]}", flush=True)
                written += n
                elapsed = time.perf_counter() - started
                print(
                    f"\r  {written:>9,}/{target:,} docs  ({written / elapsed:>7,.0f} docs/s)",
                    end="",
                    flush=True,
                )

            if pending and written >= pending[0]:
                cp = await measure(
                    client,
                    written,
                    time.perf_counter() - started,
                    api_url=api_url,
                    rng=rng,
                )
                results.append(cp)
                print(
                    f"\n  ✓ checkpoint {cp.docs:,}: "
                    f"{cp.index_size_mb:,.0f} MB on disk, heap {cp.heap_used_pct:.0f}%, "
                    f"{cp.docs_per_s:,.0f} docs/s, "
                    f"p50 {cp.p50_ms:.0f}ms / p95 {cp.p95_ms:.0f}ms / p99 {cp.p99_ms:.0f}ms "
                    f"(whale p95 {cp.whale_p95_ms:.0f}ms vs small p95 {cp.small_p95_ms:.0f}ms)",
                    flush=True,
                )
                pending.pop(0)
    finally:
        await client.indices.put_settings(
            index=settings.index_name, body={"index": {"refresh_interval": "1s"}}
        )
        await client.indices.refresh(index=settings.index_name)
        await client.close()

    return results


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=int, default=100_000)
    p.add_argument("--checkpoints", type=str, default="")
    p.add_argument("--batch", type=int, default=2_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="measure end-to-end p95 at each checkpoint; empty string to skip",
    )
    args = p.parse_args()

    checkpoints = (
        [int(c) for c in args.checkpoints.split(",") if c] if args.checkpoints else [args.target]
    )

    print(f"seeding {args.target:,} docs (checkpoints: {checkpoints})")
    results = asyncio.run(
        seed(args.target, checkpoints, args.batch, args.seed, args.api_url or None)
    )

    print("\n| corpus | index size | heap | p50 | p95 | p99 | whale p95 | small p95 |")
    print("|---|---|---|---|---|---|---|---|")
    for cp in results:
        print(
            f"| {cp.docs:,} | {cp.index_size_mb:,.0f} MB | {cp.heap_used_pct:.0f}% "
            f"| {cp.p50_ms:.0f} ms | {cp.p95_ms:.0f} ms | {cp.p99_ms:.0f} ms "
            f"| {cp.whale_p95_ms:.0f} ms | {cp.small_p95_ms:.0f} ms |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
