"""Shared fixtures.

The OpenSearch container is real (testcontainers), not a mock. Mocking OpenSearch here would
make the contract suite worthless: the properties it asserts — that a kNN pre-filter actually
excludes other tenants, that `search_after` paging is stable across calls — are properties of
*OpenSearch's behaviour*, not of our code's control flow. A mock would happily confirm whatever
we told it to.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from opensearchpy import AsyncOpenSearch
from testcontainers.core.container import DockerContainer

from dss.adapters.embedding.fake import FakeEmbedder
from dss.adapters.fusion.rrf import RRFFuser
from dss.adapters.opensearch.bm25 import BM25Retriever
from dss.adapters.opensearch.vector import VectorRetriever
from dss.adapters.opensearch.writer import OpenSearchIndexWriter
from dss.domain.models import IndexableDocument, SearchQuery, TenantContext, Tier
from dss.interfaces.embedder import Embedder
from dss.interfaces.retriever import Retriever
from dss.services.search_service import HybridRetriever

ALIAS = "documents"
INDEX = "documents_v1"
DIM = 384

TENANT_A = TenantContext(tenant_id="tenant-a")
TENANT_B = TenantContext(tenant_id="tenant-b")
WHALE = TenantContext(tenant_id="whale", tier=Tier.WHALE, routing_key="whale")

# Deliberately overlapping vocabulary across tenants. If isolation were broken, tenant-b's
# "quarterly revenue" document would rank highly for tenant-a's "quarterly revenue" query —
# so a leak shows up as a *relevant-looking* hit, which is the dangerous kind.
CORPUS: list[tuple[TenantContext, str, str, str, dict[str, str]]] = [
    (
        TENANT_A,
        "a1",
        "Quarterly revenue report",
        "Revenue grew twelve percent this quarter driven by cloud.",
        {"dept": "finance"},
    ),
    (
        TENANT_A,
        "a2",
        "Annual earnings summary",
        "Total income and profit margins expanded across business units.",
        {"dept": "finance"},
    ),
    (
        TENANT_A,
        "a3",
        "Kubernetes deployment guide",
        "Rolling out services to the cluster with blue-green deploys.",
        {"dept": "eng"},
    ),
    (
        TENANT_A,
        "a4",
        "Database sharding strategy",
        "Horizontal partitioning of Postgres by tenant to scale writes.",
        {"dept": "eng"},
    ),
    (
        TENANT_A,
        "a5",
        "Onboarding checklist",
        "Laptop, badge and payroll enrolment for new hires.",
        {"dept": "hr"},
    ),
    (
        TENANT_A,
        "a6",
        "Incident postmortem",
        "The outage was caused by a cascading retry storm.",
        {"dept": "eng"},
    ),
    # Same words, different tenant. This is the trap.
    (
        TENANT_B,
        "b1",
        "Quarterly revenue report",
        "Revenue grew twelve percent this quarter driven by cloud.",
        {"dept": "finance"},
    ),
    (
        TENANT_B,
        "b2",
        "Kubernetes deployment guide",
        "Rolling out services to the cluster with blue-green deploys.",
        {"dept": "eng"},
    ),
    (
        TENANT_B,
        "b3",
        "Secret roadmap",
        "Tenant B confidential planning document.",
        {"dept": "exec"},
    ),
]


@pytest.fixture(scope="session")
def opensearch_container() -> Iterator[DockerContainer]:
    """A real OpenSearch, driven through testcontainers' generic DockerContainer.

    Not `testcontainers.opensearch.OpenSearchContainer`: that wrapper's readiness probe
    authenticates against the security plugin, which we disable (as we do in docker-compose), so
    it waits for a login that will never be offered and times out after two minutes. The generic
    container plus an explicit HTTP health poll is both more reliable and more honest about what
    "ready" means here — the yellow status below is the *real* readiness signal.
    """
    container = (
        DockerContainer("opensearchproject/opensearch:2.18.0")
        .with_env("discovery.type", "single-node")
        .with_env("plugins.security.disabled", "true")
        .with_env("DISABLE_INSTALL_DEMO_CONFIG", "true")
        .with_env("OPENSEARCH_JAVA_OPTS", "-Xms1g -Xmx1g")
        .with_exposed_ports(9200)
    )
    with container as running:
        yield running


@pytest_asyncio.fixture(scope="session")
async def os_client(opensearch_container: DockerContainer) -> AsyncIterator[AsyncOpenSearch]:
    host = opensearch_container.get_container_host_ip()
    port = opensearch_container.get_exposed_port(9200)
    client = AsyncOpenSearch(hosts=[f"http://{host}:{port}"], timeout=30)

    # Yellow, not green: a single node can never assign replicas, so it is yellow forever.
    # Waiting for green here would hang until the timeout on a perfectly healthy cluster.
    deadline = 180
    for _ in range(deadline):
        try:
            await client.cluster.health(wait_for_status="yellow", timeout=5)
            break
        except Exception:
            await asyncio.sleep(1)
    else:
        pytest.fail(f"OpenSearch did not become ready within {deadline}s")

    yield client
    await client.close()


@pytest.fixture(scope="session")
def fake_embedder() -> Embedder:
    """Deterministic. The same text always yields the same vector, so a relevance assertion
    either holds or genuinely broke — it cannot flap on a model version bump."""
    return FakeEmbedder(dimension=DIM)


@pytest_asyncio.fixture(scope="session")
async def seeded_index(os_client: AsyncOpenSearch, fake_embedder: Embedder) -> str:
    writer = OpenSearchIndexWriter(
        os_client, alias=ALIAS, index_name=INDEX, dimension=DIM, shards=1, replicas=0
    )
    await writer.ensure_index()

    vectors = await fake_embedder.embed([f"{t}\n\n{b}" for _, _, t, b, _ in CORPUS])
    docs = [
        IndexableDocument(
            tenant_id=ctx.tenant_id,
            doc_id=doc_id,
            title=title,
            body=body,
            metadata=meta,
            embedding=vec,
            version=1,
            created_at=datetime.now(UTC),
            routing=ctx.routing,
        )
        for (ctx, doc_id, title, body, meta), vec in zip(CORPUS, vectors, strict=True)
    ]
    result = await writer.bulk_upsert(docs)
    assert result.ok, result.failed

    # Without an explicit refresh the documents are durable but not yet *searchable*, and every
    # assertion below would race the 1s refresh interval.
    await os_client.indices.refresh(index=ALIAS)
    return ALIAS


@pytest.fixture
def index_writer(os_client: AsyncOpenSearch) -> OpenSearchIndexWriter:
    return OpenSearchIndexWriter(
        os_client, alias=ALIAS, index_name=INDEX, dimension=DIM, shards=1, replicas=0
    )


# --------------------------------------------------------------------------
# The parametrized Retriever fixture. THIS is what makes the contract suite a
# spec rather than three copies of the same tests.
# --------------------------------------------------------------------------


@pytest.fixture(params=["bm25", "vector", "hybrid"])
def retriever(
    request: pytest.FixtureRequest,
    os_client: AsyncOpenSearch,
    seeded_index: str,
    fake_embedder: Embedder,
) -> Retriever:
    bm25 = BM25Retriever(os_client, alias=seeded_index)
    vector = VectorRetriever(os_client, alias=seeded_index)

    if request.param == "bm25":
        return bm25
    if request.param == "vector":
        return vector
    return HybridRetriever(bm25, vector, RRFFuser(), vector_timeout_ms=5_000)


async def make_query(embedder: Embedder, q: str = "", **kwargs: object) -> SearchQuery:
    """Attach the embedding the way SearchService does in production.

    The vector leg needs a vector; BM25 ignores it; hybrid uses both. Building the query here
    is what lets one identical test body run against all three implementations.
    """
    embedding = None
    if q.strip():
        embedding = (await embedder.embed([q]))[0]
    return SearchQuery(q=q, embedding=embedding, **kwargs)  # type: ignore[arg-type]
