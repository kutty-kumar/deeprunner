"""AsyncOpenSearch client factory.

OpenSearch, not Elasticsearch (ADR-001): ES gates RRF behind a paid licence and returns a
hard 403 on self-hosted Basic. We fuse in-process anyway, but the vendor choice still matters
for the kNN pre-filter, which is what actually makes tenant isolation cheap.
"""

from __future__ import annotations

from opensearchpy import AsyncOpenSearch


def create_opensearch(url: str, *, timeout_s: int = 10) -> AsyncOpenSearch:
    return AsyncOpenSearch(
        hosts=[url],
        http_compress=True,
        timeout=timeout_s,
        # Retries are handled per-call with tenacity where they belong. Blind transport-level
        # retries on a search would multiply load during exactly the incident that caused them.
        max_retries=0,
        retry_on_timeout=False,
    )
