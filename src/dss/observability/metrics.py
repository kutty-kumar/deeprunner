"""Prometheus metrics. Declared once, imported everywhere — never re-declared at call sites
(a duplicate registration is a hard error at import time)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

SEARCH_LATENCY = Histogram(
    "dss_search_duration_seconds",
    "End-to-end search latency.",
    labelnames=("cache", "degraded"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.5),
)

RETRIEVER_LATENCY = Histogram(
    "dss_retriever_duration_seconds",
    "Per-leg retrieval latency. The two legs run concurrently, so the search cost is "
    "max(bm25, vector), not the sum — this is what proves it.",
    labelnames=("retriever",),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.08, 0.15, 0.3, 0.6),
)

# ADR-005. If this counter is moving, we are serving worse rankings but still serving.
DEGRADED_COUNTER = Counter(
    "dss_degraded_total",
    "Searches served with a degraded leg.",
    labelnames=("leg", "reason"),
)

CACHE_COUNTER = Counter(
    "dss_cache_total",
    "Result / embedding cache outcomes.",
    labelnames=("cache", "outcome"),
)

RATE_LIMIT_COUNTER = Counter(
    "dss_rate_limit_total",
    "Rate limiter decisions.",
    labelnames=("outcome",),  # allowed | throttled | failed_open
)

# The security control. Any non-zero value here is an IDOR attempt worth alerting on.
CROSS_TENANT_COUNTER = Counter(
    "dss_cross_tenant_attempts_total",
    "Requests whose ?tenant= disagreed with the JWT claim. Rejected with 403.",
    labelnames=("claimed", "actual"),
)

INDEXED_COUNTER = Counter(
    "dss_indexed_docs_total",
    "Documents written to the index.",
    labelnames=("outcome",),  # indexed | conflict | dlq
)

# The autoscale signal for the indexer (LLD §7).
CONSUMER_LAG = Gauge(
    "dss_kafka_consumer_lag",
    "Indexer consumer lag, per partition. Autoscale on this.",
    labelnames=("topic", "partition"),
)

OUTBOX_BACKLOG = Gauge(
    "dss_outbox_unpublished",
    "Rows in the outbox with published_at IS NULL. A rising line means the poller is stuck.",
)

EMBEDDER_BREAKER_STATE = Gauge(
    "dss_embedder_breaker_open",
    "1 when the embedder circuit breaker is open.",
)
