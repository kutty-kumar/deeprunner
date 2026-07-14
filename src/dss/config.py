"""All configuration. Env vars only — no hardcoded hosts, ports, or secrets."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# HS256 signs with SHA-256; a key shorter than the 32-byte hash output weakens the MAC.
MIN_SECRET_BYTES = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DSS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- infra ---------------------------------------------------------
    postgres_dsn: str = "postgresql+asyncpg://dss:dss@localhost:5432/dss"
    opensearch_url: str = "http://localhost:9200"
    redis_url: str = "redis://localhost:6379/0"
    kafka_brokers: str = "localhost:19092"

    # --- topics --------------------------------------------------------
    kafka_topic: str = "documents.v1"
    kafka_dlq_topic: str = "documents.dlq"
    kafka_consumer_group: str = "dss-indexer"

    # --- index ---------------------------------------------------------
    index_alias: str = "documents"
    index_name: str = "documents_v1"
    index_shards: int = 3
    index_replicas: int = 1

    # --- embedding -----------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = 256
    # Hard deadline on a single embed call. A slow embedder IS a failing embedder (ADR-005 lists
    # "slow/down" together), so exceeding this counts as a failure against the breaker.
    #
    # This MUST sit inside the p95 budget (500ms), and the original 5.0s did not — which the load
    # test caught the hard way. Query embedding happens in SearchService, *before* the
    # HybridRetriever's 150ms vector-leg guard, so it was completely unbounded by it: under
    # saturation a request could burn five seconds waiting to embed before retrieval even began,
    # and p95 went to 6s. The breaker is supposed to make a slow embedder cheap, but it cannot do
    # that if "slow" takes 5s to establish.
    #
    # 250ms: ~8x the HLD's 5-30ms budget for this stage, so a merely-loaded embedder still
    # succeeds, but a saturated one is detected and shed well within the budget. The read path
    # then degrades to lexical-only and returns a 200 — exactly what ADR-005 asks for.
    embedder_timeout_s: float = 0.25
    # The indexer has no lexical fallback to degrade to and is a batch job with no user waiting on
    # it, so it gets a generous deadline. Same knob, entirely different latency regime.
    indexer_embedder_timeout_s: float = 30.0
    # Threads the ONNX encode runs on. fastembed is synchronous and CPU-bound, so this is the
    # real concurrency limit of the vector leg — and the load test showed it is the ceiling of
    # the whole service at 1000 QPS of uncached queries. It was hardcoded to 2, which meant the
    # one knob that governs the measured bottleneck could only be turned by editing source.
    #
    # More is not automatically better: past the core count the threads just contend, and each
    # extra one adds a queue slot that lets a request wait instead of failing fast into the
    # lexical fallback. Tune it against `dss_degraded_total`, not against intuition.
    embedder_threads: int = 2
    # Circuit breaker: N consecutive failures opens it for `reset_s` seconds.
    embedder_breaker_fail_max: int = 3
    embedder_breaker_reset_s: int = 30

    # --- search --------------------------------------------------------
    vector_timeout_ms: int = 150
    fuser: Literal["rrf", "weighted"] = "rrf"
    rrf_rank_constant: int = 60
    weighted_lexical_weight: float = 0.5
    # RRF needs depth in each list to fuse against: over-fetch k * overfetch.
    retrieval_overfetch: int = 5
    max_page_size: int = 100

    # --- cache ---------------------------------------------------------
    cache_ttl_s: int = 60
    embedding_cache_ttl_s: int = 86_400
    # Tenant tier/routing/limits change on operator action, not on user traffic. Caching them
    # keeps Postgres off the search hot path entirely — which is both a p95 win at 1000 QPS and
    # what makes ADR-005's "Postgres down -> search still works" actually true.
    tenant_cache_ttl_s: int = 300
    cache_enabled: bool = True

    # --- auth ----------------------------------------------------------
    # The default exists so `docker compose up` works out of the box. It is 32+ bytes because
    # HS256 keys shorter than the hash length weaken the MAC — PyJWT warns about exactly this,
    # and a warning nobody reads is not a control. `validate_secret` below is the actual control.
    jwt_secret: str = "dev-only-insecure-secret-change-me-32b"  # noqa: S105
    jwt_algorithm: str = "HS256"
    jwt_audience: str | None = None

    # --- rate limit ----------------------------------------------------
    rate_limit_enabled: bool = True
    default_rate_limit_rps: int = 50
    rate_limit_burst_multiplier: int = 2

    # --- workers -------------------------------------------------------
    outbox_poll_batch: int = 500
    outbox_poll_interval_s: float = 0.5
    indexer_batch_max: int = 256
    indexer_linger_ms: int = 500

    # --- misc ----------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True
    service_name: str = "dss-api"
    env: str = Field(default="local")

    @model_validator(mode="after")
    def validate_secret(self) -> Settings:
        """Refuse to boot outside `local` with a weak or default JWT secret.

        The JWT secret is the only thing standing between any caller and every tenant's
        documents. Shipping the development default to production is the kind of mistake that is
        obvious in hindsight and invisible in a diff, so it is a startup failure rather than a
        log line — a warning at boot scrolls past; a crash does not.
        """
        if self.env == "local":
            return self

        if self.jwt_secret.startswith("dev-only"):
            raise ValueError(
                f"DSS_JWT_SECRET is still the development default in env={self.env!r}. "
                "Set a real secret."
            )
        if len(self.jwt_secret.encode()) < MIN_SECRET_BYTES:
            raise ValueError(
                f"DSS_JWT_SECRET is {len(self.jwt_secret.encode())} bytes; "
                f"{self.jwt_algorithm} needs at least {MIN_SECRET_BYTES}."
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
