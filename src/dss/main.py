"""FastAPI app factory, lifespan, and DI wiring.

This file is the *only* place adapters are constructed and injected. There is no DI container,
no service locator, no abstract factory — constructor injection here is sufficient, and the
wiring being one readable function is the feature.

Read the lifespan body top to bottom and you know the entire object graph of the service.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from redis.asyncio import Redis

from dss.adapters.cache.redis_cache import RedisCache
from dss.adapters.db.engine import create_engine, create_session_factory
from dss.adapters.embedding.fastembed import FastEmbedEmbedder
from dss.adapters.fusion.rrf import RRFFuser
from dss.adapters.fusion.weighted import WeightedSumFuser
from dss.adapters.opensearch.bm25 import BM25Retriever
from dss.adapters.opensearch.client import create_opensearch
from dss.adapters.opensearch.vector import VectorRetriever
from dss.adapters.opensearch.writer import OpenSearchIndexWriter
from dss.adapters.ratelimit.token_bucket import TokenBucketLimiter
from dss.api import documents as documents_api
from dss.api import health as health_api
from dss.api import search as search_api
from dss.api.exception_handlers import register_exception_handlers
from dss.api.middleware import RequestContextMiddleware
from dss.config import Settings, get_settings
from dss.interfaces.fuser import Fuser
from dss.interfaces.retriever import Retriever
from dss.observability.health import HealthChecker
from dss.observability.logging import configure_logging, get_logger
from dss.services.document_service import DocumentService
from dss.services.search_service import HybridRetriever, SearchService

log = get_logger(__name__)


def build_fuser(settings: Settings) -> Fuser:
    """`DSS_FUSER=rrf|weighted`. The entire point of the Fuser seam: running the experiment is
    an env var, not a refactor."""
    if settings.fuser == "weighted":
        return WeightedSumFuser(lexical_weight=settings.weighted_lexical_weight)
    return RRFFuser(rank_constant=settings.rrf_rank_constant)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings

    # --- infrastructure clients ------------------------------------------
    engine = create_engine(settings.postgres_dsn)
    sessions = create_session_factory(engine)
    opensearch = create_opensearch(settings.opensearch_url)
    redis = Redis.from_url(settings.redis_url, decode_responses=False)

    # --- adapters ---------------------------------------------------------
    index_writer = OpenSearchIndexWriter(
        opensearch,
        alias=settings.index_alias,
        index_name=settings.index_name,
        dimension=settings.embedding_dim,
        shards=settings.index_shards,
        replicas=settings.index_replicas,
    )
    await index_writer.ensure_index()

    embedder = FastEmbedEmbedder(
        settings.embedding_model,
        dimension=settings.embedding_dim,
        timeout_s=settings.embedder_timeout_s,
        fail_max=settings.embedder_breaker_fail_max,
        reset_timeout_s=settings.embedder_breaker_reset_s,
        max_workers=settings.embedder_threads,
    )
    # Eager load: a multi-second ONNX load must not land inside the first user's request.
    embedder.load()

    lexical: Retriever = BM25Retriever(opensearch, alias=settings.index_alias)
    vector: Retriever = VectorRetriever(opensearch, alias=settings.index_alias)

    cache = (
        RedisCache(
            redis,
            result_ttl_s=settings.cache_ttl_s,
            embedding_ttl_s=settings.embedding_cache_ttl_s,
            tenant_ttl_s=settings.tenant_cache_ttl_s,
        )
        if settings.cache_enabled
        else None
    )
    rate_limiter = TokenBucketLimiter(redis, burst_multiplier=settings.rate_limit_burst_multiplier)

    # --- services (constructor injection — no container, no locator) ------
    hybrid = HybridRetriever(
        lexical,
        vector,
        build_fuser(settings),
        vector_timeout_ms=settings.vector_timeout_ms,
        overfetch=settings.retrieval_overfetch,
    )

    # The cache is injected into BOTH services on purpose: DocumentService bumps the epoch on
    # delete/update, SearchService reads and writes under it. That shared counter is the entire
    # invalidation mechanism — see adapters/cache/redis_cache.py.
    document_service = DocumentService(sessions, index_writer, cache=cache)
    search_service = SearchService(
        hybrid, embedder, cache=cache, max_page_size=settings.max_page_size
    )

    app.state.engine = engine
    app.state.sessions = sessions
    app.state.opensearch = opensearch
    app.state.redis = redis
    app.state.index_writer = index_writer
    app.state.embedder = embedder
    app.state.cache = cache
    app.state.rate_limiter = rate_limiter
    app.state.document_service = document_service
    app.state.search_service = search_service

    app.state.health = HealthChecker(
        engine=engine,
        opensearch=opensearch,
        redis=redis,
        embedder=embedder,
        kafka_brokers=settings.kafka_brokers,
    )

    log.info(
        "api_started",
        env=settings.env,
        index_alias=settings.index_alias,
        fuser=settings.fuser,
        cache=settings.cache_enabled,
        rate_limit=settings.rate_limit_enabled,
    )
    try:
        yield
    finally:
        await embedder.aclose()
        await redis.aclose()
        await opensearch.close()
        await engine.dispose()
        log.info("api_stopped")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.log_json)

    app = FastAPI(
        title="Distributed Document Search Service",
        version="0.1.0",
        summary="Multi-tenant hybrid (BM25 + kNN) document search.",
        lifespan=lifespan,
    )
    app.state.settings = settings

    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    app.include_router(health_api.router)
    app.include_router(documents_api.router)
    app.include_router(search_api.router)

    Instrumentator(
        should_group_status_codes=False,
        excluded_handlers=["/metrics", "/health/live", "/health/ready"],
    ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

    return app


app = create_app()
