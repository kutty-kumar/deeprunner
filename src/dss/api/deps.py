"""Auth, tenant resolution, and rate limiting.

The single most important function in this file is `get_tenant_context`. Tenant identity comes
from a *validated JWT claim*, never from the request. The assignment's `?tenant=` query param
is accepted for compatibility, but it is validated against the token and 403'd on mismatch —
trusting it would be IDOR-as-a-feature.
"""

from __future__ import annotations

from typing import Annotated, Any

import jwt
import structlog
from fastapi import Depends, Query, Request
from jwt import InvalidTokenError

from dss.adapters.db.engine import session_scope
from dss.adapters.db.repository import DocumentRepository
from dss.config import Settings
from dss.domain.errors import RateLimitedError, TenantMismatchError, UnauthorizedError
from dss.domain.models import TenantContext, Tier
from dss.observability.logging import get_logger
from dss.observability.metrics import (
    CROSS_TENANT_COUNTER,
    DEGRADED_COUNTER,
    RATE_LIMIT_COUNTER,
)

log = get_logger(__name__)
audit = get_logger("dss.audit")

BEARER = "bearer"


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def _decode(token: str, settings: Settings) -> dict[str, Any]:
    try:
        return jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            audience=settings.jwt_audience,
            options={
                "require": ["exp", "tenant_id"],
                "verify_aud": settings.jwt_audience is not None,
            },
        )
    except InvalidTokenError as exc:
        # Never echo the parser's reason back to the caller — "signature invalid" vs
        # "expired" is a free oracle for someone probing the token format.
        log.info("jwt_rejected", reason=str(exc))
        raise UnauthorizedError("invalid or expired token") from exc


async def get_tenant_context(
    request: Request,
    tenant: Annotated[
        str | None, Query(description="Assignment compat. NOT authoritative.")
    ] = None,
) -> TenantContext:
    settings: Settings = request.app.state.settings

    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != BEARER or not token:
        raise UnauthorizedError("missing bearer token")

    claims = _decode(token, settings)
    tenant_from_token = str(claims["tenant_id"])

    # The assignment specifies ?tenant=. We accept it. It is NOT authoritative.
    if tenant is not None and tenant != tenant_from_token:
        CROSS_TENANT_COUNTER.labels(claimed=tenant, actual=tenant_from_token).inc()
        audit.warning(
            "cross_tenant_attempt",
            claimed=tenant,
            actual=tenant_from_token,
            path=request.url.path,
            client=request.client.host if request.client else None,
        )
        raise TenantMismatchError("tenant does not match the authenticated principal")

    ctx = await _resolve_tenant(request, tenant_from_token)

    # Bind for every downstream log line in this request (CLAUDE.md: tenant_id + request_id).
    structlog.contextvars.bind_contextvars(tenant_id=ctx.tenant_id)
    return ctx


async def _resolve_tenant(request: Request, tenant_id: str) -> TenantContext:
    """Resolve tenant *policy* (tier, routing_key, rate limit) — Redis first, Postgres second.

    Identity always comes from the signed token. Postgres only supplies policy: a whale is
    promoted by an operator, and re-issuing every customer's JWT to change a shard-routing
    decision would be absurd. Claims carry identity; the database carries policy.

    Reading that row from Postgres on every request made the database a hard dependency of
    *search*, which directly contradicts ADR-005 ("Postgres down -> search still works, it
    reads OpenSearch"). It was also 1000 pointless queries/sec at the target load, for a row
    that changes when a human decides it should.
    """
    cache = getattr(request.app.state, "cache", None)
    settings: Settings = request.app.state.settings

    if cache is not None:
        cached = await cache.get_tenant(tenant_id)
        if cached is not None:
            return cached

    try:
        async with session_scope(request.app.state.sessions) as session:
            ctx = await DocumentRepository(session).get_tenant(tenant_id)
    except Exception as exc:  # Postgres is down
        # DEGRADE, don't fail. The token is signed by us, so the identity is trustworthy; the
        # only thing we have lost is policy. Fall back to safe defaults:
        #   - tenant_id  : from the token, so the tenant filter still isolates correctly
        #   - tier       : standard, so no routing -> search hits all shards. Slower, correct.
        #   - rate limit : the configured default.
        # Nothing here can escalate privilege or cross a tenant boundary. Writes still fail
        # (they need Postgres), which is exactly what ADR-005 asks for.
        log.warning(
            "tenant_lookup_degraded_postgres_unavailable", tenant_id=tenant_id, error=str(exc)
        )
        DEGRADED_COUNTER.labels(leg="tenant_policy", reason="postgres_down").inc()
        return TenantContext(tenant_id=tenant_id, rate_limit_rps=settings.default_rate_limit_rps)

    if ctx is None:
        # A validly-signed token for a tenant that does not exist. Unauthorized — the
        # alternative silently provisions tenants from whatever a token asserts.
        raise UnauthorizedError("unknown tenant")

    if cache is not None:
        await cache.set_tenant(ctx)
    return ctx


TenantCtx = Annotated[TenantContext, Depends(get_tenant_context)]


async def enforce_rate_limit(request: Request, ctx: TenantCtx) -> TenantContext:
    """Token bucket per (tenant, endpoint_class). Fails OPEN.

    A rate limiter that takes down the API when Redis dies is worse than no rate limiter —
    it converts a cache outage into a total outage.
    """
    limiter = getattr(request.app.state, "rate_limiter", None)
    settings: Settings = request.app.state.settings
    if limiter is None or not settings.rate_limit_enabled:
        return ctx

    endpoint_class = "search" if request.url.path.startswith("/search") else "documents"

    try:
        decision = await limiter.check(
            tenant_id=ctx.tenant_id,
            endpoint_class=endpoint_class,
            rate_rps=ctx.rate_limit_rps,
        )
    except Exception as exc:
        RATE_LIMIT_COUNTER.labels(outcome="failed_open").inc()
        log.warning("rate_limiter_unavailable_failing_open", error=str(exc))
        return ctx

    request.state.rate_limit_remaining = decision.remaining

    if not decision.allowed:
        RATE_LIMIT_COUNTER.labels(outcome="throttled").inc()
        raise RateLimitedError(
            "rate limit exceeded", retry_after_s=decision.retry_after_s, tenant_id=ctx.tenant_id
        )

    RATE_LIMIT_COUNTER.labels(outcome="allowed").inc()
    return ctx


LimitedTenantCtx = Annotated[TenantContext, Depends(enforce_rate_limit)]

__all__ = ["LimitedTenantCtx", "TenantCtx", "Tier", "get_tenant_context"]
