"""Liveness and readiness.

The distinction is load-bearing (LLD §6): `live` answers "is the process wedged?" and
`ready` answers "can I serve traffic?". A *degraded* service — embedder down, BM25 still
serving — is READY. It returns 200. Only a lexical-leg or Postgres failure returns 503.

Getting this wrong is how you end up with a load balancer that black-holes a service which
was working fine.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

router = APIRouter(prefix="/health", tags=["health"])


class DependencyHealth(BaseModel):
    status: str  # up | down | degraded
    latency_ms: float | None = None
    detail: str | None = None
    circuit: str | None = None
    # The API's honest view of pipeline health. Consumer lag itself belongs to the indexer
    # and is exported there as `dss_kafka_consumer_lag`.
    outbox_unpublished: int | None = None


class ReadyResponse(BaseModel):
    status: str  # ok | degraded | unavailable
    dependencies: dict[str, DependencyHealth] = Field(default_factory=dict)


@router.get("/live", summary="Liveness — is the process alive?")
async def live() -> dict[str, str]:
    """Deliberately checks nothing. A liveness probe that checks dependencies will
    restart a healthy pod because a database blipped, turning a partial outage into a
    total one."""
    return {"status": "ok"}


@router.get(
    "/ready",
    summary="Readiness — can this replica serve traffic?",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse}},
)
async def ready(request: Request, response: Response) -> ReadyResponse:
    health = request.app.state.health
    result = await health.check()
    # `degraded` is a 200: the service is usable. Only `unavailable` is a 503.
    response.status_code = 503 if result.status == "unavailable" else 200
    return result
