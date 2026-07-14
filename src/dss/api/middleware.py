"""Request-scoped logging context.

Binds `request_id` (and later `tenant_id`, once auth has run) into structlog's contextvars,
so every log line emitted anywhere downstream — including inside adapters that know nothing
about HTTP — carries them. This is the mechanism behind the CLAUDE.md rule that every log
line in a request path is traceable to a tenant and a request.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from dss.observability.logging import get_logger

log = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        structlog.contextvars.clear_contextvars()
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        structlog.contextvars.bind_contextvars(request_id=request_id, path=request.url.path)
        request.state.request_id = request_id

        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("request_failed", elapsed_ms=_ms(started))
            raise

        response.headers[REQUEST_ID_HEADER] = request_id
        # /health is polled every couple of seconds by the LB; logging it drowns the signal.
        if not request.url.path.startswith("/health"):
            log.info(
                "request_completed",
                method=request.method,
                status=response.status_code,
                elapsed_ms=_ms(started),
            )
        return response


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
