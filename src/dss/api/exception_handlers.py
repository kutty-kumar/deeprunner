"""The single place domain errors become HTTP responses.

`services/` raises typed errors from domain/errors.py and never imports HTTPException.
Everything funnels through here, so the error contract is one file you can read in a minute
rather than a grep across the codebase.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from dss.domain.errors import DSSError, RateLimitedError
from dss.observability.logging import get_logger

log = get_logger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(DSSError)
    async def _domain_error(_: Request, exc: DSSError) -> JSONResponse:
        # 5xx is our fault and gets a stack trace; 4xx is the caller's and gets one line.
        if exc.status_code >= 500:
            log.error("domain_error", code=exc.code, error=exc.message, **exc.context)
        else:
            log.info("client_error", code=exc.code, error=exc.message, **exc.context)

        headers: dict[str, str] = {}
        if isinstance(exc, RateLimitedError):
            headers["Retry-After"] = str(exc.retry_after_s)

        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        # Never leak an internal exception message to the client.
        log.exception("unhandled_error", error=str(exc))
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "internal server error"}},
        )
