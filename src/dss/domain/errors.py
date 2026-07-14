"""Typed domain errors, mapped to HTTP in exactly one place (api/exception_handlers.py).

`services/` never raises HTTPException. It raises these. The mapping is the API layer's job,
which is what keeps the services layer transport-agnostic and unit-testable without a client.
"""

from __future__ import annotations


class DSSError(Exception):
    """Base. Every domain error carries an HTTP status and a stable machine-readable code."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str = "", **context: object) -> None:
        super().__init__(message or self.__class__.__name__)
        self.message = message or self.__class__.__name__
        self.context = context


# --- 4xx -----------------------------------------------------------------


class NotFoundError(DSSError):
    """404. Note: a document belonging to *another* tenant is also a 404, never a 403 —
    a 403 would confirm the document exists (LLD §6)."""

    status_code = 404
    code = "not_found"


class TenantMismatchError(DSSError):
    """403. The `?tenant=` query param disagreed with the JWT claim. This is an IDOR attempt
    and is audit-logged."""

    status_code = 403
    code = "tenant_mismatch"


class UnauthorizedError(DSSError):
    status_code = 401
    code = "unauthorized"


class ValidationError(DSSError):
    status_code = 400
    code = "invalid_request"


class RateLimitedError(DSSError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str = "", retry_after_s: int = 1, **context: object) -> None:
        super().__init__(message, **context)
        self.retry_after_s = retry_after_s


# --- 5xx -----------------------------------------------------------------


class LexicalRetrievalError(DSSError):
    """503. BM25 is the floor. We degrade the vector leg; we never degrade this one —
    serving vector-only results would silently change the meaning of the response."""

    status_code = 503
    code = "lexical_unavailable"


class VectorRetrievalError(DSSError):
    """Caught and swallowed by HybridRetriever into a degraded 200. Never reaches the client
    as an error (ADR-005)."""

    status_code = 503
    code = "vector_unavailable"


class EmbeddingError(DSSError):
    """Same: degraded, not fatal, on the read path. Fatal on the *write* path (indexer),
    where there is no lexical fallback to degrade to."""

    status_code = 503
    code = "embedding_unavailable"


class StorageError(DSSError):
    """Postgres is down. Writes fail. Search still works (it reads OpenSearch)."""

    status_code = 503
    code = "storage_unavailable"


class IndexWriteError(DSSError):
    status_code = 503
    code = "index_write_failed"
