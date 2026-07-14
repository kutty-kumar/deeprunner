"""POST /documents, GET /documents/{id}, PUT /documents/{id}, DELETE /documents/{id}."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel, Field

from dss.api.deps import LimitedTenantCtx
from dss.domain.models import Document, IndexingStatus
from dss.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_TITLE = 512
MAX_BODY = 1_000_000


class DocumentIn(BaseModel):
    title: Annotated[str, Field(min_length=1, max_length=MAX_TITLE)]
    body: Annotated[str, Field(min_length=1, max_length=MAX_BODY)]
    metadata: dict[str, Any] = Field(default_factory=dict)


class AcceptedOut(BaseModel):
    """202, not 201. The document is durable but NOT yet searchable, and the response says so
    rather than implying a completed write (ADR-003)."""

    id: str
    indexing_status: IndexingStatus
    links: dict[str, str]


class DocumentOut(BaseModel):
    id: str
    tenant_id: str
    title: str
    body: str
    metadata: dict[str, Any]
    version: int
    indexing_status: IndexingStatus
    created_at: str
    updated_at: str

    @classmethod
    def of(cls, doc: Document) -> DocumentOut:
        return cls(
            id=doc.id,
            tenant_id=doc.tenant_id,
            title=doc.title,
            body=doc.body,
            metadata=doc.metadata,
            version=doc.version,
            indexing_status=doc.indexing_status,
            created_at=doc.created_at.isoformat(),
            updated_at=doc.updated_at.isoformat(),
        )


def _service(request: Request) -> DocumentService:
    return request.app.state.document_service  # type: ignore[no-any-return]


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=AcceptedOut,
    summary="Ingest a document (async indexing)",
)
async def create_document(
    request: Request, payload: DocumentIn, ctx: LimitedTenantCtx
) -> AcceptedOut:
    doc = await _service(request).create(
        ctx, title=payload.title, body=payload.body, metadata=payload.metadata
    )
    return AcceptedOut(
        id=doc.id,
        indexing_status=doc.indexing_status,
        links={"self": f"/documents/{doc.id}"},
    )


@router.get(
    "/{doc_id}",
    response_model=DocumentOut,
    summary="Fetch a document by id (strongly consistent — reads Postgres)",
)
async def get_document(request: Request, doc_id: str, ctx: LimitedTenantCtx) -> DocumentOut:
    # Reads the system of record, not the index. This is what makes read-your-writes work
    # immediately even though search is eventually consistent (HLD §4).
    return DocumentOut.of(await _service(request).get(ctx, doc_id))


@router.put("/{doc_id}", status_code=status.HTTP_202_ACCEPTED, response_model=AcceptedOut)
async def update_document(
    request: Request, doc_id: str, payload: DocumentIn, ctx: LimitedTenantCtx
) -> AcceptedOut:
    doc = await _service(request).update(
        ctx, doc_id, title=payload.title, body=payload.body, metadata=payload.metadata
    )
    return AcceptedOut(
        id=doc.id,
        indexing_status=doc.indexing_status,
        links={"self": f"/documents/{doc.id}"},
    )


@router.delete(
    "/{doc_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document (synchronous in BOTH stores — ADR-003)",
)
async def delete_document(request: Request, doc_id: str, ctx: LimitedTenantCtx) -> Response:
    await _service(request).delete(ctx, doc_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
