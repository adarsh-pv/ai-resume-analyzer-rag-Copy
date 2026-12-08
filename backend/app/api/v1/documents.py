"""API routes for authenticated document upload, inspection, and deletion."""

import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit_by_user
from app.core.security import get_current_user
from app.db.session import get_db
from app.models.document import Document, DocumentChunk
from app.models.enums import DocumentStatus, DocumentType
from app.models.user import User
from app.schemas.document import (
    DocumentChunkOut,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentResponse,
)
from app.services.ingestion import (
    FileTooLargeError,
    IngestionError,
    IngestionService,
    delete_stored_file,
    get_document_chunk_counts,
)
from app.services.mock_ai import MockEmbeddingClient

router = APIRouter(prefix="/documents", tags=["documents"])

_UPLOAD_STREAM_CHUNK_SIZE = 64 * 1024  # 64 KB


def _to_document_response(doc: Document, chunk_count: int) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        owner_id=doc.owner_id,
        document_type=doc.document_type,
        filename=doc.filename,
        content_type=doc.content_type,
        file_size_bytes=doc.file_size_bytes,
        file_hash=doc.file_hash,
        page_count=doc.page_count,
        embedding_model=doc.embedding_model,
        embedding_dimensions=doc.embedding_dimensions,
        is_mock_embedded=bool(doc.is_mock_embedded),
        status=doc.status,
        error_message=doc.error_message,
        chunk_count=chunk_count,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


def get_ingestion_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IngestionService:
    """Dependency factory for IngestionService (overridable in tests)."""
    is_mock = settings.is_mock_ai_active
    embedding_client = (
        MockEmbeddingClient(dimensions=settings.embedding_dimensions)
        if is_mock
        else None
    )
    return IngestionService(
        db=db,
        settings=settings,
        embedding_client=embedding_client,
        is_mock=is_mock,
    )


async def read_upload_with_limit(
    file: UploadFile,
    max_bytes: int,
    chunk_size: int = _UPLOAD_STREAM_CHUNK_SIZE,
) -> bytes:
    """Stream an UploadFile in chunks and abort early if it exceeds max_bytes."""
    limit_mb = max_bytes // (1024 * 1024)
    if file.size is not None and file.size > max_bytes:
        raise FileTooLargeError(
            f"File size ({file.size} bytes) exceeds the {limit_mb} MB upload limit."
        )

    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise FileTooLargeError(
                f"File size exceeds the {limit_mb} MB upload limit."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _get_owned_document_or_404(
    db: Session,
    *,
    document_id: uuid.UUID,
    owner_id: str,
) -> Document:
    """Fetch a document only if it exists and belongs to the authenticated owner."""
    doc = db.get(Document, document_id)
    if doc is None or doc.owner_id != owner_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return doc


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    document_type: DocumentType = Form(DocumentType.OTHER),
    current_user: User = Depends(get_current_user),
    _: None = Depends(rate_limit_by_user("upload", "rate_limit_upload_requests")),
    settings: Settings = Depends(get_settings),
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentResponse:
    """Upload, validate, extract, chunk, and embed an owned document into pgvector."""
    try:
        payload = await read_upload_with_limit(file, settings.max_upload_size_bytes)
        doc, chunk_count = await run_in_threadpool(
            service.ingest_bytes,
            filename=file.filename,
            content_type=file.content_type,
            data=payload,
            document_type=document_type,
            owner_id=str(current_user.id),
        )
    except IngestionError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error_code": exc.error_code,
                "message": exc.detail,
                "document_id": str(exc.document_id) if exc.document_id else None,
                "status": exc.document_status.value if exc.document_status else None,
            },
        ) from exc

    return _to_document_response(doc, chunk_count)


@router.get("", response_model=DocumentListResponse)
def list_documents(
    document_type: DocumentType | None = Query(default=None),
    document_status: DocumentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """List uploaded documents owned by the authenticated user."""
    filters = [Document.owner_id == str(current_user.id)]
    if document_type is not None:
        filters.append(Document.document_type == document_type)
    if document_status is not None:
        filters.append(Document.status == document_status)

    total = db.scalar(select(func.count(Document.id)).where(*filters)) or 0
    docs = (
        db.scalars(
            select(Document)
            .where(*filters)
            .order_by(Document.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        .all()
    )
    chunk_counts = get_document_chunk_counts(db, [doc.id for doc in docs])
    items = [_to_document_response(doc, chunk_counts.get(doc.id, 0)) for doc in docs]
    return DocumentListResponse(items=items, total=int(total))


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: uuid.UUID,
    preview_chunks: int = Query(default=5, ge=0, le=50),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentDetailResponse:
    """Retrieve metadata, extracted text preview, and sample indexed chunks."""
    doc = _get_owned_document_or_404(
        db,
        document_id=document_id,
        owner_id=str(current_user.id),
    )

    chunk_counts = get_document_chunk_counts(db, [doc.id])
    chunks: list[DocumentChunk] = []
    if preview_chunks > 0:
        chunks = (
            db.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == doc.id)
                .order_by(DocumentChunk.chunk_index.asc())
                .limit(preview_chunks)
            )
            .all()
        )

    raw_preview = doc.raw_text[:1500] if doc.raw_text else None
    return DocumentDetailResponse(
        **_to_document_response(doc, chunk_counts.get(doc.id, 0)).model_dump(),
        raw_text_preview=raw_preview,
        chunks=[DocumentChunkOut.model_validate(chunk) for chunk in chunks],
    )


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> DocumentDeleteResponse:
    """Delete an owned document, its cascade-linked children, and its disk file."""
    doc = _get_owned_document_or_404(
        db,
        document_id=document_id,
        owner_id=str(current_user.id),
    )

    storage_path = doc.storage_path
    db.delete(doc)
    db.commit()
    delete_stored_file(storage_path, upload_dir=settings.upload_dir)
    return DocumentDeleteResponse(id=document_id, deleted=True)
