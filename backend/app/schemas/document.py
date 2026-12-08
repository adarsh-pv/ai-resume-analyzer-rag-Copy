"""Pydantic schemas for uploaded documents and indexed chunks."""

from datetime import datetime
from typing import Any
import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import DocumentStatus, DocumentType


class DocumentChunkOut(BaseModel):
    """Chunk preview returned for document inspection and debugging."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    chunk_index: int
    page_number: int | None
    content: str
    chunk_metadata: dict[str, Any]
    created_at: datetime


class DocumentResponse(BaseModel):
    """Summary representation of an ingested document."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    owner_id: str | None = None
    document_type: DocumentType
    filename: str
    content_type: str
    file_size_bytes: int
    file_hash: str
    page_count: int | None = None
    embedding_model: str | None = None
    embedding_dimensions: int | None = None
    is_mock_embedded: bool = False
    status: DocumentStatus
    error_message: str | None = None
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentResponse):
    """Detailed document view including extracted text preview and indexed chunks."""

    raw_text_preview: str | None = None
    chunks: list[DocumentChunkOut] = Field(default_factory=list)


class DocumentListResponse(BaseModel):
    """Paginated list of documents."""

    items: list[DocumentResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Result of deleting a document and its indexed chunks."""

    id: uuid.UUID
    deleted: bool
