"""Shared document ingestion, validation, extraction, chunking, and embedding service."""

from collections.abc import Sequence
import hashlib
import logging
from pathlib import Path
from typing import Protocol
import uuid
import zipfile

import docx2txt
from langchain_core.documents import Document as LangChainDocument
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    RateLimitError,
)
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.models.document import Document, DocumentChunk
from app.models.enums import DocumentStatus, DocumentType
from app.services.llm_utils import (
    OPENAI_TRANSIENT_ERRORS,
    OpenAIConfigError,
    is_valid_embedding_vector,
    validate_openai_api_key,
)

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


class IngestionError(Exception):
    """Base domain exception for document ingestion failures."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int = 400,
        error_code: str = "ingestion_error",
        document_id: uuid.UUID | None = None,
        document_status: DocumentStatus | None = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.error_code = error_code
        self.document_id = document_id
        self.document_status = document_status


class UnsupportedFileTypeError(IngestionError):
    """Raised when uploaded file extension or binary signature is unsupported."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail, status_code=415, error_code="unsupported_file_type")


class EmptyFileError(IngestionError):
    """Raised when the uploaded file has zero bytes."""

    def __init__(self, detail: str = "Uploaded file is empty.") -> None:
        super().__init__(detail, status_code=400, error_code="empty_file")


class FileTooLargeError(IngestionError):
    """Raised when the uploaded file exceeds configured byte limit."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail, status_code=413, error_code="file_too_large")


class CorruptedDocumentError(IngestionError):
    """Raised when a document cannot be parsed due to file corruption."""

    def __init__(
        self,
        detail: str,
        *,
        document_id: uuid.UUID | None = None,
    ) -> None:
        super().__init__(
            detail,
            status_code=422,
            error_code="corrupted_document",
            document_id=document_id,
            document_status=DocumentStatus.FAILED,
        )


class ScannedDocumentNeedsOCRError(IngestionError):
    """Raised when a PDF contains too little selectable text and likely needs OCR."""

    def __init__(
        self,
        detail: str,
        *,
        document_id: uuid.UUID | None = None,
    ) -> None:
        super().__init__(
            detail,
            status_code=422,
            error_code="needs_ocr",
            document_id=document_id,
            document_status=DocumentStatus.NEEDS_OCR,
        )


class EmbeddingServiceError(IngestionError):
    """Raised when generating embeddings via OpenAI fails."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int = 503,
        error_code: str = "embedding_service_error",
        document_id: uuid.UUID | None = None,
    ) -> None:
        super().__init__(
            detail,
            status_code=status_code,
            error_code=error_code,
            document_id=document_id,
            document_status=DocumentStatus.FAILED,
        )


class EmbeddingClient(Protocol):
    """Protocol for generating embedding vectors from text chunks."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string."""


class OpenAIEmbeddingClient:
    """OpenAI embedding provider with batching and bounded retries."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        try:
            api_key = validate_openai_api_key(settings)
        except OpenAIConfigError as exc:
            raise EmbeddingServiceError(
                "OPENAI_API_KEY is not configured. Set a valid key in .env to index documents.",
                status_code=503,
                error_code="openai_api_key_missing",
            ) from exc
        self._embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=api_key,
            dimensions=settings.embedding_dimensions,
        )

    @property
    def model_name(self) -> str:
        """Configured OpenAI embedding model identifier."""
        return self._settings.openai_embedding_model

    @retry(
        retry=retry_if_exception_type(OPENAI_TRANSIENT_ERRORS),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(batch)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in configured batch sizes and map API failures cleanly."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        batch_size = self._settings.embedding_batch_size
        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]
            try:
                vectors.extend(self._embed_batch(batch))
            except RateLimitError as exc:
                raise EmbeddingServiceError(
                    "OpenAI embedding rate limit reached. Please retry shortly.",
                    status_code=429,
                    error_code="embedding_rate_limited",
                ) from exc
            except AuthenticationError as exc:
                raise EmbeddingServiceError(
                    "OpenAI authentication failed. Check OPENAI_API_KEY in .env.",
                    status_code=503,
                    error_code="openai_auth_failed",
                ) from exc
            except (APIConnectionError, APITimeoutError, InternalServerError, APIError) as exc:
                raise EmbeddingServiceError(
                    "OpenAI embedding service is temporarily unavailable.",
                    status_code=503,
                    error_code="embedding_upstream_error",
                ) from exc
        return vectors


def sanitize_filename(filename: str | None) -> str:
    """Strip directory components and ensure a non-empty filename."""
    cleaned = Path(filename or "").name.strip()
    if not cleaned:
        return "uploaded_document"
    return cleaned[:255]


def validate_upload_payload(
    filename: str | None,
    content_type: str | None,
    data: bytes,
    max_size_bytes: int,
) -> tuple[str, str, str]:
    """Validate filename, extension, magic bytes, and payload size."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed types: {allowed}."
        )

    if not data:
        raise EmptyFileError("Uploaded file is empty.")

    if len(data) > max_size_bytes:
        limit_mb = max_size_bytes // (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({len(data)} bytes) exceeds the {limit_mb} MB upload limit."
        )

    _validate_file_signature(ext, data)
    canonical_mime = content_type or ALLOWED_EXTENSIONS[ext]
    return safe_name, ext, canonical_mime


def _validate_file_signature(ext: str, data: bytes) -> None:
    """Verify binary signatures or UTF-8 readability match the file extension."""
    if ext == ".pdf":
        if b"%PDF-" not in data[:1024]:
            raise UnsupportedFileTypeError("File does not have a valid PDF signature.")
        return

    if ext == ".docx":
        if not data.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            raise UnsupportedFileTypeError("File does not have a valid DOCX archive signature.")
        return

    if ext in {".txt", ".md"}:
        if b"\x00" in data[:4096]:
            raise UnsupportedFileTypeError("Text upload appears to contain binary content.")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise UnsupportedFileTypeError(
                "Text upload must be valid UTF-8 encoded text."
            ) from exc


def extract_langchain_documents(
    file_path: Path,
    ext: str,
) -> tuple[list[LangChainDocument], int]:
    """Extract per-page LangChain Documents and total page count from a saved file."""
    if ext == ".pdf":
        return _extract_pdf_pages(file_path)
    if ext == ".docx":
        return _extract_docx(file_path)
    if ext in {".txt", ".md"}:
        return _extract_text_file(file_path)
    raise UnsupportedFileTypeError(f"Unsupported file extension '{ext}'.")


def _extract_pdf_pages(file_path: Path) -> tuple[list[LangChainDocument], int]:
    """Extract text page-by-page from a PDF file using pypdf."""
    try:
        reader = PdfReader(str(file_path))
        if reader.is_encrypted:
            raise CorruptedDocumentError(
                "Encrypted or password-protected PDFs are not supported."
            )
        pages: list[LangChainDocument] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(
                    LangChainDocument(
                        page_content=text,
                        metadata={"page": idx},
                    )
                )
        return pages, len(reader.pages)
    except CorruptedDocumentError:
        raise
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
        raise CorruptedDocumentError(
            "Unable to parse PDF file. The file may be corrupted."
        ) from exc


def _extract_docx(file_path: Path) -> tuple[list[LangChainDocument], int]:
    """Extract text from a DOCX file via docx2txt."""
    try:
        text = (docx2txt.process(str(file_path)) or "").strip()
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
        raise CorruptedDocumentError(
            "Unable to parse DOCX file. The file may be corrupted."
        ) from exc

    pages = [LangChainDocument(page_content=text, metadata={"page": 1})] if text else []
    return pages, 1


def _extract_text_file(file_path: Path) -> tuple[list[LangChainDocument], int]:
    """Read UTF-8 text or markdown file into a single LangChain Document."""
    try:
        text = file_path.read_text(encoding="utf-8").strip()
    except (UnicodeDecodeError, OSError) as exc:
        raise CorruptedDocumentError("Unable to read UTF-8 text document.") from exc

    pages = [LangChainDocument(page_content=text, metadata={"page": 1})] if text else []
    return pages, 1


def chunk_documents(
    pages: Sequence[LangChainDocument],
    *,
    filename: str,
    document_type: DocumentType,
    settings: Settings,
) -> list[LangChainDocument]:
    """Split extracted pages into overlapping chunks while preserving page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(list(pages))
    if len(chunks) > settings.max_chunks_per_document:
        raise IngestionError(
            f"Document produced {len(chunks)} chunks, exceeding the limit of "
            f"{settings.max_chunks_per_document}. Please split into smaller files.",
            status_code=422,
            error_code="document_too_many_chunks",
        )

    for idx, chunk in enumerate(chunks):
        page_num = chunk.metadata.get("page")
        chunk.metadata = {
            "source": filename,
            "document_type": document_type.value,
            "page": page_num,
            "chunk_index": idx,
            "char_count": len(chunk.page_content),
        }
    return chunks


class IngestionService:
    """Orchestrates shared document upload, text extraction, chunking, and pgvector storage."""

    def __init__(
        self,
        db: Session,
        settings: Settings,
        embedding_client: EmbeddingClient | None = None,
        *,
        is_mock: bool | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._embedding_client = embedding_client
        self._is_mock = settings.is_mock_ai_active if is_mock is None else is_mock

    def ingest_bytes(
        self,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
        document_type: DocumentType,
        owner_id: str | None = None,
    ) -> tuple[Document, int]:
        """Validate, extract, chunk, embed, and persist a document in PostgreSQL + pgvector."""
        safe_name, ext, canonical_mime = validate_upload_payload(
            filename=filename,
            content_type=content_type,
            data=data,
            max_size_bytes=self._settings.max_upload_size_bytes,
        )

        doc_id = uuid.uuid4()
        file_hash = hashlib.sha256(data).hexdigest()
        upload_dir = self._settings.upload_dir.resolve()
        upload_dir.mkdir(parents=True, exist_ok=True)
        _chmod_safe(upload_dir, 0o700)
        disk_path = (upload_dir / f"{doc_id}{ext}").resolve()
        if not disk_path.is_relative_to(upload_dir):
            raise IngestionError(
                "Invalid resolved upload path.",
                status_code=400,
                error_code="invalid_storage_path",
            )
        disk_path.write_bytes(data)
        _chmod_safe(disk_path, 0o600)

        doc = Document(
            id=doc_id,
            owner_id=owner_id,
            document_type=document_type,
            filename=safe_name,
            content_type=canonical_mime,
            file_size_bytes=len(data),
            file_hash=file_hash,
            storage_path=str(disk_path),
            status=DocumentStatus.PROCESSING,
        )
        try:
            self._db.add(doc)
            self._db.commit()
            self._db.refresh(doc)
        except Exception as exc:
            self._db.rollback()
            delete_stored_file(str(disk_path), upload_dir=upload_dir)
            raise IngestionError(
                "Failed to persist document metadata.",
                status_code=503,
                error_code="document_persistence_error",
            ) from exc

        try:
            pages, page_count = extract_langchain_documents(disk_path, ext)
            raw_text = "\n\n".join(page.page_content for page in pages).strip()
            meaningful_chars = len("".join(raw_text.split()))

            if meaningful_chars < self._settings.min_extracted_chars:
                if ext == ".pdf":
                    message = (
                        "PDF contains little or no selectable text and likely requires OCR "
                        "before analysis or RAG indexing."
                    )
                    self._mark_failure(doc, DocumentStatus.NEEDS_OCR, message, page_count)
                    raise ScannedDocumentNeedsOCRError(message, document_id=doc.id)

                message = (
                    f"Extracted text is shorter than the minimum {self._settings.min_extracted_chars} "
                    "non-whitespace characters."
                )
                self._mark_failure(doc, DocumentStatus.FAILED, message, page_count)
                raise CorruptedDocumentError(message, document_id=doc.id)

            chunks = chunk_documents(
                pages,
                filename=safe_name,
                document_type=document_type,
                settings=self._settings,
            )
            embedder = self._get_embedding_client()
            vectors = embedder.embed_documents([chunk.page_content for chunk in chunks])
            self._validate_vectors(chunks, vectors)

            chunk_rows = [
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    page_number=chunk.metadata.get("page"),
                    chunk_metadata=chunk.metadata,
                    content=chunk.page_content,
                    embedding=vector,
                )
                for idx, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
            ]
            self._db.add_all(chunk_rows)

            doc.raw_text = raw_text
            doc.page_count = page_count
            doc.embedding_model = getattr(
                embedder,
                "model_name",
                self._settings.openai_embedding_model,
            )
            doc.embedding_dimensions = self._settings.embedding_dimensions
            doc.is_mock_embedded = self._is_mock
            doc.status = DocumentStatus.READY
            doc.error_message = None
            self._db.commit()
            self._db.refresh(doc)
            return doc, len(chunk_rows)

        except IngestionError as exc:
            if doc.status == DocumentStatus.PROCESSING:
                self._mark_failure(
                    doc,
                    exc.document_status or DocumentStatus.FAILED,
                    exc.detail,
                    doc.page_count,
                )
            if exc.document_id is None:
                exc.document_id = doc.id
            raise
        except Exception as exc:
            logger.exception("Unexpected failure ingesting document %s", doc.id)
            self._mark_failure(
                doc,
                DocumentStatus.FAILED,
                "Unexpected error while processing document.",
                doc.page_count,
            )
            raise IngestionError(
                "Unexpected error while processing document.",
                status_code=500,
                error_code="internal_ingestion_error",
                document_id=doc.id,
                document_status=DocumentStatus.FAILED,
            ) from exc

    def _get_embedding_client(self) -> EmbeddingClient:
        if self._embedding_client is None:
            self._embedding_client = OpenAIEmbeddingClient(self._settings)
        return self._embedding_client

    def _validate_vectors(
        self,
        chunks: Sequence[LangChainDocument],
        vectors: Sequence[list[float]],
    ) -> None:
        if len(vectors) != len(chunks):
            raise EmbeddingServiceError(
                "Embedding provider returned an unexpected number of vectors."
            )
        expected_dim = self._settings.embedding_dimensions
        for vector in vectors:
            if len(vector) != expected_dim:
                raise EmbeddingServiceError(
                    f"Embedding dimension mismatch: expected {expected_dim}, got {len(vector)}."
                )
            if not is_valid_embedding_vector(vector, expected_dim):
                raise EmbeddingServiceError(
                    "Embedding provider returned a non-finite or zero-norm vector."
                )

    def _mark_failure(
        self,
        doc: Document,
        status_value: DocumentStatus,
        message: str,
        page_count: int | None,
    ) -> None:
        doc.status = status_value
        doc.error_message = message
        doc.page_count = page_count
        try:
            self._db.commit()
            self._db.refresh(doc)
        except Exception:
            self._db.rollback()
            logger.exception("Failed persisting failure status for document %s", doc.id)


def _chmod_safe(path: Path, mode: int) -> None:
    try:
        path.chmod(mode)
    except OSError:
        logger.debug("Could not apply chmod %o to %s", mode, path)


def get_document_chunk_counts(
    db: Session,
    document_ids: Sequence[uuid.UUID],
) -> dict[uuid.UUID, int]:
    """Return chunk counts keyed by document_id."""
    if not document_ids:
        return {}
    rows = db.execute(
        select(DocumentChunk.document_id, func.count(DocumentChunk.id))
        .where(DocumentChunk.document_id.in_(document_ids))
        .group_by(DocumentChunk.document_id)
    ).all()
    return {doc_id: int(count) for doc_id, count in rows}


def delete_stored_file(
    storage_path: str | None,
    *,
    upload_dir: Path | None = None,
) -> bool:
    """Remove an uploaded document file inside upload_dir if it exists."""
    if not storage_path:
        return True
    path = Path(storage_path).resolve()
    if upload_dir is not None:
        allowed_root = upload_dir.resolve()
        if not path.is_relative_to(allowed_root):
            logger.warning(
                "Refusing to delete file outside upload_dir: %s",
                storage_path,
            )
            return False
    try:
        if path.is_file():
            path.unlink()
        return True
    except OSError:
        logger.exception("Failed to remove stored upload file %s", path)
        return False
