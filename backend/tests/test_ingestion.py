"""Tests for Phase 2 document validation, extraction, chunking, and ingestion routes."""

from datetime import datetime, timezone
import io
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
from langchain_core.documents import Document as LangChainDocument
from pypdf import PdfWriter
import pytest

from app.api.v1.documents import get_ingestion_service
from app.core.config import Settings
from app.core.rate_limit import default_rate_limiter
from app.core.security import get_current_user
from app.db.session import get_db
from app.main import app
from app.models.document import Document, DocumentChunk
from app.models.enums import DocumentStatus, DocumentType
from app.models.user import User
from app.services.ingestion import (
    CorruptedDocumentError,
    EmbeddingServiceError,
    EmptyFileError,
    FileTooLargeError,
    IngestionError,
    IngestionService,
    OpenAIEmbeddingClient,
    ScannedDocumentNeedsOCRError,
    UnsupportedFileTypeError,
    chunk_documents,
    validate_upload_payload,
)


class FakeEmbeddingClient:
    """Deterministic local embedding client for offline unit tests."""

    def __init__(self, dimensions: int = 1536) -> None:
        self.dimensions = dimensions
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[0.01] * self.dimensions for _ in texts]


class FakeSession:
    """Minimal in-memory SQLAlchemy Session stand-in for IngestionService tests."""

    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, Document] = {}
        self.chunks: list[DocumentChunk] = []

    def add(self, obj: object) -> None:
        if isinstance(obj, Document):
            now = datetime.now(timezone.utc)
            if obj.created_at is None:
                obj.created_at = now
            if obj.updated_at is None:
                obj.updated_at = now
            self.docs[obj.id] = obj

    def add_all(self, objs: list[object]) -> None:
        for obj in objs:
            if isinstance(obj, DocumentChunk):
                if obj.id is None:
                    obj.id = uuid.uuid4()
                if obj.created_at is None:
                    obj.created_at = datetime.now(timezone.utc)
                self.chunks.append(obj)

    def commit(self) -> None:
        for doc in self.docs.values():
            doc.updated_at = datetime.now(timezone.utc)

    def refresh(self, _obj: object) -> None:
        return None

    def get(self, model: type[object], key: uuid.UUID) -> object | None:
        if model is Document:
            return self.docs.get(key)
        return None


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        upload_dir=tmp_path / "uploads",
        min_extracted_chars=20,
        chunk_size=120,
        chunk_overlap=20,
        **overrides,
    )


def test_validate_upload_payload_rejects_bad_inputs() -> None:
    """Validation rejects unsupported types, spoofed headers, empty files, and oversized files."""
    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_payload("malware.exe", "application/octet-stream", b"hello", 1024)

    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_payload("fake.pdf", "application/pdf", b"not-a-pdf", 1024)

    with pytest.raises(UnsupportedFileTypeError):
        validate_upload_payload("fake.docx", None, b"not-a-zip", 1024)

    with pytest.raises(EmptyFileError):
        validate_upload_payload("resume.txt", "text/plain", b"", 1024)

    with pytest.raises(FileTooLargeError):
        validate_upload_payload("resume.txt", "text/plain", b"a" * 2048, 1024)


def test_validate_upload_payload_sanitizes_path_traversal() -> None:
    """Directory components are stripped from uploaded filenames."""
    safe_name, ext, mime = validate_upload_payload(
        "../../secrets/my_resume.txt",
        None,
        b"Senior Python FastAPI engineer with PostgreSQL experience.",
        1024 * 1024,
    )
    assert safe_name == "my_resume.txt"
    assert ext == ".txt"
    assert mime == "text/plain"


def test_chunk_documents_preserves_page_metadata_and_enforces_limit(tmp_path: Path) -> None:
    """Chunking preserves page metadata and enforces max_chunks_per_document."""
    settings = _make_settings(tmp_path, max_chunks_per_document=10)
    pages = [
        LangChainDocument(page_content="Experience " * 18, metadata={"page": 1}),
        LangChainDocument(page_content="Education " * 18, metadata={"page": 2}),
    ]
    chunks = chunk_documents(
        pages,
        filename="resume.pdf",
        document_type=DocumentType.RESUME,
        settings=settings,
    )
    assert len(chunks) >= 2
    assert chunks[0].metadata["page"] == 1
    assert chunks[-1].metadata["page"] == 2
    assert chunks[0].metadata["document_type"] == "resume"

    tight_settings = _make_settings(tmp_path, max_chunks_per_document=1)
    with pytest.raises(IngestionError) as exc_info:
        chunk_documents(
            pages,
            filename="resume.pdf",
            document_type=DocumentType.RESUME,
            settings=tight_settings,
        )
    assert exc_info.value.error_code == "document_too_many_chunks"


def test_ingest_bytes_happy_path_indexes_chunks_and_sets_ready(tmp_path: Path) -> None:
    """Valid text document is saved, chunked, embedded, and marked ready."""
    db = FakeSession()
    settings = _make_settings(tmp_path)
    embedder = FakeEmbeddingClient(dimensions=settings.embedding_dimensions)
    service = IngestionService(db=db, settings=settings, embedding_client=embedder)

    resume_text = (
        "Adarsh Kumar - Backend Engineer\n"
        "Skills: Python, FastAPI, PostgreSQL, pgvector, LangChain, OpenAI API, Docker.\n"
        "Experience: 4 years building scalable RAG document pipelines and REST APIs."
    ).encode("utf-8")

    doc, chunk_count = service.ingest_bytes(
        filename="adarsh_resume.txt",
        content_type="text/plain",
        data=resume_text,
        document_type=DocumentType.RESUME,
        owner_id="user-1",
    )

    assert doc.status == DocumentStatus.READY
    assert doc.document_type == DocumentType.RESUME
    assert doc.owner_id == "user-1"
    assert doc.page_count == 1
    assert "FastAPI" in (doc.raw_text or "")
    assert Path(doc.storage_path).is_file()
    assert chunk_count == len(db.chunks) >= 1
    assert len(db.chunks[0].embedding) == settings.embedding_dimensions


def test_ingest_bytes_detects_scanned_pdf_needs_ocr(tmp_path: Path) -> None:
    """A valid PDF with no selectable text is marked NEEDS_OCR instead of indexing empty chunks."""
    db = FakeSession()
    settings = _make_settings(tmp_path)
    service = IngestionService(
        db=db,
        settings=settings,
        embedding_client=FakeEmbeddingClient(),
    )

    with pytest.raises(ScannedDocumentNeedsOCRError) as exc_info:
        service.ingest_bytes(
            filename="scanned_resume.pdf",
            content_type="application/pdf",
            data=_make_blank_pdf_bytes(),
            document_type=DocumentType.RESUME,
        )

    doc = db.docs[exc_info.value.document_id]
    assert doc.status == DocumentStatus.NEEDS_OCR
    assert "OCR" in (doc.error_message or "")
    assert db.chunks == []


def test_ingest_bytes_marks_corrupted_pdf_failed(tmp_path: Path) -> None:
    """A corrupted PDF raises CorruptedDocumentError and persists FAILED status."""
    db = FakeSession()
    settings = _make_settings(tmp_path)
    service = IngestionService(
        db=db,
        settings=settings,
        embedding_client=FakeEmbeddingClient(),
    )

    with pytest.raises(CorruptedDocumentError) as exc_info:
        service.ingest_bytes(
            filename="broken.pdf",
            content_type="application/pdf",
            data=b"%PDF-1.4\nthis-is-corrupted-and-not-valid-pdf-objects",
            document_type=DocumentType.TECHNICAL_PDF,
        )

    doc = db.docs[exc_info.value.document_id]
    assert doc.status == DocumentStatus.FAILED
    assert db.chunks == []


def test_ingest_bytes_rejects_mismatched_embedding_dimension(tmp_path: Path) -> None:
    """Embedding vectors with wrong dimension fail cleanly before DB commit."""
    db = FakeSession()
    settings = _make_settings(tmp_path)
    service = IngestionService(
        db=db,
        settings=settings,
        embedding_client=FakeEmbeddingClient(dimensions=512),
    )

    with pytest.raises(EmbeddingServiceError):
        service.ingest_bytes(
            filename="notes.txt",
            content_type="text/plain",
            data=b"Technical project report covering FastAPI and pgvector architecture.",
            document_type=DocumentType.PROJECT_REPORT,
        )

    saved_doc = next(iter(db.docs.values()))
    assert saved_doc.status == DocumentStatus.FAILED


def test_ingest_bytes_rejects_nan_or_zero_norm_vectors(tmp_path: Path) -> None:
    """Embedding vectors containing NaN or all zeros are rejected before DB insert."""
    class _BadVectorEmbedder:
        def __init__(self, vec: list[float]) -> None:
            self._vec = vec

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [list(self._vec) for _ in texts]

    settings = _make_settings(tmp_path)
    for bad_vec in ([0.0] * 1536, [float("nan")] + [0.1] * 1535):
        db = FakeSession()
        service = IngestionService(
            db=db,
            settings=settings,
            embedding_client=_BadVectorEmbedder(bad_vec),
        )
        with pytest.raises(EmbeddingServiceError):
            service.ingest_bytes(
                filename="notes.txt",
                content_type="text/plain",
                data=b"Technical project report covering FastAPI and pgvector architecture.",
                document_type=DocumentType.PROJECT_REPORT,
            )
        assert db.chunks == []


def test_openai_embedding_client_requires_api_key(tmp_path: Path) -> None:
    """Missing or placeholder OPENAI_API_KEY fails with clear configuration error."""
    settings = _make_settings(tmp_path, openai_api_key="your-openai-api-key-here")
    with pytest.raises(EmbeddingServiceError) as exc_info:
        OpenAIEmbeddingClient(settings)
    assert exc_info.value.error_code == "openai_api_key_missing"


def _make_test_user() -> User:
    now = datetime.now(timezone.utc)
    return User(
        id=uuid.uuid4(),
        email="owner@example.com",
        hashed_password="hashed",
        full_name="Owner",
        is_active=True,
        created_at=now,
        updated_at=now,
    )


def test_upload_endpoint_returns_201_and_handles_errors(tmp_path: Path) -> None:
    """Upload endpoint returns 201 for valid uploads and structured 415/422 errors."""
    default_rate_limiter.reset()
    fake_db = FakeSession()
    user = _make_test_user()
    settings = _make_settings(tmp_path)
    service = IngestionService(
        db=fake_db,
        settings=settings,
        embedding_client=FakeEmbeddingClient(dimensions=settings.embedding_dimensions),
    )

    app.dependency_overrides[get_ingestion_service] = lambda: service
    app.dependency_overrides[get_current_user] = lambda: user
    try:
        client = TestClient(app)

        ok_response = client.post(
            "/api/v1/documents/upload",
            data={"document_type": "job_description", "owner_id": "spoofed-owner"},
            files={
                "file": (
                    "backend_jd.txt",
                    b"Looking for Python FastAPI developer with PostgreSQL and pgvector skills.",
                    "text/plain",
                )
            },
        )
        assert ok_response.status_code == 201
        ok_data = ok_response.json()
        assert ok_data["status"] == "ready"
        assert ok_data["document_type"] == "job_description"
        assert ok_data["owner_id"] == str(user.id)
        assert ok_data["chunk_count"] >= 1

        bad_type_response = client.post(
            "/api/v1/documents/upload",
            data={"document_type": "resume"},
            files={"file": ("script.py", b"print('hello')", "text/x-python")},
        )
        assert bad_type_response.status_code == 415
        assert bad_type_response.json()["detail"]["error_code"] == "unsupported_file_type"

        ocr_response = client.post(
            "/api/v1/documents/upload",
            data={"document_type": "resume"},
            files={"file": ("scan.pdf", _make_blank_pdf_bytes(), "application/pdf")},
        )
        assert ocr_response.status_code == 422
        assert ocr_response.json()["detail"]["status"] == "needs_ocr"
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()


def test_get_document_returns_404_when_missing() -> None:
    """GET /api/v1/documents/{id} returns 404 for unknown document IDs."""
    fake_db = FakeSession()
    user = _make_test_user()
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_current_user] = lambda: user
    try:
        client = TestClient(app)
        response = client.get(f"/api/v1/documents/{uuid.uuid4()}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 404
