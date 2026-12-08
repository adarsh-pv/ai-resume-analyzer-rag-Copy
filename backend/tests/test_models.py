"""Tests for SQLAlchemy ORM models, enums, and metadata configuration."""

from app.core.config import Settings
from app.db.base import Base
import app.models  # noqa: F401
from app.models.enums import DocumentStatus, DocumentType, MessageRole


def test_all_core_tables_registered() -> None:
    """All five architecture tables must be present on Base.metadata."""
    expected_tables = {
        "users",
        "documents",
        "document_chunks",
        "resume_analyses",
        "chat_sessions",
        "chat_messages",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))


def test_document_chunks_embedding_dimension_matches_settings() -> None:
    """The pgvector column dimension must match configured EMBEDDING_DIMENSIONS."""
    settings = Settings()
    chunks_table = Base.metadata.tables["document_chunks"]
    embedding_col = chunks_table.c["embedding"]
    assert getattr(embedding_col.type, "dim", None) == settings.embedding_dimensions


def test_domain_enums_cover_expected_values() -> None:
    """DocumentType, DocumentStatus, and MessageRole expose the expected values."""
    assert {item.value for item in DocumentType} == {
        "resume",
        "job_description",
        "technical_pdf",
        "project_report",
        "other",
    }
    assert {item.value for item in DocumentStatus} == {
        "pending",
        "processing",
        "ready",
        "needs_ocr",
        "failed",
    }
    assert {item.value for item in MessageRole} == {"user", "assistant"}
