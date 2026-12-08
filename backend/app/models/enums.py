"""Domain enums shared across ORM models and Pydantic schemas."""

from enum import Enum


class DocumentType(str, Enum):
    """Supported uploaded document categories."""

    RESUME = "resume"
    JOB_DESCRIPTION = "job_description"
    TECHNICAL_PDF = "technical_pdf"
    PROJECT_REPORT = "project_report"
    OTHER = "other"


class DocumentStatus(str, Enum):
    """Processing lifecycle states for an uploaded document."""

    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    NEEDS_OCR = "needs_ocr"
    FAILED = "failed"


class MessageRole(str, Enum):
    """Supported chat message roles."""

    USER = "user"
    ASSISTANT = "assistant"
