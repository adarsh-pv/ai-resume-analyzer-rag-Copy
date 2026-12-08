"""ORM model for structured, rubric-based resume analysis."""

from typing import TYPE_CHECKING, Any
import uuid

from sqlalchemy import Boolean, CheckConstraint, Float, ForeignKey, Index, Integer, String, false
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.document import Document


class ResumeAnalysis(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Structured resume evaluation tied to a processed resume document."""

    __tablename__ = "resume_analyses"
    __table_args__ = (
        CheckConstraint(
            "overall_score >= 0 AND overall_score <= 100",
            name="ck_resume_analysis_score_range",
        ),
        CheckConstraint("skills_count >= 0", name="ck_resume_analysis_skills_count"),
        CheckConstraint("improvement_count >= 0", name="ck_resume_analysis_improvement_count"),
        Index(
            "ix_resume_analyses_doc_jd_mock_created",
            "document_id",
            "job_description_id",
            "is_mock",
            "created_at",
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    job_description_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    is_mock: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=false(),
    )

    # Dashboard KPI fields (overall_score is deterministically computed from rubric_breakdown)
    overall_score: Mapped[int] = mapped_column(Integer, nullable=False)
    rubric_breakdown: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    skills_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    experience_years: Mapped[float | None] = mapped_column(Float, nullable=True)
    improvement_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Structured dashboard sections
    overview: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    skills_analysis: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    strengths: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    improvement_suggestions: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB,
        nullable=False,
    )
    ats_review: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    document: Mapped["Document"] = relationship(
        back_populates="resume_analyses",
        foreign_keys=[document_id],
    )
    job_description: Mapped["Document | None"] = relationship(
        foreign_keys=[job_description_id],
    )
