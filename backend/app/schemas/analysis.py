"""Pydantic schemas for rubric-based resume evaluation and dashboard responses."""

from datetime import datetime
import uuid

from pydantic import BaseModel, Field

DEFAULT_SCORE_DISCLAIMER = (
    "Heuristic quality indicator derived from a 5-criterion rubric. "
    "It is not an official ATS score or a hiring prediction."
)

DEFAULT_ATS_DISCLAIMER = (
    "Formatting and keyword readiness suggestions based on resume readability heuristics. "
    "This does not reproduce any proprietary employer ATS score."
)


class RubricCriterion(BaseModel):
    """Single scoring criterion out of 20 points with explanation and evidence."""

    score: int = Field(ge=0, le=20, description="Score from 0 to 20 for this criterion.")
    max_score: int = Field(default=20, ge=20, le=20)
    explanation: str = Field(min_length=1, description="Concise rationale for the score.")
    evidence: list[str] = Field(
        default_factory=list,
        description="Short quotes or facts observed directly in the resume.",
    )


class RubricBreakdown(BaseModel):
    """Five-criterion rubric totaling up to 100 points."""

    clarity: RubricCriterion
    structure: RubricCriterion
    technical_relevance: RubricCriterion
    measurable_achievements: RubricCriterion
    completeness: RubricCriterion

    @property
    def total_score(self) -> int:
        """Deterministically compute the 0-100 overall score from the 5 criteria."""
        return (
            self.clarity.score
            + self.structure.score
            + self.technical_relevance.score
            + self.measurable_achievements.score
            + self.completeness.score
        )


class ResumeOverview(BaseModel):
    """High-level summary of resume sections."""

    summary: str = Field(min_length=1)
    experience_highlights: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    skills_summary: str = Field(min_length=1)


class SkillCategory(BaseModel):
    """Technical skills grouped under a single category."""

    category: str = Field(min_length=1)
    skills: list[str] = Field(default_factory=list)


class SkillsAnalysis(BaseModel):
    """Technical skills extracted and grouped by category."""

    categories: list[SkillCategory] = Field(default_factory=list)
    missing_role_skills: list[str] = Field(
        default_factory=list,
        description="Relevant skills missing compared to target role/JD, if provided.",
    )


class StrengthItem(BaseModel):
    """Specific strong point backed by resume evidence."""

    title: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    evidence: str = Field(default="")


class ImprovementSuggestion(BaseModel):
    """Actionable improvement item for weak bullets, missing metrics, or gaps."""

    area: str = Field(min_length=1)
    issue: str = Field(min_length=1)
    suggestion: str = Field(min_length=1)
    original_excerpt: str = Field(default="")
    rewritten_example: str = Field(default="")


class ATSReview(BaseModel):
    """ATS-friendly formatting and keyword guidance without claiming an ATS score."""

    formatting_checks: list[str] = Field(default_factory=list)
    keyword_suggestions: list[str] = Field(default_factory=list)
    readability_notes: str = Field(min_length=1)
    disclaimer: str = Field(default=DEFAULT_ATS_DISCLAIMER)


class LLMResumeEvaluation(BaseModel):
    """Structured output contract returned by the LLM analyzer."""

    rubric_breakdown: RubricBreakdown
    experience_years: float | None = Field(
        default=None,
        ge=0,
        le=60,
        description="Total years of professional experience stated or clearly implied.",
    )
    overview: ResumeOverview
    skills_analysis: SkillsAnalysis
    strengths: list[StrengthItem] = Field(default_factory=list)
    improvement_suggestions: list[ImprovementSuggestion] = Field(default_factory=list)
    ats_review: ATSReview


class AnalyzeResumeRequest(BaseModel):
    """Optional parameters when requesting a resume analysis."""

    job_description_id: uuid.UUID | None = Field(
        default=None,
        description="Optional uploaded job_description document ID to tailor relevance and keywords.",
    )
    force_refresh: bool = Field(
        default=False,
        description="If true, runs a fresh LLM evaluation instead of returning a cached result.",
    )


class DashboardKPIs(BaseModel):
    """Top-level KPI card metrics for the dashboard UI."""

    resume_score: int = Field(ge=0, le=100)
    skills_detected: int = Field(ge=0)
    experience_years: float | None = None
    improvement_areas: int = Field(ge=0)
    score_disclaimer: str = DEFAULT_SCORE_DISCLAIMER


class TextTruncationInfo(BaseModel):
    """Truncation visibility metadata for a single analyzed document text."""

    was_truncated: bool = False
    original_chars: int = Field(ge=0)
    evaluated_chars: int = Field(ge=0)
    max_chars: int = Field(gt=0)


class AnalysisTruncationMetadata(BaseModel):
    """Truncation metadata for resume and optional job description inputs."""

    resume: TextTruncationInfo | None = None
    job_description: TextTruncationInfo | None = None


class ResumeAnalysisResponse(BaseModel):
    """Full resume analysis payload returned to API clients and dashboard UI."""

    id: uuid.UUID
    document_id: uuid.UUID
    job_description_id: uuid.UUID | None = None
    model_name: str
    is_mock: bool = False
    cached: bool = False
    kpis: DashboardKPIs
    rubric_breakdown: RubricBreakdown
    overview: ResumeOverview
    skills_analysis: SkillsAnalysis
    strengths: list[StrengthItem]
    improvement_suggestions: list[ImprovementSuggestion]
    ats_review: ATSReview
    truncation: AnalysisTruncationMetadata = Field(
        default_factory=AnalysisTruncationMetadata
    )
    created_at: datetime
    updated_at: datetime


class ResumeAnalysisListResponse(BaseModel):
    """List of resume analyses for a document."""

    items: list[ResumeAnalysisResponse]
    total: int
