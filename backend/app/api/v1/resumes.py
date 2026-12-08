"""API routes for authenticated rubric-based resume analysis and dashboard retrieval."""

import uuid

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit_by_user
from app.core.security import get_current_user
from app.db.session import get_db
from app.models.analysis import ResumeAnalysis
from app.models.document import Document
from app.models.user import User
from app.schemas.analysis import (
    AnalyzeResumeRequest,
    ResumeAnalysisListResponse,
    ResumeAnalysisResponse,
)
from app.services.analyzer import (
    AnalysisError,
    ResumeAnalyzerService,
    to_analysis_response,
)
from app.services.mock_ai import MockResumeEvaluatorClient

router = APIRouter(prefix="/resumes", tags=["resumes"])


def get_resume_analyzer_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ResumeAnalyzerService:
    """Dependency factory for ResumeAnalyzerService (overridable in tests)."""
    is_mock = settings.is_mock_ai_active
    evaluator_client = MockResumeEvaluatorClient() if is_mock else None
    return ResumeAnalyzerService(
        db=db,
        settings=settings,
        evaluator_client=evaluator_client,
        is_mock=is_mock,
    )


def _ensure_owned_document(
    db: Session,
    *,
    document_id: uuid.UUID,
    owner_id: str,
) -> Document:
    doc = db.get(Document, document_id)
    if doc is None or doc.owner_id != owner_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resume document not found.",
        )
    return doc


@router.post(
    "/{document_id}/analyze",
    response_model=ResumeAnalysisResponse,
    status_code=status.HTTP_200_OK,
)
def analyze_resume(
    document_id: uuid.UUID,
    payload: AnalyzeResumeRequest = Body(default_factory=AnalyzeResumeRequest),
    current_user: User = Depends(get_current_user),
    _: None = Depends(rate_limit_by_user("ai_analyze", "rate_limit_ai_requests")),
    service: ResumeAnalyzerService = Depends(get_resume_analyzer_service),
) -> ResumeAnalysisResponse:
    """Run or return cached rubric-based analysis for an owned resume document."""
    try:
        analysis, cached = service.analyze_resume(
            document_id=document_id,
            job_description_id=payload.job_description_id,
            force_refresh=payload.force_refresh,
            owner_id=str(current_user.id),
        )
    except AnalysisError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error_code": exc.error_code,
                "message": exc.detail,
            },
        ) from exc

    return to_analysis_response(analysis, cached=cached)


def _analysis_to_response_with_docs(
    db: Session,
    analysis: ResumeAnalysis,
    *,
    resume_doc: Document,
    cached: bool,
) -> ResumeAnalysisResponse:
    jd_text: str | None = None
    if analysis.job_description is not None:
        jd_text = analysis.job_description.raw_text
    elif analysis.job_description_id is not None:
        jd_doc = db.get(Document, analysis.job_description_id)
        if jd_doc is not None and jd_doc.owner_id == resume_doc.owner_id:
            jd_text = jd_doc.raw_text

    return to_analysis_response(
        analysis,
        cached=cached,
        resume_text=resume_doc.raw_text,
        job_description_text=jd_text,
    )


@router.get("/{document_id}/analysis", response_model=ResumeAnalysisResponse)
def get_latest_resume_analysis(
    document_id: uuid.UUID,
    job_description_id: uuid.UUID | None = Query(default=None),
    include_mock: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> ResumeAnalysisResponse:
    """Fetch the most recent structured dashboard analysis for an owned resume."""
    resume_doc = _ensure_owned_document(
        db,
        document_id=document_id,
        owner_id=str(current_user.id),
    )

    filters = [ResumeAnalysis.document_id == document_id]
    if job_description_id is not None:
        filters.append(ResumeAnalysis.job_description_id == job_description_id)
    if not settings.is_mock_ai_active and not include_mock:
        filters.append(ResumeAnalysis.is_mock.is_(False))

    analysis = db.scalar(
        select(ResumeAnalysis)
        .where(*filters)
        .order_by(ResumeAnalysis.created_at.desc())
        .limit(1)
    )
    if analysis is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No analysis found for this resume yet. Call POST /analyze first.",
        )
    return _analysis_to_response_with_docs(
        db,
        analysis,
        resume_doc=resume_doc,
        cached=True,
    )


@router.get("/{document_id}/analyses", response_model=ResumeAnalysisListResponse)
def list_resume_analyses(
    document_id: uuid.UUID,
    include_mock: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> ResumeAnalysisListResponse:
    """List all saved analyses (baseline and JD-tailored) for an owned resume."""
    resume_doc = _ensure_owned_document(
        db,
        document_id=document_id,
        owner_id=str(current_user.id),
    )

    filters = [ResumeAnalysis.document_id == document_id]
    if not settings.is_mock_ai_active and not include_mock:
        filters.append(ResumeAnalysis.is_mock.is_(False))

    analyses = (
        db.scalars(
            select(ResumeAnalysis)
            .where(*filters)
            .order_by(ResumeAnalysis.created_at.desc())
        )
        .all()
    )
    items = [
        _analysis_to_response_with_docs(
            db,
            item,
            resume_doc=resume_doc,
            cached=True,
        )
        for item in analyses
    ]
    return ResumeAnalysisListResponse(items=items, total=len(items))
