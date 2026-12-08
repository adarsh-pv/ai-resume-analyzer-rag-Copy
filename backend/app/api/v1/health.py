"""Health check endpoint verifying FastAPI, PostgreSQL, and pgvector."""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Check API readiness, PostgreSQL connectivity, and pgvector availability."""
    db_status = "disconnected"
    pgvector_enabled = False
    detail: str | None = None

    try:
        db.execute(text("SELECT 1"))
        db_status = "connected"
        ext_installed = db.execute(
            text("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector')")
        ).scalar_one()
        pgvector_enabled = bool(ext_installed)
        if not pgvector_enabled:
            detail = "pgvector extension is not enabled in the target database."
    except SQLAlchemyError as exc:
        if settings.is_dev_environment:
            detail = f"Database connection check failed: {exc.__class__.__name__}"
        else:
            detail = "Database connectivity check failed."

    is_healthy = db_status == "connected" and pgvector_enabled
    if not is_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if is_healthy else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        database=db_status,
        pgvector_enabled=pgvector_enabled,
        embedding_model=settings.openai_embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        mock_ai=settings.is_mock_ai_active,
        detail=detail,
    )
