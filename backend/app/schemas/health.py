"""Health check response schema."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Operational status for the FastAPI service and PostgreSQL + pgvector."""

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    database: Literal["connected", "disconnected"]
    pgvector_enabled: bool
    embedding_model: str
    embedding_dimensions: int
    mock_ai: bool = False
    detail: str | None = None
