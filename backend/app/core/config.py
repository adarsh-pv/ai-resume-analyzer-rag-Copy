"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Support running uvicorn from either repo root or backend/
ROOT_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
BACKEND_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
DEV_MOCK_ALLOWED_ENVS = {"development", "dev", "local", "test"}
DEV_DEFAULT_JWT_SECRET = "dev-insecure-jwt-secret-change-in-production-32bytes"


class Settings(BaseSettings):
    """Typed runtime settings for FastAPI, database, and AI pipelines."""

    app_name: str = "AI Resume Analyzer & Document RAG API"
    app_version: str = "0.1.0"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"

    # PostgreSQL + pgvector
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5433/ai_resume_rag"

    # OpenAI & Embedding Configuration
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, gt=0, le=4096)
    mock_ai: bool = False
    allow_mock_ai_in_production: bool = False

    # Ingestion & Security Guardrails
    max_upload_size_mb: int = Field(default=10, gt=0, le=100)
    min_extracted_chars: int = Field(default=50, ge=1)
    chunk_size: int = Field(default=800, gt=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)
    max_chunks_per_document: int = Field(default=500, gt=0, le=5000)
    embedding_batch_size: int = Field(default=64, gt=0, le=512)
    upload_dir: Path = Path("./uploads")

    # RAG Chatbot
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_history_window: int = Field(default=8, ge=0, le=30)
    rag_max_context_chars: int = Field(default=12000, ge=1000, le=50000)

    # CORS
    cors_origins: List[str] = ["http://localhost:5173"]

    # Authentication & Rate Limiting
    jwt_secret_key: str = DEV_DEFAULT_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, gt=0, le=10080)
    expose_api_docs: bool | None = None
    trust_proxy_headers: bool = False
    rate_limit_enabled: bool = True
    rate_limit_window_seconds: int = Field(default=60, gt=0, le=3600)
    rate_limit_auth_requests: int = Field(default=10, gt=0, le=1000)
    rate_limit_upload_requests: int = Field(default=10, gt=0, le=1000)
    rate_limit_ai_requests: int = Field(default=20, gt=0, le=1000)

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_ENV_PATH), str(BACKEND_ENV_PATH)),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> List[str]:
        """Allow comma-separated CORS origins in addition to JSON arrays."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                import json

                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError("CORS_ORIGINS JSON array is invalid.") from exc
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS JSON value must be a list of strings.")
                return [str(origin).strip() for origin in parsed if str(origin).strip()]
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip() for origin in value]
        return ["http://localhost:5173"]

    @model_validator(mode="after")
    def validate_environment_settings(self) -> "Settings":
        """Enforce strict security invariants outside local/dev/test environments."""
        if self.jwt_algorithm != "HS256":
            raise ValueError(f"Unsupported JWT_ALGORITHM '{self.jwt_algorithm}'. Only HS256 is supported.")

        if self.is_dev_environment:
            return self

        if self.mock_ai and not self.is_mock_ai_active:
            raise ValueError(
                "MOCK_AI=true requires a development environment "
                "or explicit production opt-in via ALLOW_MOCK_AI_IN_PRODUCTION=true."
            )
        secret = self.jwt_secret_key.strip()
        if (
            secret == DEV_DEFAULT_JWT_SECRET
            or len(secret) < 32
            or len(set(secret)) < 8
        ):
            raise ValueError(
                "Production requires a non-default high-entropy JWT_SECRET_KEY of at least 32 characters."
            )
        if not self.database_url.startswith("postgresql") or "postgres:postgres@" in self.database_url:
            raise ValueError(
                "Production DATABASE_URL must use PostgreSQL with non-default credentials."
            )
        if not self.cors_origins or any(origin == "*" for origin in self.cors_origins):
            raise ValueError(
                "Production CORS_ORIGINS must specify explicit origins and cannot contain '*'."
            )
        if not self.is_mock_ai_active and self.openai_api_key.strip() in {
            "",
            "your-openai-api-key-here",
        }:
            raise ValueError("Production requires a configured OPENAI_API_KEY.")
        return self

    @property
    def is_dev_environment(self) -> bool:
        """Return True when running in a local/development/test environment."""
        return self.app_env.strip().lower() in DEV_MOCK_ALLOWED_ENVS

    @property
    def docs_enabled(self) -> bool:
        """Expose Swagger/OpenAPI docs in dev by default, disabled in production unless opted in."""
        if self.expose_api_docs is not None:
            return self.expose_api_docs
        return self.is_dev_environment

    @property
    def is_mock_ai_active(self) -> bool:
        """Return True when mock_ai is enabled in dev/test or explicitly opted into in production."""
        return self.mock_ai and (
            self.is_dev_environment
            or (
                self.app_env.strip().lower() == "production"
                and self.allow_mock_ai_in_production
            )
        )

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
