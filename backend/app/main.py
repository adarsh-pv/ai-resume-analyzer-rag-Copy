"""FastAPI application entrypoint."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.db.init_db import init_db, verify_db_ready

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Prepare protected upload directory and verify/initialize database schema."""
    settings: Settings = getattr(application.state, "settings", None) or get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    try:
        settings.upload_dir.chmod(0o700)
    except OSError:
        pass
    try:
        if settings.is_dev_environment:
            init_db(settings=settings)
        else:
            verify_db_ready(settings=settings)
    except SQLAlchemyError as exc:
        if settings.is_dev_environment:
            logger.warning(
                "Database initialization skipped at startup (%s). "
                "Ensure PostgreSQL + pgvector is running.",
                exc.__class__.__name__,
            )
        else:
            logger.error(
                "Fatal database initialization failure in '%s' environment (%s).",
                settings.app_env,
                exc.__class__.__name__,
            )
            raise
    yield


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = custom_settings or get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    application.state.settings = settings

    register_exception_handlers(application)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    application.include_router(api_router, prefix=settings.api_v1_prefix)
    return application


app = create_app()
