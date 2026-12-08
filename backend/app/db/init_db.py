"""Database verification, migration readiness checks, and dev-only initialization."""

import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.core.config import Settings, get_settings
from app.db.base import Base
import app.models  # noqa: F401  # Ensure all ORM models are registered on Base.metadata

logger = logging.getLogger(__name__)

REQUIRED_TABLES = {
    "users",
    "documents",
    "document_chunks",
    "resume_analyses",
    "chat_sessions",
    "chat_messages",
}


def validate_embedding_dimension(db_engine: Engine, expected_dimensions: int) -> None:
    """Verify existing document_chunks.embedding dimension matches configured model dimensions."""
    query = text(
        """
        SELECT a.atttypmod
        FROM pg_attribute a
        JOIN pg_class c ON a.attrelid = c.oid
        JOIN pg_namespace n ON c.relnamespace = n.oid
        WHERE c.relname = 'document_chunks'
          AND n.nspname = current_schema()
          AND a.attname = 'embedding'
          AND a.attnum > 0
          AND NOT a.attisdropped;
        """
    )
    with db_engine.connect() as conn:
        actual_dim = conn.execute(query).scalar_one_or_none()

    if actual_dim is not None and actual_dim > 0 and actual_dim != expected_dimensions:
        raise RuntimeError(
            f"Embedding dimension mismatch: database column document_chunks.embedding "
            f"has vector({actual_dim}), but EMBEDDING_DIMENSIONS={expected_dimensions}. "
            f"Migrate the column or update EMBEDDING_DIMENSIONS to match."
        )


def verify_db_ready(
    db_engine: Engine | None = None,
    settings: Settings | None = None,
) -> None:
    """Verify PostgreSQL connectivity, pgvector extension, migrated tables, and dimensions."""
    from app.db.session import engine

    target_engine = db_engine or engine
    active_settings = settings or get_settings()

    with target_engine.connect() as conn:
        conn.execute(text("SELECT 1"))
        pgvector_ok = bool(
            conn.execute(
                text("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            ).scalar_one()
        )
        if not pgvector_ok:
            raise RuntimeError(
                "pgvector extension is not enabled. Run 'alembic upgrade head' before starting."
            )

    existing_tables = set(inspect(target_engine).get_table_names())
    missing_tables = REQUIRED_TABLES - existing_tables
    if missing_tables:
        missing_list = ", ".join(sorted(missing_tables))
        raise RuntimeError(
            f"Database schema is incomplete (missing tables: {missing_list}). "
            "Run 'alembic upgrade head' before starting the application."
        )

    validate_embedding_dimension(target_engine, active_settings.embedding_dimensions)
    logger.info(
        "Verified migrated PostgreSQL + pgvector schema (embedding_dimensions=%s).",
        active_settings.embedding_dimensions,
    )


def init_db(
    db_engine: Engine | None = None,
    settings: Settings | None = None,
) -> None:
    """Initialize schema in dev/test only; verify explicit migrations in production."""
    from app.db.session import engine

    target_engine = db_engine or engine
    active_settings = settings or get_settings()

    if not active_settings.is_dev_environment:
        verify_db_ready(target_engine, active_settings)
        return

    with target_engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(bind=target_engine)
    validate_embedding_dimension(target_engine, active_settings.embedding_dimensions)
    logger.info(
        "Development database initialized with pgvector (embedding_dimensions=%s).",
        active_settings.embedding_dimensions,
    )
