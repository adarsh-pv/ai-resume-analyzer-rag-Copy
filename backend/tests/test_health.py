"""Tests for the FastAPI health endpoint and settings parsing."""

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.core.config import Settings
from app.db.session import get_db
from app.main import app


class _HealthyResult:
    def __init__(self, value: object) -> None:
        self._value = value

    def scalar_one(self) -> object:
        return self._value


class _HealthySession:
    def execute(self, statement: object) -> _HealthyResult:
        sql = str(statement)
        if "pg_extension" in sql:
            return _HealthyResult(True)
        return _HealthyResult(1)


class _BrokenSession:
    def execute(self, _statement: object) -> None:
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))


def test_health_ok_when_db_and_pgvector_ready() -> None:
    """Health endpoint returns 200 and ok status when DB and pgvector are up."""
    def override_get_db():
        yield _HealthySession()

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        response = client.get("/api/v1/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"
    assert payload["pgvector_enabled"] is True
    assert payload["embedding_dimensions"] == 1536


def test_health_degraded_when_db_unreachable() -> None:
    """Health endpoint returns 503 degraded status when DB connection fails."""
    def override_get_db():
        yield _BrokenSession()

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        response = client.get("/api/v1/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == "disconnected"
    assert payload["pgvector_enabled"] is False


def test_cors_origins_parses_comma_separated_string() -> None:
    """Settings parses comma-separated CORS_ORIGINS strings cleanly."""
    parsed = Settings(cors_origins="http://localhost:5173, http://localhost:3000")
    assert parsed.cors_origins == ["http://localhost:5173", "http://localhost:3000"]
