"""Tests for Phase 1 authentication, authorization, streaming limits, rate limits, and hardening."""

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
from pathlib import Path
import time
import uuid

from fastapi import APIRouter, UploadFile
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
from sqlalchemy.exc import IntegrityError, OperationalError

from app.api.v1.documents import read_upload_with_limit
from app.core.config import Settings, get_settings
from app.core.rate_limit import RateLimiter, default_rate_limiter
from app.core.security import (
    AuthTokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.db.session import get_db
from app.main import app, create_app
from app.models.analysis import ResumeAnalysis
from app.models.chat import ChatMessage, ChatSession
from app.models.document import Document
from app.models.enums import DocumentStatus, DocumentType
from app.models.user import User
from app.services.ingestion import FileTooLargeError


class _InMemorySecurityDB:
    """In-memory SQLAlchemy Session stand-in supporting User, Document, Analysis, and Chat."""

    def __init__(self) -> None:
        self.users: dict[uuid.UUID, User] = {}
        self.docs: dict[uuid.UUID, Document] = {}
        self.analyses: dict[uuid.UUID, ResumeAnalysis] = {}
        self.sessions: dict[uuid.UUID, ChatSession] = {}
        self.messages: list[ChatMessage] = []

    def get(self, model: type[object], key: uuid.UUID) -> object | None:
        if model is User:
            return self.users.get(key)
        if model is Document:
            return self.docs.get(key)
        if model is ChatSession:
            return self.sessions.get(key)
        return None

    def add(self, obj: object) -> None:
        now = datetime.now(timezone.utc)
        if isinstance(obj, User):
            if obj.id is None:
                obj.id = uuid.uuid4()
            if obj.created_at is None:
                obj.created_at = now
            if obj.updated_at is None:
                obj.updated_at = now
            self.users[obj.id] = obj
        elif isinstance(obj, Document):
            if obj.id is None:
                obj.id = uuid.uuid4()
            if obj.created_at is None:
                obj.created_at = now
            if obj.updated_at is None:
                obj.updated_at = now
            self.docs[obj.id] = obj
        elif isinstance(obj, ChatSession):
            if obj.id is None:
                obj.id = uuid.uuid4()
            if obj.created_at is None:
                obj.created_at = now
            if obj.updated_at is None:
                obj.updated_at = now
            self.sessions[obj.id] = obj

    def commit(self) -> None:
        return None

    def refresh(self, _obj: object) -> None:
        return None

    def delete(self, obj: object) -> None:
        if isinstance(obj, Document):
            self.docs.pop(obj.id, None)
        elif isinstance(obj, ChatSession):
            self.sessions.pop(obj.id, None)

    def scalar(self, statement: object) -> object | None:
        sql = str(statement)
        params = statement.compile().params  # type: ignore[attr-defined]
        if "FROM users" in sql:
            email = next((v for k, v in params.items() if "email" in k), None)
            return next((u for u in self.users.values() if u.email == email), None)
        if "count(" in sql.lower() and "FROM documents" in sql:
            owner_id = next((v for k, v in params.items() if "owner_id" in k), None)
            return sum(1 for d in self.docs.values() if d.owner_id == owner_id)
        return None

    def scalars(self, statement: object) -> "_ListResult":
        sql = str(statement)
        params = statement.compile().params  # type: ignore[attr-defined]
        if "FROM documents" in sql:
            owner_id = next((v for k, v in params.items() if "owner_id" in k), None)
            return _ListResult([d for d in self.docs.values() if d.owner_id == owner_id])
        return _ListResult([])

    def execute(self, _statement: object) -> "_ListResult":
        return _ListResult([])


class _ListResult:
    def __init__(self, items: list[object]) -> None:
        self._items = items

    def all(self) -> list[object]:
        return self._items


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    params: dict[str, object] = {
        "upload_dir": tmp_path,
        "app_env": "test",
        "mock_ai": True,
        "jwt_secret_key": "test-jwt-secret-with-at-least-32-characters-001",
        "rate_limit_enabled": True,
        "rate_limit_auth_requests": 10,
        "rate_limit_upload_requests": 10,
        "rate_limit_ai_requests": 20,
    }
    params.update(overrides)
    return Settings(**params)  # type: ignore[arg-type]


def test_password_hashing_and_jwt_validation(tmp_path: Path) -> None:
    """Scrypt hashing and HS256 JWT validation reject bad/tampered/expired tokens."""
    hashed = hash_password("StrongPass123!")
    assert hashed.startswith("scrypt$")
    assert verify_password("StrongPass123!", hashed) is True
    assert verify_password("WrongPass!", hashed) is False

    settings = _make_settings(tmp_path)
    uid = uuid.uuid4()
    token, ttl = create_access_token(user_id=uid, email="a@example.com", settings=settings)
    assert ttl == 3600

    claims = decode_access_token(token, settings)
    assert claims.user_id == uid
    assert claims.email == "a@example.com"

    # Tampered signature rejected
    header, payload, _sig = token.split(".")
    with pytest.raises(AuthTokenError):
        decode_access_token(f"{header}.{payload}.invalid", settings)

    # Malformed / whitespace / invalid base64 / wrong alg / bool exp / invalid claims
    def _sign(hdr: dict[str, object], body: dict[str, object]) -> str:
        enc = lambda obj: base64.urlsafe_b64encode(json.dumps(obj, separators=(",", ":")).encode("utf-8")).rstrip(b"=").decode("ascii")
        signing_input = f"{enc(hdr)}.{enc(body)}"
        sig = hmac.new(settings.jwt_secret_key.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
        sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")
        return f"{signing_input}.{sig_b64}"

    for bad_token in [
        "",
        "not.a.valid token",
        "only-two.parts",
        "!!!.@@@.###",
        _sign({"alg": "none", "typ": "JWT"}, {"sub": str(uid), "email": "a@example.com", "type": "access", "exp": int(time.time()) + 60}),
        _sign({"alg": "HS256", "typ": "REFRESH"}, {"sub": str(uid), "email": "a@example.com", "type": "access", "exp": int(time.time()) + 60}),
        _sign({"alg": "HS256", "typ": "JWT"}, {"sub": str(uid), "email": "a@example.com", "type": "refresh", "exp": int(time.time()) + 60}),
        _sign({"alg": "HS256", "typ": "JWT"}, {"sub": str(uid), "email": "a@example.com", "type": "access", "exp": True}),
        _sign({"alg": "HS256", "typ": "JWT"}, {"sub": str(uid), "email": "   ", "type": "access", "exp": int(time.time()) + 60}),
        _sign({"alg": "HS256", "typ": "JWT"}, {"sub": "not-a-uuid", "email": "a@example.com", "type": "access", "exp": int(time.time()) + 60}),
    ]:
        with pytest.raises(AuthTokenError):
            decode_access_token(bad_token, settings)

    # Expired token rejected
    expired_settings = _make_settings(tmp_path, jwt_expire_minutes=1)
    old_token, _ = create_access_token(user_id=uid, email="a@example.com", settings=expired_settings)
    # Force check against a token whose exp is in the past via monkeypatched time
    orig_time = time.time
    try:
        time.time = lambda: orig_time() + 120  # type: ignore[assignment]
        with pytest.raises(AuthTokenError):
            decode_access_token(old_token, expired_settings)
    finally:
        time.time = orig_time


def test_auth_register_login_me_flow(tmp_path: Path) -> None:
    """Auth routes support register, duplicate 409, login, /me, and 401/403 checks."""
    default_rate_limiter.reset()
    db = _InMemorySecurityDB()
    settings = _make_settings(tmp_path)

    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)

        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "Alice@Example.com", "password": "Password123!", "full_name": "Alice"},
        )
        assert reg.status_code == 201
        token = reg.json()["access_token"]
        assert reg.json()["user"]["email"] == "alice@example.com"

        dup = client.post(
            "/api/v1/auth/register",
            json={"email": "alice@example.com", "password": "Password123!"},
        )
        assert dup.status_code == 409
        assert dup.json()["detail"]["error_code"] == "email_already_registered"

        bad_login = client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "wrong"},
        )
        assert bad_login.status_code == 401

        ok_login = client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "Password123!"},
        )
        assert ok_login.status_code == 200
        assert ok_login.json()["user"]["email"] == "alice@example.com"

        me_unauth = client.get("/api/v1/auth/me")
        assert me_unauth.status_code == 401

        me_ok = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_ok.status_code == 200
        assert me_ok.json()["email"] == "alice@example.com"
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()


def test_protected_endpoints_require_authentication_and_enforce_ownership(tmp_path: Path) -> None:
    """Unauthenticated callers get 401 and users cannot access another user's resources."""
    default_rate_limiter.reset()
    db = _InMemorySecurityDB()
    settings = _make_settings(tmp_path)

    now = datetime.now(timezone.utc)
    user_a = User(
        id=uuid.uuid4(),
        email="user_a@example.com",
        hashed_password=hash_password("Password123!"),
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    user_b = User(
        id=uuid.uuid4(),
        email="user_b@example.com",
        hashed_password=hash_password("Password123!"),
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    db.add(user_a)
    db.add(user_b)

    doc_b_resume = Document(
        id=uuid.uuid4(),
        owner_id=str(user_b.id),
        document_type=DocumentType.RESUME,
        filename="user_b_resume.txt",
        content_type="text/plain",
        file_size_bytes=200,
        file_hash="hashb",
        storage_path="/tmp/b.txt",
        raw_text="User B private resume text with Python FastAPI.",
        page_count=1,
        status=DocumentStatus.READY,
        created_at=now,
        updated_at=now,
    )
    doc_b_jd = Document(
        id=uuid.uuid4(),
        owner_id=str(user_b.id),
        document_type=DocumentType.JOB_DESCRIPTION,
        filename="user_b_jd.txt",
        content_type="text/plain",
        file_size_bytes=120,
        file_hash="hashjd",
        storage_path="/tmp/bjd.txt",
        raw_text="Private job description.",
        page_count=1,
        status=DocumentStatus.READY,
        created_at=now,
        updated_at=now,
    )
    doc_a_resume = Document(
        id=uuid.uuid4(),
        owner_id=str(user_a.id),
        document_type=DocumentType.RESUME,
        filename="user_a_resume.txt",
        content_type="text/plain",
        file_size_bytes=180,
        file_hash="hasha",
        storage_path="/tmp/a.txt",
        raw_text="User A resume text with Python FastAPI PostgreSQL.",
        page_count=1,
        status=DocumentStatus.READY,
        created_at=now,
        updated_at=now,
    )
    session_b = ChatSession(
        id=uuid.uuid4(),
        owner_id=str(user_b.id),
        document_id=doc_b_resume.id,
        title="Private chat",
        created_at=now,
        updated_at=now,
    )
    db.add(doc_b_resume)
    db.add(doc_b_jd)
    db.add(doc_a_resume)
    db.add(session_b)

    token_a, _ = create_access_token(user_id=user_a.id, email=user_a.email, settings=settings)
    headers_a = {"Authorization": f"Bearer {token_a}"}

    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)

        # Unauthenticated requests fail with 401
        assert client.get("/api/v1/documents").status_code == 401
        assert client.get(f"/api/v1/documents/{doc_b_resume.id}").status_code == 401
        assert client.post(f"/api/v1/resumes/{doc_b_resume.id}/analyze").status_code == 401
        assert client.post(
            f"/api/v1/documents/{doc_b_resume.id}/chat",
            json={"question": "What skills?"},
        ).status_code == 401
        assert client.get(f"/api/v1/chat/sessions/{session_b.id}").status_code == 401

        # User A's document listing excludes User B's documents
        list_a = client.get("/api/v1/documents", headers=headers_a)
        assert list_a.status_code == 200
        assert [item["id"] for item in list_a.json()["items"]] == [str(doc_a_resume.id)]

        # User A cannot read or delete User B's document
        assert client.get(f"/api/v1/documents/{doc_b_resume.id}", headers=headers_a).status_code == 404
        assert client.delete(f"/api/v1/documents/{doc_b_resume.id}", headers=headers_a).status_code == 404

        # User A cannot analyze User B's resume or pass User B's JD against User A's resume
        assert client.post(f"/api/v1/resumes/{doc_b_resume.id}/analyze", headers=headers_a).status_code == 404
        assert client.get(f"/api/v1/resumes/{doc_b_resume.id}/analysis", headers=headers_a).status_code == 404
        assert (
            client.post(
                f"/api/v1/resumes/{doc_a_resume.id}/analyze",
                json={"job_description_id": str(doc_b_jd.id)},
                headers=headers_a,
            ).status_code
            == 404
        )

        # User A cannot chat with User B's document or access User B's chat session
        assert (
            client.post(
                f"/api/v1/documents/{doc_b_resume.id}/chat",
                json={"question": "Private info?"},
                headers=headers_a,
            ).status_code
            == 404
        )
        assert client.get(f"/api/v1/documents/{doc_b_resume.id}/chat/sessions", headers=headers_a).status_code == 404
        assert client.get(f"/api/v1/chat/sessions/{session_b.id}", headers=headers_a).status_code == 404
        assert client.delete(f"/api/v1/chat/sessions/{session_b.id}", headers=headers_a).status_code == 404
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()


@pytest.mark.anyio
async def test_read_upload_with_limit_aborts_early_without_buffering_oversized_file() -> None:
    """Streaming upload helper raises FileTooLargeError as soon as byte limit is crossed."""
    upload = UploadFile(filename="big.txt", file=io.BytesIO(b"a" * 3000))
    with pytest.raises(FileTooLargeError):
        await read_upload_with_limit(upload, max_bytes=1024, chunk_size=256)

    ok_upload = UploadFile(filename="ok.txt", file=io.BytesIO(b"hello world"))
    data = await read_upload_with_limit(ok_upload, max_bytes=1024, chunk_size=4)
    assert data == b"hello world"


def test_rate_limiter_enforces_quota_and_returns_429(tmp_path: Path) -> None:
    """Rate limiter enforces sliding-window limits and auth routes return 429 + Retry-After."""
    limiter = RateLimiter()
    assert limiter.check(key="k1", max_requests=2, window_seconds=60)[0] is True
    assert limiter.check(key="k1", max_requests=2, window_seconds=60)[0] is True
    allowed, retry_after = limiter.check(key="k1", max_requests=2, window_seconds=60)
    assert allowed is False
    assert retry_after >= 1

    default_rate_limiter.reset()
    db = _InMemorySecurityDB()
    settings = _make_settings(tmp_path, rate_limit_auth_requests=2)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        for _ in range(2):
            resp = client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@example.com", "password": "wrong"},
            )
            assert resp.status_code == 401

        limited = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
        )
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
        assert limited.json()["detail"]["error_code"] == "rate_limit_exceeded"
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()


def test_production_settings_validation_and_docs_disabled(tmp_path: Path) -> None:
    """Production rejects insecure defaults and disables Swagger/OpenAPI docs."""
    base_prod = {
        "upload_dir": tmp_path,
        "app_env": "production",
        "mock_ai": False,
        "jwt_secret_key": "a-very-strong-random-production-jwt-secret-key-999",
        "database_url": "postgresql+psycopg://appuser:strongpass@db.internal:5432/prod_db",
        "cors_origins": ["https://app.example.com"],
        "openai_api_key": "sk-live-configured-key-placeholder",
    }

    prod_settings = Settings(**base_prod)
    assert prod_settings.docs_enabled is False

    prod_app = create_app(prod_settings)
    client = TestClient(prod_app)
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404

    with pytest.raises(ValidationError):
        Settings(**{**base_prod, "jwt_secret_key": "short"})

    with pytest.raises(ValidationError):
        Settings(**{**base_prod, "jwt_secret_key": "a" * 40})

    with pytest.raises(ValidationError):
        Settings(**{**base_prod, "jwt_algorithm": "none"})

    with pytest.raises(ValidationError):
        Settings(**{**base_prod, "database_url": "postgresql+psycopg://postgres:postgres@localhost:5433/db"})

    with pytest.raises(ValidationError):
        Settings(**{**base_prod, "database_url": "sqlite:///./prod.db"})

    with pytest.raises(ValidationError):
        Settings(**{**base_prod, "cors_origins": ["*"]})

    with pytest.raises(ValidationError):
        Settings(**{**base_prod, "openai_api_key": ""})


def test_global_exception_handlers_sanitize_db_and_internal_errors(tmp_path: Path) -> None:
    """Unhandled SQLAlchemyError returns 503 and unhandled Exception returns 500 without tracebacks."""
    test_app = create_app(_make_settings(tmp_path))
    test_router = APIRouter()

    @test_router.get("/boom-db")
    def boom_db() -> None:
        raise OperationalError("SELECT secret_table", {}, Exception("db password leak"))

    @test_router.get("/boom-unhandled")
    def boom_unhandled() -> None:
        raise RuntimeError("sensitive internal stack detail")

    test_app.include_router(test_router)
    client = TestClient(test_app, raise_server_exceptions=False)

    db_resp = client.get("/boom-db")
    assert db_resp.status_code == 503
    assert db_resp.json()["detail"]["error_code"] == "database_error"
    assert "secret_table" not in db_resp.text
    assert "db password leak" not in db_resp.text

    err_resp = client.get("/boom-unhandled")
    assert err_resp.status_code == 500
    assert err_resp.json()["detail"]["error_code"] == "internal_server_error"
    assert "sensitive internal stack detail" not in err_resp.text


def test_register_handles_duplicate_email_integrity_error_race(tmp_path: Path) -> None:
    """Concurrent duplicate registration IntegrityError returns clean HTTP 409 without leaking SQL."""
    default_rate_limiter.reset()

    class _RacingDB(_InMemorySecurityDB):
        def __init__(self) -> None:
            super().__init__()
            self.rolled_back = False

        def commit(self) -> None:
            raise IntegrityError(
                "INSERT INTO users ...",
                {},
                Exception('duplicate key value violates unique constraint "ix_users_email"'),
            )

        def rollback(self) -> None:
            self.rolled_back = True

    db = _RacingDB()
    settings = _make_settings(tmp_path)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/auth/register",
            json={"email": "race@example.com", "password": "Password123!"},
        )
        assert resp.status_code == 409
        assert resp.json()["detail"]["error_code"] == "email_already_registered"
        assert "ix_users_email" not in resp.text
        assert db.rolled_back is True
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()


def test_rate_limiter_ignores_spoofed_forwarded_for_unless_trusted(tmp_path: Path) -> None:
    """Spoofed X-Forwarded-For cannot bypass IP limits unless trust_proxy_headers=True."""
    default_rate_limiter.reset()
    db = _InMemorySecurityDB()
    untrusted_settings = _make_settings(
        tmp_path,
        rate_limit_auth_requests=2,
        trust_proxy_headers=False,
    )
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_settings] = lambda: untrusted_settings
    try:
        client = TestClient(app)
        assert client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
            headers={"X-Forwarded-For": "10.0.0.1"},
        ).status_code == 401
        assert client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
            headers={"X-Forwarded-For": "10.0.0.2"},
        ).status_code == 401
        # Third request with a new spoofed header still hits the same client bucket
        blocked = client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
            headers={"X-Forwarded-For": "10.0.0.3"},
        )
        assert blocked.status_code == 429
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()

    trusted_settings = _make_settings(
        tmp_path,
        rate_limit_auth_requests=1,
        trust_proxy_headers=True,
    )
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_settings] = lambda: trusted_settings
    try:
        client = TestClient(app)
        assert client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
            headers={"X-Forwarded-For": "203.0.113.10"},
        ).status_code == 401
        assert client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
            headers={"X-Forwarded-For": "203.0.113.11"},
        ).status_code == 401
        assert client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "wrong"},
            headers={"X-Forwarded-For": "203.0.113.10"},
        ).status_code == 429
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()


def test_startup_db_failure_fails_fast_in_production_and_warns_in_dev(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unreachable DB fails startup in production but skips gracefully in dev."""
    import app.main as main_module

    def _failing_init_db(**_kwargs: object) -> None:
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(main_module, "init_db", _failing_init_db)
    monkeypatch.setattr(main_module, "verify_db_ready", _failing_init_db)

    dev_app = create_app(_make_settings(tmp_path, app_env="development"))
    with TestClient(dev_app) as dev_client:
        assert dev_client is not None

    prod_app = create_app(
        Settings(
            upload_dir=tmp_path,
            app_env="production",
            mock_ai=False,
            jwt_secret_key="a-very-strong-random-production-jwt-secret-key-999",
            database_url="postgresql+psycopg://appuser:strongpass@db.internal:5432/prod_db",
            cors_origins=["https://app.example.com"],
            openai_api_key="sk-live-configured-key-placeholder",
        )
    )
    with pytest.raises(OperationalError):
        with TestClient(prod_app):
            pass


def test_production_mock_ai_opt_in_scenarios_and_health_status(tmp_path: Path) -> None:
    """Verify mock AI activation, OpenAI key gating, security invariants, and /health output."""
    base_prod = {
        "_env_file": None,
        "upload_dir": tmp_path,
        "app_env": "production",
        "jwt_secret_key": "a-very-strong-random-production-jwt-secret-key-999",
        "database_url": "postgresql+psycopg://appuser:strongpass@db.internal:5432/prod_db",
        "cors_origins": ["https://app.example.com"],
    }

    # 1. Development + mock enabled -> mock mode active (no OpenAI key required)
    dev_mock = Settings(
        _env_file=None,
        upload_dir=tmp_path,
        app_env="development",
        mock_ai=True,
        openai_api_key="",
    )
    assert dev_mock.is_mock_ai_active is True

    # 2. Production + mock enabled + opt-in enabled + empty OpenAI key -> allowed & active
    prod_mock = Settings(
        **base_prod,
        mock_ai=True,
        allow_mock_ai_in_production=True,
        openai_api_key="",
    )
    assert prod_mock.is_mock_ai_active is True
    assert prod_mock.docs_enabled is False

    # 3. Production + mock enabled + opt-in disabled -> rejected
    with pytest.raises(ValidationError):
        Settings(
            **base_prod,
            mock_ai=True,
            allow_mock_ai_in_production=False,
            openai_api_key="sk-live-configured-key-placeholder",
        )

    # 4. Staging / non-dev non-production + mock enabled -> rejected even with opt-in flag
    with pytest.raises(ValidationError):
        Settings(
            **{**base_prod, "app_env": "staging"},
            mock_ai=True,
            allow_mock_ai_in_production=True,
            openai_api_key="",
        )

    # 5. Production + mock disabled + valid OpenAI key -> allowed & mock inactive
    prod_real = Settings(
        **base_prod,
        mock_ai=False,
        allow_mock_ai_in_production=True,
        openai_api_key="sk-live-configured-key-placeholder",
    )
    assert prod_real.is_mock_ai_active is False

    # 6. Production + mock disabled + missing/placeholder OpenAI key -> rejected
    with pytest.raises(ValidationError):
        Settings(**base_prod, mock_ai=False, openai_api_key="")
    with pytest.raises(ValidationError):
        Settings(**base_prod, mock_ai=False, openai_api_key="your-openai-api-key-here")

    # Security invariants remain enforced when production mock opt-in is active
    with pytest.raises(ValidationError):
        Settings(
            **{**base_prod, "jwt_secret_key": "short"},
            mock_ai=True,
            allow_mock_ai_in_production=True,
        )
    with pytest.raises(ValidationError):
        Settings(
            **{**base_prod, "database_url": "postgresql+psycopg://postgres:postgres@db:5432/prod_db"},
            mock_ai=True,
            allow_mock_ai_in_production=True,
        )
    with pytest.raises(ValidationError):
        Settings(
            **{**base_prod, "cors_origins": ["*"]},
            mock_ai=True,
            allow_mock_ai_in_production=True,
        )

    # Health endpoint reports mock_ai=True in permitted production mock mode
    class _HealthyPgResult:
        def scalar_one(self) -> bool:
            return True

    class _HealthyPgSession:
        def execute(self, _stmt: object) -> _HealthyPgResult:
            return _HealthyPgResult()

    # API dependency factories wire mock clients cleanly without requiring an OpenAI key
    from app.api.v1.chat import get_rag_chat_service
    from app.api.v1.documents import get_ingestion_service
    from app.api.v1.resumes import get_resume_analyzer_service
    from app.services.mock_ai import (
        MockChatResponderClient,
        MockEmbeddingClient,
        MockResumeEvaluatorClient,
    )

    fake_db = _HealthyPgSession()
    ing_svc = get_ingestion_service(db=fake_db, settings=prod_mock)
    ana_svc = get_resume_analyzer_service(db=fake_db, settings=prod_mock)
    chat_svc = get_rag_chat_service(db=fake_db, settings=prod_mock)
    assert isinstance(ing_svc._embedding_client, MockEmbeddingClient)
    assert isinstance(ana_svc._evaluator_client, MockResumeEvaluatorClient)
    assert isinstance(chat_svc._embedding_client, MockEmbeddingClient)
    assert isinstance(chat_svc._responder_client, MockChatResponderClient)
    assert chat_svc._allow_auto_query_rewriter is False

    prod_app = create_app(prod_mock)
    prod_app.dependency_overrides[get_db] = lambda: _HealthyPgSession()
    prod_app.dependency_overrides[get_settings] = lambda: prod_mock
    try:
        client = TestClient(prod_app)
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["environment"] == "production"
        assert body["mock_ai"] is True
        assert body["pgvector_enabled"] is True
    finally:
        prod_app.dependency_overrides.clear()
