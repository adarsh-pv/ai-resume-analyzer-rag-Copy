"""Tests for Phase 2 Alembic migrations, storage cleanup, cache isolation, and model tracking."""

from datetime import datetime, timezone
import os
from pathlib import Path
import stat
import uuid

from alembic.config import Config as AlembicConfig
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, text

from app.api.v1.resumes import get_resume_analyzer_service
from app.core.config import Settings, get_settings
from app.core.security import get_current_user
from app.db.base import Base
from app.db.init_db import init_db, validate_embedding_dimension, verify_db_ready
from app.db.session import get_db
from app.main import app
from app.models.analysis import ResumeAnalysis
from app.models.document import Document
from app.models.enums import DocumentStatus, DocumentType
from app.models.user import User
from app.schemas.analysis import (
    ATSReview,
    LLMResumeEvaluation,
    ResumeOverview,
    RubricBreakdown,
    RubricCriterion,
    SkillCategory,
    SkillsAnalysis,
    StrengthItem,
)
from app.services.analyzer import ResumeAnalyzerService
from app.services.ingestion import IngestionError, IngestionService, delete_stored_file
from app.services.mock_ai import MOCK_EMBEDDING_MODEL_NAME, MockEmbeddingClient
from app.services.rag_chat import ChatDocumentNotReadyError, RagChatService, RetrievedChunk


def test_alembic_migration_chain_has_expected_head() -> None:
    """Alembic script directory resolves cleanly from 0001 to 0002 head."""
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    script = ScriptDirectory.from_config(cfg)
    heads = script.get_heads()
    assert heads == ["0002_phase2_storage_tracking"]
    revisions = [rev.revision for rev in script.walk_revisions()]
    assert revisions == ["0002_phase2_storage_tracking", "0001_initial_schema"]


def test_models_include_phase2_tracking_columns_and_indexes() -> None:
    """ORM metadata includes embedding tracking, mock analysis flag, and composite indexes."""
    docs_table = Base.metadata.tables["documents"]
    assert {"embedding_model", "embedding_dimensions", "is_mock_embedded"}.issubset(
        set(docs_table.c.keys())
    )
    assert "ix_documents_owner_created" in {idx.name for idx in docs_table.indexes}

    analyses_table = Base.metadata.tables["resume_analyses"]
    assert "is_mock" in analyses_table.c.keys()
    assert "ix_resume_analyses_doc_jd_mock_created" in {
        idx.name for idx in analyses_table.indexes
    }

    sessions_table = Base.metadata.tables["chat_sessions"]
    assert "ix_chat_sessions_doc_owner_updated" in {
        idx.name for idx in sessions_table.indexes
    }


def test_production_init_db_never_runs_create_all_and_verifies_migrations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In production, init_db delegates to verify_db_ready and never executes create_all."""
    sqlite_engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    prod_settings = Settings(
        upload_dir=tmp_path,
        app_env="production",
        mock_ai=False,
        jwt_secret_key="a-very-strong-random-production-jwt-secret-key-999",
        database_url="postgresql+psycopg://appuser:strongpass@db.internal:5432/prod_db",
        cors_origins=["https://app.example.com"],
        openai_api_key="sk-live-configured-key-placeholder",
    )

    create_all_called = False

    def _forbidden_create_all(*_args: object, **_kwargs: object) -> None:
        nonlocal create_all_called
        create_all_called = True

    monkeypatch.setattr(Base.metadata, "create_all", _forbidden_create_all)

    # Simulate missing pgvector extension on sqlite via connection execute
    with pytest.raises(Exception):
        init_db(db_engine=sqlite_engine, settings=prod_settings)

    assert create_all_called is False


def test_verify_db_ready_and_dimension_validation_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_db_ready rejects missing pgvector, missing tables, and mismatched dimensions."""
    class _FakeConn:
        def __init__(self, scalar_val: object) -> None:
            self._scalar_val = scalar_val

        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, stmt: object) -> "_FakeScalar":
            if "pg_extension" in str(stmt):
                return _FakeScalar(self._scalar_val)
            return _FakeScalar(1)

    class _FakeScalar:
        def __init__(self, val: object) -> None:
            self._val = val

        def scalar_one(self) -> object:
            return self._val

        def scalar_one_or_none(self) -> object:
            return self._val

    class _FakeEngine:
        def __init__(self, ext_present: bool) -> None:
            self._ext_present = ext_present

        def connect(self) -> _FakeConn:
            return _FakeConn(self._ext_present)

    prod_settings = Settings(
        upload_dir=tmp_path,
        app_env="production",
        mock_ai=False,
        jwt_secret_key="a-very-strong-random-production-jwt-secret-key-999",
        database_url="postgresql+psycopg://appuser:strongpass@db.internal:5432/prod_db",
        cors_origins=["https://app.example.com"],
        openai_api_key="sk-live-configured-key-placeholder",
    )

    with pytest.raises(RuntimeError, match="pgvector extension"):
        verify_db_ready(db_engine=_FakeEngine(ext_present=False), settings=prod_settings)  # type: ignore[arg-type]

    class _FakeInspector:
        def __init__(self, tables: list[str]) -> None:
            self._tables = tables

        def get_table_names(self) -> list[str]:
            return self._tables

    import app.db.init_db as init_db_mod

    monkeypatch.setattr(init_db_mod, "inspect", lambda _eng: _FakeInspector(["users"]))
    with pytest.raises(RuntimeError, match="missing tables"):
        verify_db_ready(db_engine=_FakeEngine(ext_present=True), settings=prod_settings)  # type: ignore[arg-type]

    # Dimension mismatch test
    class _MismatchConn(_FakeConn):
        def execute(self, stmt: object) -> _FakeScalar:
            if "atttypmod" in str(stmt):
                return _FakeScalar(768)
            return _FakeScalar(1)

    class _MismatchEngine:
        def connect(self) -> _MismatchConn:
            return _MismatchConn(True)

    with pytest.raises(RuntimeError, match="Embedding dimension mismatch"):
        validate_embedding_dimension(_MismatchEngine(), expected_dimensions=1536)  # type: ignore[arg-type]


def test_ingestion_sets_restrictive_permissions_tracks_model_and_cleans_up_on_commit_failure(
    tmp_path: Path,
) -> None:
    """Ingestion applies 0700/0600 permissions, records embedding version, and unlinks on DB failure."""
    class _FailingCommitDB:
        def __init__(self) -> None:
            self.rolled_back = False

        def add(self, _obj: object) -> None:
            return None

        def commit(self) -> None:
            raise RuntimeError("db write failed")

        def rollback(self) -> None:
            self.rolled_back = True

    upload_dir = tmp_path / "uploads"
    settings = Settings(upload_dir=upload_dir, min_extracted_chars=10, mock_ai=True)
    failing_db = _FailingCommitDB()
    service = IngestionService(
        db=failing_db,  # type: ignore[arg-type]
        settings=settings,
        embedding_client=MockEmbeddingClient(dimensions=1536),
        is_mock=True,
    )

    with pytest.raises(IngestionError) as exc_info:
        service.ingest_bytes(
            filename="resume.txt",
            content_type="text/plain",
            data=b"Python FastAPI PostgreSQL pgvector engineer.",
            document_type=DocumentType.RESUME,
            owner_id="user-1",
        )
    assert exc_info.value.error_code == "document_persistence_error"
    assert failing_db.rolled_back is True
    assert list(upload_dir.iterdir()) == []

    # Happy path permission + tracking verification
    from tests.test_ingestion import FakeSession

    ok_db = FakeSession()
    ok_service = IngestionService(
        db=ok_db,  # type: ignore[arg-type]
        settings=settings,
        embedding_client=MockEmbeddingClient(dimensions=1536),
        is_mock=True,
    )
    doc, _ = ok_service.ingest_bytes(
        filename="resume.txt",
        content_type="text/plain",
        data=b"Python FastAPI PostgreSQL pgvector engineer.",
        document_type=DocumentType.RESUME,
        owner_id="user-1",
    )
    assert doc.embedding_model == MOCK_EMBEDDING_MODEL_NAME
    assert doc.embedding_dimensions == 1536
    assert doc.is_mock_embedded is True

    if os.name == "posix":
        dir_mode = stat.S_IMODE(upload_dir.stat().st_mode)
        file_mode = stat.S_IMODE(Path(doc.storage_path).stat().st_mode)
        assert dir_mode == 0o700
        assert file_mode == 0o600


def test_delete_stored_file_blocks_paths_outside_upload_dir(tmp_path: Path) -> None:
    """delete_stored_file refuses to unlink files outside the configured upload_dir."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside = tmp_path / "important_secret.txt"
    outside.write_text("keep me")

    assert delete_stored_file(str(outside), upload_dir=upload_dir) is False
    assert outside.exists() is True


def test_mock_analysis_cache_is_never_reused_for_real_ai(tmp_path: Path) -> None:
    """Mock analyses (is_mock=True) must not satisfy real AI requests or GET /analysis in real mode."""
    now = datetime.now(timezone.utc)
    user = User(
        id=uuid.uuid4(),
        email="owner@example.com",
        hashed_password="h",
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    resume = Document(
        id=uuid.uuid4(),
        owner_id=str(user.id),
        document_type=DocumentType.RESUME,
        filename="resume.txt",
        content_type="text/plain",
        file_size_bytes=200,
        file_hash="h",
        storage_path="/tmp/r.txt",
        raw_text="Python FastAPI PostgreSQL engineer with 4 years experience.",
        page_count=1,
        status=DocumentStatus.READY,
        created_at=now,
        updated_at=now,
    )

    class _FilterAwareAnalysisDB:
        def __init__(self) -> None:
            self.analyses: list[ResumeAnalysis] = []

        def get(self, model: type[object], key: uuid.UUID) -> object | None:
            if model is Document and key == resume.id:
                return resume
            return None

        def add(self, obj: object) -> None:
            if isinstance(obj, ResumeAnalysis):
                obj.id = obj.id or uuid.uuid4()
                obj.created_at = obj.created_at or now
                obj.updated_at = obj.updated_at or now
                self.analyses.append(obj)

        def commit(self) -> None:
            return None

        def refresh(self, _obj: object) -> None:
            return None

        def scalar(self, stmt: object) -> ResumeAnalysis | None:
            sql = str(stmt)
            params = stmt.compile().params  # type: ignore[attr-defined]
            is_mock_param = next(
                (v for k, v in params.items() if "is_mock" in k),
                None,
            )
            # SQLAlchemy compiles .is_(False) as literal "is_mock IS false"
            if "is_mock IS false" in sql:
                is_mock_expected: bool | None = False
            elif "is_mock IS true" in sql:
                is_mock_expected = True
            else:
                is_mock_expected = is_mock_param

            matches = [
                a
                for a in reversed(self.analyses)
                if (is_mock_expected is None or a.is_mock == is_mock_expected)
            ]
            return matches[0] if matches else None

    def _eval(summary_prefix: str) -> LLMResumeEvaluation:
        return LLMResumeEvaluation(
            rubric_breakdown=RubricBreakdown(
                clarity=RubricCriterion(score=15, explanation="ok"),
                structure=RubricCriterion(score=15, explanation="ok"),
                technical_relevance=RubricCriterion(score=15, explanation="ok"),
                measurable_achievements=RubricCriterion(score=15, explanation="ok"),
                completeness=RubricCriterion(score=15, explanation="ok"),
            ),
            experience_years=4.0,
            overview=ResumeOverview(
                summary=f"{summary_prefix} summary",
                skills_summary="Python",
            ),
            skills_analysis=SkillsAnalysis(
                categories=[SkillCategory(category="Languages", skills=["Python"])]
            ),
            strengths=[StrengthItem(title="Strong", detail="Good")],
            improvement_suggestions=[],
            ats_review=ATSReview(readability_notes="Readable"),
        )

    class _StubEvaluator:
        def __init__(self, model_name: str, prefix: str) -> None:
            self.model_name = model_name
            self.prefix = prefix
            self.calls = 0

        def evaluate(self, **_kwargs: object) -> LLMResumeEvaluation:
            self.calls += 1
            return _eval(self.prefix)

    db = _FilterAwareAnalysisDB()
    mock_eval = _StubEvaluator("mock-ai-resume-evaluator", "[MOCK_AI]")
    real_eval = _StubEvaluator("gpt-4o-mini", "Real")

    mock_service = ResumeAnalyzerService(
        db=db,  # type: ignore[arg-type]
        settings=Settings(upload_dir=tmp_path, mock_ai=True),
        evaluator_client=mock_eval,  # type: ignore[arg-type]
        is_mock=True,
    )
    mock_analysis, mock_cached = mock_service.analyze_resume(
        document_id=resume.id,
        owner_id=str(user.id),
    )
    assert mock_cached is False
    assert mock_analysis.is_mock is True

    # In real mode, GET /analysis must return 404 rather than leaking cached mock analysis
    real_settings = Settings(upload_dir=tmp_path, mock_ai=False)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_settings] = lambda: real_settings
    app.dependency_overrides[get_current_user] = lambda: user
    try:
        client = TestClient(app)
        assert client.get(f"/api/v1/resumes/{resume.id}/analysis").status_code == 404
        assert (
            client.get(f"/api/v1/resumes/{resume.id}/analysis?include_mock=true").status_code
            == 200
        )
    finally:
        app.dependency_overrides.clear()

    # Running real analyzer ignores the cached mock entry and runs real_eval
    real_service = ResumeAnalyzerService(
        db=db,  # type: ignore[arg-type]
        settings=real_settings,
        evaluator_client=real_eval,  # type: ignore[arg-type]
        is_mock=False,
    )
    real_analysis, real_cached = real_service.analyze_resume(
        document_id=resume.id,
        owner_id=str(user.id),
    )
    assert real_cached is False
    assert real_analysis.is_mock is False
    assert real_analysis.model_name == "gpt-4o-mini"
    assert real_eval.calls == 1


def test_rag_chat_blocks_embedding_mode_or_model_mismatch(tmp_path: Path) -> None:
    """RagChatService rejects documents indexed with mock vectors or another embedding model."""
    now = datetime.now(timezone.utc)
    mock_doc = Document(
        id=uuid.uuid4(),
        owner_id="u1",
        document_type=DocumentType.TECHNICAL_PDF,
        filename="mock.pdf",
        content_type="application/pdf",
        file_size_bytes=100,
        file_hash="h1",
        storage_path="/tmp/m.pdf",
        raw_text="Sample text",
        embedding_model=MOCK_EMBEDDING_MODEL_NAME,
        embedding_dimensions=1536,
        is_mock_embedded=True,
        status=DocumentStatus.READY,
        created_at=now,
        updated_at=now,
    )
    other_model_doc = Document(
        id=uuid.uuid4(),
        owner_id="u1",
        document_type=DocumentType.TECHNICAL_PDF,
        filename="large.pdf",
        content_type="application/pdf",
        file_size_bytes=100,
        file_hash="h2",
        storage_path="/tmp/l.pdf",
        raw_text="Sample text",
        embedding_model="text-embedding-3-large",
        embedding_dimensions=1536,
        is_mock_embedded=False,
        status=DocumentStatus.READY,
        created_at=now,
        updated_at=now,
    )

    class _DocDB:
        def get(self, model: type[object], key: uuid.UUID) -> object | None:
            if model is Document:
                if key == mock_doc.id:
                    return mock_doc
                if key == other_model_doc.id:
                    return other_model_doc
            return None

    class _UnusedEmbedder:
        def embed_documents(self, _texts: list[str]) -> list[list[float]]:
            raise AssertionError("Should fail before embedding query")

    class _UnusedRetriever:
        def retrieve(self, **_kwargs: object) -> list[RetrievedChunk]:
            return []

    class _UnusedResponder:
        def generate_answer(self, **_kwargs: object) -> str:
            return ""

    real_service = RagChatService(
        db=_DocDB(),  # type: ignore[arg-type]
        settings=Settings(upload_dir=tmp_path, mock_ai=False),
        embedding_client=_UnusedEmbedder(),
        retriever=_UnusedRetriever(),
        responder_client=_UnusedResponder(),  # type: ignore[arg-type]
        is_mock=False,
    )

    with pytest.raises(ChatDocumentNotReadyError) as mock_err:
        real_service.ask_document(document_id=mock_doc.id, question="Summary?")
    assert mock_err.value.error_code == "embedding_model_mismatch"

    with pytest.raises(ChatDocumentNotReadyError) as model_err:
        real_service.ask_document(document_id=other_model_doc.id, question="Summary?")
    assert model_err.value.error_code == "embedding_model_mismatch"
