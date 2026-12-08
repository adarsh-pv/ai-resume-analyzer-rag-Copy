"""Real PostgreSQL + pgvector integration tests against an isolated test database.

These tests target an isolated `ai_resume_rag_test` database (never touching the
development `ai_resume_rag` database). If PostgreSQL is unreachable (e.g. offline
sandbox), the module skips cleanly.
"""

from collections.abc import Generator
import math
import os
from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.rate_limit import default_rate_limiter
from app.db.init_db import verify_db_ready
from app.db.session import get_db
from app.main import app
from app.models.chat import ChatMessage, ChatSession
from app.models.document import Document, DocumentChunk
from app.models.enums import DocumentStatus, DocumentType, MessageRole
from app.models.user import User
from app.services.rag_chat import PgVectorChunkRetriever

pytestmark = pytest.mark.integration


def _unit_vector(dim_index: int, *, weight: float = 1.0, secondary_idx: int | None = None, secondary_weight: float = 0.0, dimensions: int = 1536) -> list[float]:
    vec = [0.0] * dimensions
    vec[dim_index] = weight
    if secondary_idx is not None and secondary_weight != 0.0:
        vec[secondary_idx] = secondary_weight
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _resolve_test_db_url() -> str:
    base_url = make_url(get_settings().database_url)
    explicit = os.environ.get("TEST_DATABASE_URL")
    if explicit:
        explicit_url = make_url(explicit)
        if not explicit_url.database or explicit_url.database == base_url.database:
            raise RuntimeError(
                "Refusing to run integration tests: TEST_DATABASE_URL must point to an "
                f"isolated test database, not '{explicit_url.database or '<empty>'}'."
            )
        return explicit
    return base_url.set(database="ai_resume_rag_test").render_as_string(hide_password=False)


def _ensure_test_database(test_db_url: str) -> None:
    url = make_url(test_db_url)
    admin_url = url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT", pool_pre_ping=True)
    try:
        with admin_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": url.database},
            ).scalar_one_or_none()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    finally:
        admin_engine.dispose()


@pytest.fixture(scope="module")
def pg_engine() -> Generator[Engine, None, None]:
    test_db_url = _resolve_test_db_url()
    try:
        _ensure_test_database(test_db_url)
        engine = create_engine(test_db_url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError as exc:
        pytest.skip(f"PostgreSQL test instance not reachable ({exc.__class__.__name__})")

    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = AlembicConfig(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", test_db_url.replace("%", "%%"))
    command.upgrade(cfg, "head")

    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def pg_session(pg_engine: Engine) -> Generator[Session, None, None]:
    TestingSessionLocal = sessionmaker(
        bind=pg_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    truncate_sql = text(
        "TRUNCATE TABLE chat_messages, chat_sessions, resume_analyses, "
        "document_chunks, documents, users RESTART IDENTITY CASCADE"
    )
    with pg_engine.begin() as conn:
        conn.execute(truncate_sql)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        with pg_engine.begin() as conn:
            conn.execute(truncate_sql)


def test_live_alembic_migrations_and_verify_db_ready(pg_engine: Engine, tmp_path: Path) -> None:
    """Migrated test database passes verify_db_ready and has pgvector + HNSW index."""
    test_settings = Settings(
        upload_dir=tmp_path,
        app_env="test",
        mock_ai=False,
        jwt_secret_key="a-very-strong-random-production-jwt-secret-key-999",
        database_url=_resolve_test_db_url(),
        cors_origins=["https://app.example.com"],
        openai_api_key="sk-live-configured-key-placeholder",
    )
    verify_db_ready(db_engine=pg_engine, settings=test_settings)

    with pg_engine.connect() as conn:
        hnsw_exists = conn.execute(
            text(
                "SELECT EXISTS(SELECT 1 FROM pg_indexes WHERE indexname = 'ix_document_chunks_embedding_hnsw')"
            )
        ).scalar_one()
    assert hnsw_exists is True


def test_live_pgvector_cosine_retrieval_ranks_and_isolates_documents(pg_session: Session) -> None:
    """PgVectorChunkRetriever ranks by cosine similarity and isolates by document_id."""
    doc_a = Document(
        id=uuid.uuid4(),
        owner_id="user-1",
        document_type=DocumentType.TECHNICAL_PDF,
        filename="doc_a.pdf",
        content_type="application/pdf",
        file_size_bytes=512,
        file_hash="hash_a",
        storage_path="/tmp/doc_a.pdf",
        raw_text="Doc A",
        page_count=1,
        status=DocumentStatus.READY,
    )
    doc_b = Document(
        id=uuid.uuid4(),
        owner_id="user-1",
        document_type=DocumentType.TECHNICAL_PDF,
        filename="doc_b.pdf",
        content_type="application/pdf",
        file_size_bytes=512,
        file_hash="hash_b",
        storage_path="/tmp/doc_b.pdf",
        raw_text="Doc B",
        page_count=1,
        status=DocumentStatus.READY,
    )
    pg_session.add_all([doc_a, doc_b])
    pg_session.flush()

    query_vec = _unit_vector(0, weight=1.0)
    near_vec = _unit_vector(0, weight=0.95, secondary_idx=1, secondary_weight=0.3)
    far_vec = _unit_vector(0, weight=0.2, secondary_idx=2, secondary_weight=0.98)
    doc_b_exact = _unit_vector(0, weight=1.0)

    pg_session.add_all(
        [
            DocumentChunk(
                document_id=doc_a.id,
                chunk_index=0,
                page_number=1,
                chunk_metadata={"page": 1},
                content="Far chunk in Doc A",
                embedding=far_vec,
            ),
            DocumentChunk(
                document_id=doc_a.id,
                chunk_index=1,
                page_number=2,
                chunk_metadata={"page": 2},
                content="Closest chunk in Doc A",
                embedding=near_vec,
            ),
            DocumentChunk(
                document_id=doc_b.id,
                chunk_index=0,
                page_number=1,
                chunk_metadata={"page": 1},
                content="Exact match in Doc B (must not leak)",
                embedding=doc_b_exact,
            ),
        ]
    )
    pg_session.commit()

    retriever = PgVectorChunkRetriever(pg_session)
    results = retriever.retrieve(document_id=doc_a.id, query_vector=query_vec, top_k=5)
    assert len(results) == 2
    assert results[0].content == "Closest chunk in Doc A"
    assert results[1].content == "Far chunk in Doc A"
    assert results[0].similarity > results[1].similarity


def test_live_pgvector_hnsw_iterative_scan_recalls_target_behind_distractors(
    pg_session: Session,
) -> None:
    """HNSW filtered scan still returns all target chunks when >ef_search distractors are closer."""
    query_vec = _unit_vector(0, weight=1.0)
    distractor_vec = _unit_vector(0, weight=0.99, secondary_idx=1, secondary_weight=0.14)
    target_vec = _unit_vector(0, weight=0.5, secondary_idx=2, secondary_weight=0.86)

    target_doc = Document(
        id=uuid.uuid4(),
        owner_id="user-1",
        document_type=DocumentType.RESUME,
        filename="target.pdf",
        content_type="application/pdf",
        file_size_bytes=500,
        file_hash="target_hash",
        storage_path="/tmp/target.pdf",
        raw_text="Target resume",
        page_count=1,
        status=DocumentStatus.READY,
    )
    distractor_docs = [
        Document(
            id=uuid.uuid4(),
            owner_id="user-2",
            document_type=DocumentType.OTHER,
            filename=f"distractor_{i}.pdf",
            content_type="application/pdf",
            file_size_bytes=500,
            file_hash=f"dist_{i}",
            storage_path=f"/tmp/d_{i}.pdf",
            raw_text="Distractor",
            page_count=1,
            status=DocumentStatus.READY,
        )
        for i in range(10)
    ]
    pg_session.add_all([target_doc, *distractor_docs])
    pg_session.flush()

    chunks: list[DocumentChunk] = []
    # 100 closer distractor chunks (> default ef_search=40)
    for d_idx, d_doc in enumerate(distractor_docs):
        for c_idx in range(10):
            chunks.append(
                DocumentChunk(
                    document_id=d_doc.id,
                    chunk_index=c_idx,
                    page_number=1,
                    chunk_metadata={},
                    content=f"Distractor {d_idx}-{c_idx}",
                    embedding=distractor_vec,
                )
            )
    # 4 target chunks that are farther away than all 100 distractors
    for c_idx in range(4):
        chunks.append(
            DocumentChunk(
                document_id=target_doc.id,
                chunk_index=c_idx,
                page_number=1,
                chunk_metadata={},
                content=f"Target chunk {c_idx}",
                embedding=target_vec,
            )
        )
    pg_session.add_all(chunks)
    pg_session.commit()

    # Force Postgres to use the HNSW index instead of seqscan
    pg_session.execute(text("SET LOCAL enable_seqscan = off"))
    pg_session.execute(text("SET LOCAL hnsw.ef_search = 10"))

    retriever = PgVectorChunkRetriever(pg_session)
    results = retriever.retrieve(document_id=target_doc.id, query_vector=query_vec, top_k=4)
    assert len(results) == 4
    assert {r.content for r in results} == {f"Target chunk {i}" for i in range(4)}


def test_live_pgvector_nan_distance_row_is_skipped_not_clamped_to_one(
    pg_session: Session,
) -> None:
    """Zero-norm stored vector yields NaN cosine distance in pgvector and is skipped safely."""
    doc = Document(
        id=uuid.uuid4(),
        owner_id="user-1",
        document_type=DocumentType.OTHER,
        filename="nan_test.txt",
        content_type="text/plain",
        file_size_bytes=100,
        file_hash="nan_hash",
        storage_path="/tmp/nan.txt",
        raw_text="Sample",
        page_count=1,
        status=DocumentStatus.READY,
    )
    pg_session.add(doc)
    pg_session.flush()

    good_vec = _unit_vector(0, weight=1.0)
    zero_vec = [0.0] * 1536
    pg_session.add_all(
        [
            DocumentChunk(
                document_id=doc.id,
                chunk_index=0,
                page_number=1,
                chunk_metadata={},
                content="Corrupt zero-norm chunk",
                embedding=zero_vec,
            ),
            DocumentChunk(
                document_id=doc.id,
                chunk_index=1,
                page_number=1,
                chunk_metadata={},
                content="Valid unit-norm chunk",
                embedding=good_vec,
            ),
        ]
    )
    pg_session.commit()

    retriever = PgVectorChunkRetriever(pg_session)
    results = retriever.retrieve(document_id=doc.id, query_vector=good_vec, top_k=5)
    assert len(results) == 1
    assert results[0].content == "Valid unit-norm chunk"
    assert results[0].similarity == 1.0


def test_live_postgres_duplicate_register_409_and_cascade_delete(
    pg_session: Session,
    tmp_path: Path,
) -> None:
    """Real Postgres unique constraint returns 409 on duplicate register and cascades deletes."""
    default_rate_limiter.reset()
    test_settings = Settings(
        upload_dir=tmp_path,
        app_env="test",
        mock_ai=True,
        jwt_secret_key="test-jwt-secret-with-at-least-32-characters-001",
    )
    app.dependency_overrides[get_db] = lambda: pg_session
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        client = TestClient(app)
        r1 = client.post(
            "/api/v1/auth/register",
            json={"email": "live@example.com", "password": "Password123!"},
        )
        assert r1.status_code == 201
        token = r1.json()["access_token"]
        user_id = r1.json()["user"]["id"]

        r2 = client.post(
            "/api/v1/auth/register",
            json={"email": "live@example.com", "password": "Password123!"},
        )
        assert r2.status_code == 409

        # Upload & delete document end-to-end against real Postgres + pgvector
        up = client.post(
            "/api/v1/documents/upload",
            headers={"Authorization": f"Bearer {token}"},
            data={"document_type": "technical_pdf"},
            files={
                "file": (
                    "notes.txt",
                    b"PostgreSQL 16 with pgvector HNSW similarity search and FastAPI.",
                    "text/plain",
                )
            },
        )
        assert up.status_code == 201
        doc_id = up.json()["id"]
        assert up.json()["owner_id"] == user_id
        assert up.json()["is_mock_embedded"] is True

        delete_resp = client.delete(
            f"/api/v1/documents/{doc_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert delete_resp.status_code == 200
        remaining_chunks = pg_session.execute(
            text("SELECT count(*) FROM document_chunks WHERE document_id = :id"),
            {"id": uuid.UUID(doc_id)},
        ).scalar_one()
        assert remaining_chunks == 0
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()


def test_live_postgres_multiturn_rag_citations_and_truncation_metadata(
    pg_session: Session,
    tmp_path: Path,
) -> None:
    """Real Postgres persists Batch 2 citation semantics across turns and reports truncation."""
    default_rate_limiter.reset()
    test_settings = Settings(
        upload_dir=tmp_path,
        app_env="test",
        mock_ai=True,
        jwt_secret_key="test-jwt-secret-with-at-least-32-characters-002",
    )
    app.dependency_overrides[get_db] = lambda: pg_session
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        client = TestClient(app)
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "batch2@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # 1) Multi-chunk document (>3500 chars -> >=5 chunks) for RAG citation semantics
        sections = [
            f"Section {i}: FastAPI and PostgreSQL 16 pgvector HNSW iterative scan topic {i}. "
            + ("Architecture details covering chunking, indexing, and embeddings. " * 14)
            for i in range(6)
        ]
        doc_resp = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            data={"document_type": "technical_pdf"},
            files={"file": ("arch.txt", "\n\n".join(sections).encode("utf-8"), "text/plain")},
        )
        assert doc_resp.status_code == 201
        doc_id = doc_resp.json()["id"]
        assert doc_resp.json()["chunk_count"] >= 4

        turn1 = client.post(
            f"/api/v1/documents/{doc_id}/chat",
            headers=headers,
            json={"question": "What vector database does Section 0 use?", "top_k": 4},
        )
        assert turn1.status_code == 200
        t1_data = turn1.json()
        session_id = t1_data["session_id"]
        assistant1 = t1_data["assistant_message"]
        assert assistant1["citations_verified"] is False
        assert "not semantically verified" in assistant1["citation_status_note"]
        assert len(assistant1["retrieved_chunks"]) == 4
        assert len(assistant1["referenced_chunks"]) == 3
        assert assistant1["cited_chunks"][3]["citation_status"] == "retrieved_context"
        assert assistant1["cited_chunks"][0]["citation_status"] == "explicitly_referenced"

        # Follow-up question in the same session + reload persisted session JSONB
        turn2 = client.post(
            f"/api/v1/documents/{doc_id}/chat",
            headers=headers,
            json={
                "question": "What index scan mode does it mention?",
                "session_id": session_id,
                "top_k": 4,
            },
        )
        assert turn2.status_code == 200
        session_detail = client.get(f"/api/v1/chat/sessions/{session_id}", headers=headers)
        assert session_detail.status_code == 200
        msgs = session_detail.json()["messages"]
        assert len(msgs) == 4
        assert len(msgs[-1]["referenced_chunks"]) == 3
        assert len(msgs[-1]["retrieved_chunks"]) == 4

        # 2) Oversized resume (>24,000 chars) exposes truncation metadata on POST and GET
        oversized_resume = (
            "Senior Backend Engineer - 5 years Python, FastAPI, PostgreSQL, pgvector.\n"
            + ("Experience: Built scalable RAG microservices and APIs.\n" * 450)
        )
        assert len(oversized_resume) > 24000
        res_up = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            data={"document_type": "resume"},
            files={"file": ("long_resume.txt", oversized_resume.encode("utf-8"), "text/plain")},
        )
        assert res_up.status_code == 201
        resume_id = res_up.json()["id"]

        analyze_resp = client.post(f"/api/v1/resumes/{resume_id}/analyze", headers=headers)
        assert analyze_resp.status_code == 200
        trunc = analyze_resp.json()["truncation"]
        assert trunc["resume"]["was_truncated"] is True
        assert trunc["resume"]["evaluated_chars"] == 24000
        assert trunc["resume"]["max_chars"] == 24000
        assert trunc["resume"]["original_chars"] > 24000
        assert trunc["job_description"] is None

        get_analysis = client.get(f"/api/v1/resumes/{resume_id}/analysis", headers=headers)
        assert get_analysis.status_code == 200
        assert get_analysis.json()["truncation"] == trunc

        # 3) Oversized job description (>12,000 chars), cached POST, GET /analysis, and GET /analyses
        oversized_jd = "Seeking Senior Python FastAPI PostgreSQL engineer.\n" + (
            "Requirements: distributed RAG systems and vector databases.\n" * 240
        )
        assert len(oversized_jd) > 12000
        jd_up = client.post(
            "/api/v1/documents/upload",
            headers=headers,
            data={"document_type": "job_description"},
            files={"file": ("long_jd.txt", oversized_jd.encode("utf-8"), "text/plain")},
        )
        assert jd_up.status_code == 201
        jd_id = jd_up.json()["id"]

        jd_analyze_fresh = client.post(
            f"/api/v1/resumes/{resume_id}/analyze",
            headers=headers,
            json={"job_description_id": jd_id},
        )
        assert jd_analyze_fresh.status_code == 200
        assert jd_analyze_fresh.json()["cached"] is False
        jd_trunc = jd_analyze_fresh.json()["truncation"]
        assert jd_trunc["resume"]["was_truncated"] is True
        assert jd_trunc["resume"]["evaluated_chars"] == 24000
        assert jd_trunc["job_description"]["was_truncated"] is True
        assert jd_trunc["job_description"]["evaluated_chars"] == 12000
        assert jd_trunc["job_description"]["max_chars"] == 12000
        assert jd_trunc["job_description"]["original_chars"] > 12000

        jd_analyze_cached = client.post(
            f"/api/v1/resumes/{resume_id}/analyze",
            headers=headers,
            json={"job_description_id": jd_id},
        )
        assert jd_analyze_cached.status_code == 200
        assert jd_analyze_cached.json()["cached"] is True
        assert jd_analyze_cached.json()["truncation"] == jd_trunc

        jd_get_latest = client.get(
            f"/api/v1/resumes/{resume_id}/analysis?job_description_id={jd_id}",
            headers=headers,
        )
        assert jd_get_latest.status_code == 200
        assert jd_get_latest.json()["truncation"] == jd_trunc

        list_analyses = client.get(f"/api/v1/resumes/{resume_id}/analyses", headers=headers)
        assert list_analyses.status_code == 200
        assert list_analyses.json()["total"] == 2
        jd_items = [
            item
            for item in list_analyses.json()["items"]
            if item["job_description_id"] == jd_id
        ]
        assert len(jd_items) == 1
        assert jd_items[0]["truncation"] == jd_trunc

        # 4) Legacy pre-Batch-2 cited_chunks JSONB row persisted directly in PostgreSQL loads cleanly
        legacy_session = ChatSession(
            owner_id=reg.json()["user"]["id"],
            document_id=uuid.UUID(doc_id),
            title="Legacy JSONB session",
        )
        pg_session.add(legacy_session)
        pg_session.flush()
        legacy_msg = ChatMessage(
            session_id=legacy_session.id,
            role=MessageRole.ASSISTANT,
            content="Legacy PostgreSQL answer without Batch 2 citation keys.",
            cited_chunks=[
                {
                    "chunk_id": str(uuid.uuid4()),
                    "chunk_index": 0,
                    "page_number": 1,
                    "similarity": 0.91,
                    "snippet": "Legacy snippet stored prior to Batch 2.",
                }
            ],
        )
        pg_session.add(legacy_msg)
        pg_session.commit()

        legacy_detail = client.get(
            f"/api/v1/chat/sessions/{legacy_session.id}",
            headers=headers,
        )
        assert legacy_detail.status_code == 200
        loaded_msg = legacy_detail.json()["messages"][0]
        assert loaded_msg["citations_verified"] is False
        assert loaded_msg["referenced_chunks"] == []
        assert len(loaded_msg["retrieved_chunks"]) == 1
        assert loaded_msg["cited_chunks"][0]["citation_status"] == "retrieved_context"
        assert loaded_msg["cited_chunks"][0]["referenced_in_answer"] is False
    finally:
        app.dependency_overrides.clear()
        default_rate_limiter.reset()
