"""Tests for development-only MOCK_AI guardrails, wiring, and client behavior."""

import math
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.api.v1.chat import get_rag_chat_service
from app.api.v1.documents import get_ingestion_service
from app.api.v1.resumes import get_resume_analyzer_service
from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.main import app
from app.models.document import Document
from app.models.enums import DocumentType, MessageRole
from app.services.mock_ai import (
    MOCK_ANALYZER_MODEL_NAME,
    MockChatResponderClient,
    MockEmbeddingClient,
    MockResumeEvaluatorClient,
)
from app.services.rag_chat import RetrievedChunk, build_rag_user_prompt


def test_mock_ai_blocked_outside_dev_environments() -> None:
    """Enabling mock_ai in production or staging must fail Settings validation."""
    with pytest.raises(ValidationError):
        Settings(app_env="production", mock_ai=True)

    with pytest.raises(ValidationError):
        Settings(app_env="staging", mock_ai=True)

    dev_settings = Settings(app_env="development", mock_ai=True)
    assert dev_settings.is_mock_ai_active is True

    default_settings = Settings(app_env="development", mock_ai=False)
    assert default_settings.is_mock_ai_active is False


def test_route_factories_only_inject_mocks_when_enabled(tmp_path: Path) -> None:
    """Service factories leave real OpenAI defaults untouched when mock_ai=False."""
    off_settings = Settings(upload_dir=tmp_path, mock_ai=False)
    on_settings = Settings(upload_dir=tmp_path, mock_ai=True, app_env="development")

    ingest_off = get_ingestion_service(db=None, settings=off_settings)  # type: ignore[arg-type]
    ingest_on = get_ingestion_service(db=None, settings=on_settings)  # type: ignore[arg-type]
    assert ingest_off._embedding_client is None
    assert isinstance(ingest_on._embedding_client, MockEmbeddingClient)

    analyze_off = get_resume_analyzer_service(db=None, settings=off_settings)  # type: ignore[arg-type]
    analyze_on = get_resume_analyzer_service(db=None, settings=on_settings)  # type: ignore[arg-type]
    assert analyze_off._evaluator_client is None
    assert isinstance(analyze_on._evaluator_client, MockResumeEvaluatorClient)

    chat_off = get_rag_chat_service(db=None, settings=off_settings)  # type: ignore[arg-type]
    chat_on = get_rag_chat_service(db=None, settings=on_settings)  # type: ignore[arg-type]
    assert chat_off._embedding_client is None
    assert chat_off._responder_client is None
    assert chat_off._allow_auto_query_rewriter is True
    assert isinstance(chat_on._embedding_client, MockEmbeddingClient)
    assert isinstance(chat_on._responder_client, MockChatResponderClient)
    assert chat_on._allow_auto_query_rewriter is False


def test_mock_mode_never_instantiates_openai_query_rewriter_across_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-turn follow-up retrieval in mock mode never constructs or invokes OpenAIQueryRewriterClient."""
    from datetime import datetime, timezone
    from app.models.chat import ChatMessage, ChatSession
    from app.models.enums import DocumentStatus
    import app.services.rag_chat as rag_chat_module

    def _forbidden_rewriter(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("OpenAIQueryRewriterClient must never be invoked in mock mode")

    monkeypatch.setattr(rag_chat_module, "OpenAIQueryRewriterClient", _forbidden_rewriter)

    class _MockFollowUpRetriever:
        def retrieve(self, *, document_id: uuid.UUID, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
            del document_id, query_vector, top_k
            return [
                RetrievedChunk(
                    chunk_id=uuid.uuid4(),
                    chunk_index=0,
                    page_number=1,
                    content="FastAPI uses PostgreSQL 16 and pgvector.",
                    similarity=0.91,
                )
            ]

    now = datetime.now(timezone.utc)
    doc = Document(
        id=uuid.uuid4(),
        owner_id="user-mock",
        document_type=DocumentType.TECHNICAL_PDF,
        filename="arch.pdf",
        content_type="application/pdf",
        file_size_bytes=100,
        file_hash="abc",
        storage_path="/tmp/arch.pdf",
        raw_text="FastAPI uses PostgreSQL 16 and pgvector.",
        is_mock_embedded=True,
        embedding_model="mock-lexical-hash",
        embedding_dimensions=1536,
        status=DocumentStatus.READY,
        created_at=now,
        updated_at=now,
    )

    class _MiniSession:
        def __init__(self) -> None:
            self.sessions: dict[uuid.UUID, ChatSession] = {}
            self.messages: list[ChatMessage] = []

        def __contains__(self, obj: object) -> bool:
            return isinstance(obj, ChatSession) and obj.id in self.sessions

        def get(self, model: type[object], key: uuid.UUID) -> object | None:
            if model is Document:
                return doc if key == doc.id else None
            if model is ChatSession:
                return self.sessions.get(key)
            return None

        def scalars(self, _stmt: object) -> "_MiniResult":
            return _MiniResult(list(reversed(self.messages[-8:])))

        def add(self, obj: object) -> None:
            if isinstance(obj, ChatSession):
                if obj.id is None:
                    obj.id = uuid.uuid4()
                obj.created_at = obj.created_at or now
                obj.updated_at = obj.updated_at or now
                self.sessions[obj.id] = obj
            elif isinstance(obj, ChatMessage):
                if obj.id is None:
                    obj.id = uuid.uuid4()
                obj.created_at = obj.created_at or now
                self.messages.append(obj)

        def flush(self) -> None:
            return None

        def commit(self) -> None:
            return None

        def refresh(self, _obj: object) -> None:
            return None

    class _MiniResult:
        def __init__(self, rows: list[ChatMessage]) -> None:
            self._rows = rows

        def all(self) -> list[ChatMessage]:
            return self._rows

    mock_settings = Settings(upload_dir=tmp_path, app_env="development", mock_ai=True)
    service = get_rag_chat_service(db=_MiniSession(), settings=mock_settings)  # type: ignore[arg-type]
    service._retriever = _MockFollowUpRetriever()

    s1, _, _ = service.ask_document(document_id=doc.id, question="Which DB is used?", owner_id="user-mock")
    _, _, a2 = service.ask_document(
        document_id=doc.id,
        question="What about it?",
        session_id=s1.id,
        owner_id="user-mock",
    )
    assert "[MOCK_AI]" in a2.content


def test_mock_embedding_client_generates_normalized_vectors() -> None:
    """MockEmbeddingClient emits deterministic unit vectors of configured dimension."""
    client = MockEmbeddingClient(dimensions=1536)
    v1, v2, v3 = client.embed_documents(
        [
            "Python FastAPI PostgreSQL pgvector",
            "Python FastAPI PostgreSQL pgvector",
            "Culinary baking sourdough bread",
        ]
    )
    assert len(v1) == 1536
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-5)
    assert v1 == v2
    assert sum(a * b for a, b in zip(v1, v3, strict=True)) < 0.99


def test_mock_resume_evaluator_labels_output_and_checks_jd() -> None:
    """MockResumeEvaluatorClient marks [MOCK_AI] and derives heuristic rubric fields."""
    evaluator = MockResumeEvaluatorClient()
    assert evaluator.model_name == MOCK_ANALYZER_MODEL_NAME

    result = evaluator.evaluate(
        resume_text=(
            "Adarsh Kumar - 4 years Python, FastAPI, PostgreSQL, pgvector, Docker.\n"
            "Experience: Built RAG API reducing latency by 35%.\n"
            "Projects: AI Document Reader.\n"
            "Education: B.Tech Computer Science."
        ),
        job_description_text="Seeking Python, FastAPI, Kubernetes, and AWS engineer.",
    )
    assert "[MOCK_AI]" in result.overview.summary
    assert "[MOCK_AI]" in result.ats_review.readability_notes
    assert result.experience_years == 4.0
    assert 0 <= result.rubric_breakdown.total_score <= 100
    assert set(result.skills_analysis.missing_role_skills) == {"Kubernetes", "AWS"}


def test_mock_chat_responder_quotes_excerpts_and_disclaims_semantics() -> None:
    """MockChatResponderClient clearly marks simulated RAG output and limitations."""
    doc = Document(
        id=uuid.uuid4(),
        document_type=DocumentType.TECHNICAL_PDF,
        filename="arch.pdf",
        content_type="application/pdf",
        file_size_bytes=100,
        file_hash="abc",
        storage_path="/tmp/arch.pdf",
    )
    chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        chunk_index=0,
        page_number=1,
        content="PostgreSQL with pgvector HNSW index powers similarity search.",
        similarity=0.88,
    )
    prompt, _ = build_rag_user_prompt(
        document=doc,
        question="What index is used?",
        chunks=[chunk],
        max_context_chars=2000,
    )
    reply = MockChatResponderClient().generate_answer(
        system_prompt="ignored",
        history=[(MessageRole.USER, "Previous turn")],
        user_prompt=prompt,
    )
    assert "[MOCK_AI]" in reply
    assert "pgvector HNSW" in reply
    assert "do not validate real semantic retrieval" in reply


def test_health_endpoint_reports_mock_ai_flag(tmp_path: Path) -> None:
    """Health endpoint exposes mock_ai=true when enabled in development."""

    class _FakeResult:
        def __init__(self, value: object) -> None:
            self._value = value

        def scalar_one(self) -> object:
            return self._value

    class _FakeSession:
        def execute(self, statement: object) -> _FakeResult:
            if "pg_extension" in str(statement):
                return _FakeResult(True)
            return _FakeResult(1)

    app.dependency_overrides[get_db] = lambda: _FakeSession()
    app.dependency_overrides[get_settings] = lambda: Settings(
        upload_dir=tmp_path,
        app_env="development",
        mock_ai=True,
    )
    try:
        client = TestClient(app)
        resp = client.get("/api/v1/health")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.json()["mock_ai"] is True


def test_mock_evaluator_applies_eval_char_limits_and_chat_citations_distinguish_excerpts() -> None:
    """Mock evaluator enforces shared char bounds and mock chat quotes only top 3 excerpts."""
    from app.services.llm_utils import JOB_DESCRIPTION_EVAL_MAX_CHARS, RESUME_EVAL_MAX_CHARS
    from app.services.rag_chat import build_cited_chunks_payload

    evaluator = MockResumeEvaluatorClient()
    assert evaluator.max_resume_chars == RESUME_EVAL_MAX_CHARS
    assert evaluator.max_job_description_chars == JOB_DESCRIPTION_EVAL_MAX_CHARS

    # Oversized inputs evaluate cleanly within bounds (skills only in truncated tail ignored)
    bounded_resume = ("Python FastAPI developer with 3 years experience.\n" * 600) + "Golang"
    result = evaluator.evaluate(
        resume_text=bounded_resume,
        job_description_text=("Docker " * 2500) + "Kubernetes",
    )
    all_skills = {s for cat in result.skills_analysis.categories for s in cat.skills}
    assert "Golang" not in all_skills
    assert "Kubernetes" not in result.skills_analysis.missing_role_skills

    # MockChatResponderClient quotes only up to 3 excerpts out of 4 retrieved
    doc = Document(
        id=uuid.uuid4(),
        document_type=DocumentType.TECHNICAL_PDF,
        filename="arch.pdf",
        content_type="application/pdf",
        file_size_bytes=100,
        file_hash="abc",
        storage_path="/tmp/arch.pdf",
    )
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(),
            chunk_index=idx,
            page_number=1,
            content=f"Technical fact {idx} about FastAPI and pgvector.",
            similarity=round(0.95 - idx * 0.05, 2),
        )
        for idx in range(4)
    ]
    prompt, used_chunks = build_rag_user_prompt(
        document=doc,
        question="Summarize the facts",
        chunks=chunks,
        max_context_chars=5000,
    )
    reply = MockChatResponderClient().generate_answer(
        system_prompt="ignored",
        history=[],
        user_prompt=prompt,
    )
    payload = build_cited_chunks_payload(used_chunks, reply)
    assert [item["referenced_in_answer"] for item in payload] == [True, True, True, False]
    assert payload[3]["citation_status"] == "retrieved_context"


def test_mock_evaluator_extracts_projects_and_skips_contact_headers() -> None:
    """Mock evaluator extracts PROJECTS bullets and preserves employer/role experience without contact PII."""
    evaluator = MockResumeEvaluatorClient()
    resume_text = (
        "CANDIDATE NAME\n"
        "Senior Backend & AI Engineer\n"
        "+91 9876543210 | candidate@example.com | linkedin.com/in/candidate | github.com/candidate\n"
        "PROFESSIONAL SUMMARY\n"
        "Software Engineer with 4 years of experience building distributed backend services.\n"
        "PROFESSIONAL EXPERIENCE\n"
        "Acme Tech Solutions — Software Developer (May 2024 - Present)\n"
        "- Built FastAPI + pgvector document service cutting p95 latency by 35%.\n"
        "Beta Systems — Backend Engineer (2021 - 2024)\n"
        "- Scaled PostgreSQL ingestion pipelines for 500+ PDFs/day.\n"
        "PROJECTS\n"
        "AI Document Reader using RAG\n"
        "- Implemented pgvector cosine retrieval and citation tracking.\n"
        "Real-Time Log Analyzer\n"
        "- Indexed structured events using Elasticsearch.\n"
        "EDUCATION\n"
        "B.Tech Computer Science, 2021\n"
        "CERTIFICATIONS\n"
        "AWS Certified Developer\n"
    )
    result = evaluator.evaluate(resume_text=resume_text)

    # Projects: excludes heading and subsequent sections, preserves multi-project content
    assert result.overview.projects == [
        "AI Document Reader using RAG",
        "Implemented pgvector cosine retrieval and citation tracking.",
        "Real-Time Log Analyzer",
        "Indexed structured events using Elasticsearch.",
    ]
    assert all("PROJECTS" not in p for p in result.overview.projects)
    assert all("B.Tech" not in p and "AWS" not in p for p in result.overview.projects)

    # Experience: preserves employer, title, dates, achievements; excludes contact/header lines
    highlights_joined = " ".join(result.overview.experience_highlights)
    assert "Acme Tech Solutions — Software Developer (May 2024 - Present)" in result.overview.experience_highlights
    assert "Built FastAPI + pgvector document service cutting p95 latency by 35%." in result.overview.experience_highlights
    assert "Beta Systems — Backend Engineer (2021 - 2024)" in result.overview.experience_highlights
    assert "CANDIDATE NAME" not in highlights_joined
    assert "9876543210" not in highlights_joined
    assert "candidate@example.com" not in highlights_joined
    assert "linkedin.com" not in highlights_joined
    assert "github.com" not in highlights_joined


def test_mock_evaluator_handles_missing_projects_different_headings_and_missing_experience() -> None:
    """Missing projects/experience yield [] without inventing text or misreading headings."""
    evaluator = MockResumeEvaluatorClient()

    # 1) Resume with PROFESSIONAL SUMMARY, CORE COMPETENCIES, EDUCATION, and NO projects/experience
    no_projects_or_exp = (
        "JANE DOE\n"
        "Email: jane.doe@example.com | Phone: +1-555-234-5678\n"
        "PROFESSIONAL SUMMARY\n"
        "Detail-oriented finance graduate eager to contribute to accounting operations.\n"
        "CORE COMPETENCIES / KEY SKILLS\n"
        "Financial Reporting & Analysis\n"
        "Tax Preparation & Compliance\n"
        "EDUCATION\n"
        "Bachelor's Degree in Commerce, State University, 2022\n"
    )
    res_empty = evaluator.evaluate(resume_text=no_projects_or_exp)
    assert res_empty.overview.projects == []
    assert res_empty.overview.experience_highlights == []
    assert all("PROFESSIONAL SUMMARY" not in p for p in res_empty.overview.projects)

    # 2) Different heading formats (# Projects, WORK EXPERIENCE, SUMMARY, CERTIFICATIONS)
    variant_headings = (
        "ALEX MORGAN\n"
        "https://github.com/alexm | alex@example.com\n"
        "SUMMARY\n"
        "Backend engineer focused on APIs.\n"
        "WORK EXPERIENCE\n"
        "CloudCore Inc — Platform Engineer (2022 - 2024)\n"
        "• Automated CI/CD deployments with Docker and Kubernetes.\n"
        "# Projects\n"
        "* Vector Cache Proxy — Built Redis-backed embedding cache.\n"
        "CERTIFICATIONS\n"
        "CKA Certified\n"
    )
    res_variants = evaluator.evaluate(resume_text=variant_headings)
    assert res_variants.overview.projects == [
        "Vector Cache Proxy — Built Redis-backed embedding cache."
    ]
    assert res_variants.overview.experience_highlights == [
        "CloudCore Inc — Platform Engineer (2022 - 2024)",
        "Automated CI/CD deployments with Docker and Kubernetes.",
    ]

    # 3) Unstructured resume without explicit section headings skips contact/name headers cleanly
    unstructured = (
        "SAM LEE\n"
        "sam.lee@example.com\n"
        "+1 415 555 0199\n"
        "Senior Python Engineer at DataGrid Corp (2020 - 2024)\n"
        "Designed FastAPI + PostgreSQL services handling 2M requests/day.\n"
    )
    res_unstructured = evaluator.evaluate(resume_text=unstructured)
    assert res_unstructured.overview.projects == []
    assert res_unstructured.overview.experience_highlights == [
        "Senior Python Engineer at DataGrid Corp (2020 - 2024)",
        "Designed FastAPI + PostgreSQL services handling 2M requests/day.",
    ]

    # 4) Inline heading compatibility preserved
    inline = (
        "Adarsh Kumar - 4 years Python, FastAPI.\n"
        "Experience: Built RAG API reducing latency by 35%.\n"
        "Projects: AI Document Reader.\n"
        "Education: B.Tech Computer Science."
    )
    res_inline = evaluator.evaluate(resume_text=inline)
    assert res_inline.overview.projects == ["AI Document Reader."]
    assert res_inline.overview.experience_highlights == [
        "Built RAG API reducing latency by 35%."
    ]
