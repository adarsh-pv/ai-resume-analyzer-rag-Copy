"""API routes for authenticated document-grounded RAG chat and session history."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.rate_limit import rate_limit_by_user
from app.core.security import get_current_user
from app.db.session import get_db
from app.models.chat import ChatMessage, ChatSession
from app.models.document import Document
from app.models.user import User
from app.schemas.chat import (
    ChatMessageOut,
    ChatMessageRequest,
    ChatSessionDeleteResponse,
    ChatSessionDetailResponse,
    ChatSessionListResponse,
    ChatSessionSummary,
    ChatTurnResponse,
)
from app.services.mock_ai import MockChatResponderClient, MockEmbeddingClient
from app.services.rag_chat import (
    RagChatError,
    RagChatService,
    get_session_message_counts,
)

router = APIRouter(tags=["chat"])


def get_rag_chat_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> RagChatService:
    """Dependency factory for RagChatService (overridable in tests)."""
    if settings.is_mock_ai_active:
        return RagChatService(
            db=db,
            settings=settings,
            embedding_client=MockEmbeddingClient(dimensions=settings.embedding_dimensions),
            responder_client=MockChatResponderClient(),
            is_mock=True,
        )
    return RagChatService(db=db, settings=settings, is_mock=False)


def _get_owned_session_or_404(
    db: Session,
    *,
    session_id: uuid.UUID,
    owner_id: str,
) -> ChatSession:
    session = db.get(ChatSession, session_id)
    if session is None or session.owner_id != owner_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found.",
        )
    return session


@router.post(
    "/documents/{document_id}/chat",
    response_model=ChatTurnResponse,
    status_code=status.HTTP_200_OK,
)
def chat_with_document(
    document_id: uuid.UUID,
    payload: ChatMessageRequest,
    current_user: User = Depends(get_current_user),
    _: None = Depends(rate_limit_by_user("ai_chat", "rate_limit_ai_requests")),
    service: RagChatService = Depends(get_rag_chat_service),
) -> ChatTurnResponse:
    """Ask a question about an owned document via pgvector RAG with citations."""
    try:
        session, user_msg, assistant_msg = service.ask_document(
            document_id=document_id,
            question=payload.question,
            session_id=payload.session_id,
            top_k=payload.top_k,
            owner_id=str(current_user.id),
        )
    except RagChatError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={
                "error_code": exc.error_code,
                "message": exc.detail,
            },
        ) from exc

    return ChatTurnResponse(
        session_id=session.id,
        document_id=document_id,
        user_message=ChatMessageOut.model_validate(user_msg),
        assistant_message=ChatMessageOut.model_validate(assistant_msg),
    )


@router.get(
    "/documents/{document_id}/chat/sessions",
    response_model=ChatSessionListResponse,
)
def list_document_chat_sessions(
    document_id: uuid.UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatSessionListResponse:
    """List chat sessions anchored to an owned document."""
    owner_id = str(current_user.id)
    doc = db.get(Document, document_id)
    if doc is None or doc.owner_id != owner_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    filters = [
        ChatSession.document_id == document_id,
        ChatSession.owner_id == owner_id,
    ]
    total = db.scalar(select(func.count(ChatSession.id)).where(*filters)) or 0
    sessions = (
        db.scalars(
            select(ChatSession)
            .where(*filters)
            .order_by(ChatSession.updated_at.desc())
            .offset(offset)
            .limit(limit)
        )
        .all()
    )
    msg_counts = get_session_message_counts(db, [item.id for item in sessions])
    items = [
        ChatSessionSummary(
            id=item.id,
            document_id=item.document_id,
            owner_id=item.owner_id,
            title=item.title,
            message_count=msg_counts.get(item.id, 0),
            created_at=item.created_at,
            updated_at=item.updated_at,
        )
        for item in sessions
    ]
    return ChatSessionListResponse(items=items, total=int(total))


@router.get(
    "/chat/sessions/{session_id}",
    response_model=ChatSessionDetailResponse,
)
def get_chat_session(
    session_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatSessionDetailResponse:
    """Retrieve an owned chat session with its chronological messages and citations."""
    session = _get_owned_session_or_404(
        db,
        session_id=session_id,
        owner_id=str(current_user.id),
    )

    messages = (
        db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session.id)
            .order_by(ChatMessage.created_at.asc())
        )
        .all()
    )
    return ChatSessionDetailResponse(
        id=session.id,
        document_id=session.document_id,
        owner_id=session.owner_id,
        title=session.title,
        message_count=len(messages),
        created_at=session.created_at,
        updated_at=session.updated_at,
        messages=[ChatMessageOut.model_validate(msg) for msg in messages],
    )


@router.delete(
    "/chat/sessions/{session_id}",
    response_model=ChatSessionDeleteResponse,
)
def delete_chat_session(
    session_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatSessionDeleteResponse:
    """Delete an owned chat session and all its cascade-linked messages."""
    session = _get_owned_session_or_404(
        db,
        session_id=session_id,
        owner_id=str(current_user.id),
    )

    db.delete(session)
    db.commit()
    return ChatSessionDeleteResponse(id=session_id, deleted=True)
