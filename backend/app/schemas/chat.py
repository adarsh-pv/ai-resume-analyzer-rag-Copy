"""Pydantic schemas for document-grounded RAG chat sessions and citations."""

from datetime import datetime
from typing import Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

from app.models.enums import MessageRole


class CitedChunk(BaseModel):
    """Source chunk metadata returned alongside an assistant answer."""

    chunk_id: uuid.UUID
    chunk_index: int
    page_number: int | None = None
    similarity: float = Field(ge=0.0, le=1.0)
    snippet: str
    excerpt_number: int | None = Field(default=None, ge=1)
    referenced_in_answer: bool = False
    citation_status: Literal["retrieved_context", "explicitly_referenced"] = (
        "retrieved_context"
    )


class ChatMessageRequest(BaseModel):
    """User question sent to the document RAG chatbot."""

    question: str = Field(min_length=1, max_length=4000)
    session_id: uuid.UUID | None = Field(
        default=None,
        description="Optional existing chat session ID for multi-turn follow-ups.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for number of retrieved document chunks.",
    )

    @field_validator("question")
    @classmethod
    def strip_non_empty_question(cls, value: str) -> str:
        """Ensure questions are not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class ChatMessageOut(BaseModel):
    """Serialized chat message with source chunk citations."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    session_id: uuid.UUID
    role: MessageRole
    content: str
    cited_chunks: list[CitedChunk] = Field(default_factory=list)
    created_at: datetime

    @computed_field
    @property
    def retrieved_chunks(self) -> list[CitedChunk]:
        """All retrieved context chunks supplied to the model for this turn."""
        return self.cited_chunks

    @computed_field
    @property
    def referenced_chunks(self) -> list[CitedChunk]:
        """Subset of retrieved chunks explicitly referenced by marker in the answer."""
        return [chunk for chunk in self.cited_chunks if chunk.referenced_in_answer]

    @computed_field
    @property
    def citations_verified(self) -> bool:
        """Always False until semantic claim-to-source verification is implemented."""
        return False

    @computed_field
    @property
    def citation_status_note(self) -> str | None:
        """Clarify the difference between retrieved context and explicit answer references."""
        if self.role != MessageRole.ASSISTANT:
            return None
        return (
            "retrieved_chunks are all document chunks supplied to the prompt; "
            "referenced_chunks matched explicit chunk/excerpt markers in the answer. "
            "Claims are not semantically verified against sources."
        )


class ChatTurnResponse(BaseModel):
    """Result of one user question and grounded assistant response."""

    session_id: uuid.UUID
    document_id: uuid.UUID
    user_message: ChatMessageOut
    assistant_message: ChatMessageOut


class ChatSessionSummary(BaseModel):
    """Summary metadata for a document chat session."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    document_id: uuid.UUID
    owner_id: str | None = None
    title: str
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class ChatSessionDetailResponse(ChatSessionSummary):
    """Chat session including its ordered message history."""

    messages: list[ChatMessageOut] = Field(default_factory=list)


class ChatSessionListResponse(BaseModel):
    """List of chat sessions associated with a document."""

    items: list[ChatSessionSummary]
    total: int


class ChatSessionDeleteResponse(BaseModel):
    """Confirmation of chat session deletion."""

    id: uuid.UUID
    deleted: bool
