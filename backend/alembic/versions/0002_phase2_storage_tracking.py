"""Add embedding model tracking, mock analysis flag, constraints, and composite indexes.

Revision ID: 0002_phase2_storage_tracking
Revises: 0001_initial_schema
Create Date: 2026-12-08 13:29:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_phase2_storage_tracking"
down_revision: Union[str, Sequence[str], None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        "users",
        "is_active",
        existing_type=sa.Boolean(),
        nullable=False,
        server_default=sa.true(),
    )

    op.add_column(
        "documents",
        sa.Column("embedding_model", sa.String(length=128), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column("embedding_dimensions", sa.Integer(), nullable=True),
    )
    op.add_column(
        "documents",
        sa.Column(
            "is_mock_embedded",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.create_check_constraint(
        "ck_document_file_size_positive",
        "documents",
        "file_size_bytes > 0",
    )
    op.create_check_constraint(
        "ck_document_page_count_non_negative",
        "documents",
        "page_count IS NULL OR page_count >= 0",
    )
    op.create_check_constraint(
        "ck_document_embedding_dims_positive",
        "documents",
        "embedding_dimensions IS NULL OR embedding_dimensions > 0",
    )
    op.create_index(
        "ix_documents_owner_created",
        "documents",
        ["owner_id", "created_at"],
    )

    op.create_check_constraint(
        "ck_document_chunk_index_non_negative",
        "document_chunks",
        "chunk_index >= 0",
    )

    op.add_column(
        "resume_analyses",
        sa.Column(
            "is_mock",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
    )
    op.create_index(
        "ix_resume_analyses_doc_jd_mock_created",
        "resume_analyses",
        ["document_id", "job_description_id", "is_mock", "created_at"],
    )

    op.create_index(
        "ix_chat_sessions_doc_owner_updated",
        "chat_sessions",
        ["document_id", "owner_id", "updated_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_chat_sessions_doc_owner_updated", table_name="chat_sessions")

    op.drop_index("ix_resume_analyses_doc_jd_mock_created", table_name="resume_analyses")
    op.drop_column("resume_analyses", "is_mock")

    op.drop_constraint(
        "ck_document_chunk_index_non_negative",
        "document_chunks",
        type_="check",
    )

    op.drop_index("ix_documents_owner_created", table_name="documents")
    op.drop_constraint(
        "ck_document_embedding_dims_positive",
        "documents",
        type_="check",
    )
    op.drop_constraint(
        "ck_document_page_count_non_negative",
        "documents",
        type_="check",
    )
    op.drop_constraint(
        "ck_document_file_size_positive",
        "documents",
        type_="check",
    )
    op.drop_column("documents", "is_mock_embedded")
    op.drop_column("documents", "embedding_dimensions")
    op.drop_column("documents", "embedding_model")

    op.alter_column(
        "users",
        "is_active",
        existing_type=sa.Boolean(),
        nullable=False,
        server_default=None,
    )
