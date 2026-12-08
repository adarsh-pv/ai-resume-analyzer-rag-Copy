"""Pydantic schemas for user registration, login, and authenticated profile."""

from datetime import datetime
import re
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class UserRegisterRequest(BaseModel):
    """Payload to register a new user account."""

    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=255)

    @field_validator("email")
    @classmethod
    def normalize_and_validate_email(cls, value: str) -> str:
        """Normalize email to lowercase and validate basic email structure."""
        cleaned = value.strip().lower()
        if not _EMAIL_RE.match(cleaned):
            raise ValueError("Invalid email address format.")
        return cleaned

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, value: str | None) -> str | None:
        """Strip whitespace and convert blank names to None."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class UserLoginRequest(BaseModel):
    """Payload to authenticate an existing user."""

    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        """Normalize login email to lowercase."""
        return value.strip().lower()


class UserResponse(BaseModel):
    """Public user profile returned to authenticated callers."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    full_name: str | None = None
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    """JWT access token response issued on register or login."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse
