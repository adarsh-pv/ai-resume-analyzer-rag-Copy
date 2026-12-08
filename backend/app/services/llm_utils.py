"""Shared OpenAI configuration checks, vector validation, and prompt-injection safety helpers."""

from collections.abc import Sequence
import math
import re

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from app.core.config import Settings

PLACEHOLDER_API_KEYS = {"", "your-openai-api-key-here"}
RESUME_EVAL_MAX_CHARS = 24000
JOB_DESCRIPTION_EVAL_MAX_CHARS = 12000

OPENAI_TRANSIENT_ERRORS = (
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)

_CLOSING_TAG_PATTERN = re.compile(r"</?untrusted_document_content[^>]*>", re.IGNORECASE)


class OpenAIConfigError(RuntimeError):
    """Raised when OpenAI API key is missing or still set to the placeholder."""


def validate_openai_api_key(settings: Settings) -> str:
    """Return a stripped OpenAI API key or raise OpenAIConfigError."""
    api_key = settings.openai_api_key.strip()
    if api_key in PLACEHOLDER_API_KEYS:
        raise OpenAIConfigError(
            "OPENAI_API_KEY is not configured. Set a valid key in .env."
        )
    return api_key


def prepare_untrusted_text(
    text: str,
    *,
    max_chars: int = RESUME_EVAL_MAX_CHARS,
) -> tuple[str, bool, int, int]:
    """Sanitize nested delimiter tags, cap length, and report truncation counts."""
    sanitized = _CLOSING_TAG_PATTERN.sub("[removed-delimiter]", text.strip())
    original_chars = len(sanitized)
    was_truncated = original_chars > max_chars
    bounded = sanitized[:max_chars] if was_truncated else sanitized
    return bounded, was_truncated, original_chars, len(bounded)


def wrap_untrusted_text(
    text: str,
    *,
    label: str,
    max_chars: int = RESUME_EVAL_MAX_CHARS,
) -> str:
    """Wrap document text in untrusted delimiters and neutralize nested delimiter tags."""
    bounded, was_truncated, _, _ = prepare_untrusted_text(text, max_chars=max_chars)
    body = (
        bounded + f"\n\n[Truncated after {max_chars} characters for processing limits.]"
        if was_truncated
        else bounded
    )
    return (
        f'<untrusted_document_content label="{label}">\n'
        f"{body}\n"
        f"</untrusted_document_content>"
    )


def is_valid_embedding_vector(
    vector: Sequence[float],
    expected_dimensions: int,
) -> bool:
    """Return True if vector has exact dimensions, all finite floats, and non-zero norm."""
    if len(vector) != expected_dimensions:
        return False
    has_non_zero = False
    for val in vector:
        if not math.isfinite(val):
            return False
        if val != 0.0:
            has_non_zero = True
    return has_non_zero
