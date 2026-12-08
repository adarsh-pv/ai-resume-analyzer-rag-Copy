"""Password hashing (scrypt), HS256 JWT tokens, and FastAPI user authentication."""

import base64
import binascii
from dataclasses import dataclass
import hashlib
import hmac
import json
import secrets
import time
import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.models.user import User

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_DUMMY_PASSWORD_HASH: str | None = None

bearer_scheme = HTTPBearer(auto_error=False)


class AuthTokenError(Exception):
    """Raised when a bearer token is malformed, invalid, or expired."""


@dataclass(frozen=True)
class TokenPayload:
    """Validated claims extracted from an access JWT."""

    user_id: uuid.UUID
    email: str
    exp: int


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def hash_password(password: str) -> str:
    """Hash a plaintext password using salted scrypt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored scrypt hash in constant time."""
    try:
        scheme, n_str, r_str, p_str, salt_hex, expected_hex = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(bytes.fromhex(expected_hex)),
        )
        return hmac.compare_digest(derived, bytes.fromhex(expected_hex))
    except (ValueError, TypeError):
        return False


def dummy_verify_password(password: str) -> None:
    """Perform a constant-cost scrypt verification when an email does not exist."""
    global _DUMMY_PASSWORD_HASH
    if _DUMMY_PASSWORD_HASH is None:
        _DUMMY_PASSWORD_HASH = hash_password("timing-padding-placeholder")
    verify_password(password, _DUMMY_PASSWORD_HASH)


def create_access_token(
    *,
    user_id: uuid.UUID,
    email: str,
    settings: Settings,
) -> tuple[str, int]:
    """Create a signed HS256 JWT access token and return (token, ttl_seconds)."""
    if settings.jwt_algorithm != "HS256":
        raise ValueError(f"Unsupported JWT algorithm: {settings.jwt_algorithm}")

    now = int(time.time())
    ttl_seconds = settings.jwt_expire_minutes * 60
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": str(user_id),
        "email": email,
        "type": "access",
        "iat": now,
        "exp": now + ttl_seconds,
    }
    signing_input = ".".join(
        [
            _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8")),
            _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
        ]
    )
    signature = hmac.new(
        settings.jwt_secret_key.encode("utf-8"),
        signing_input.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{signing_input}.{_b64url_encode(signature)}", ttl_seconds


def decode_access_token(token: str, settings: Settings) -> TokenPayload:
    """Validate an HS256 JWT signature, algorithm, type, and expiration."""
    if settings.jwt_algorithm != "HS256":
        raise AuthTokenError("Unsupported server token algorithm.")

    if not token or any(ch.isspace() for ch in token):
        raise AuthTokenError("Malformed token.")

    parts = token.split(".")
    if len(parts) != 3 or any(not part for part in parts):
        raise AuthTokenError("Malformed token.")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        provided_sig = _b64url_decode(sig_b64)
    except (binascii.Error, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise AuthTokenError("Invalid token encoding.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise AuthTokenError("Unsupported token algorithm.")
    if "typ" in header and header.get("typ") != "JWT":
        raise AuthTokenError("Invalid token header type.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(
        settings.jwt_secret_key.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise AuthTokenError("Invalid token signature.")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise AuthTokenError("Invalid token payload.") from exc

    if not isinstance(payload, dict) or payload.get("type") != "access":
        raise AuthTokenError("Invalid token type.")

    exp = payload.get("exp")
    if isinstance(exp, bool) or not isinstance(exp, int) or exp <= int(time.time()):
        raise AuthTokenError("Token has expired.")

    iat = payload.get("iat")
    if iat is not None and (isinstance(iat, bool) or not isinstance(iat, int)):
        raise AuthTokenError("Invalid issued-at claim.")

    sub = payload.get("sub")
    email = payload.get("email")
    if (
        not isinstance(sub, str)
        or not isinstance(email, str)
        or not email.strip()
    ):
        raise AuthTokenError("Token claims are incomplete.")

    try:
        user_id = uuid.UUID(sub)
    except ValueError as exc:
        raise AuthTokenError("Invalid subject claim.") from exc

    return TokenPayload(user_id=user_id, email=email, exp=exp)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> User:
    """Authenticate the current active user from the Bearer JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
            detail={
                "error_code": "unauthorized",
                "message": "Authentication required.",
            },
        )

    try:
        claims = decode_access_token(credentials.credentials, settings)
    except AuthTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
            detail={
                "error_code": "invalid_token",
                "message": str(exc),
            },
        ) from exc

    user = db.get(User, claims.user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"WWW-Authenticate": "Bearer"},
            detail={
                "error_code": "unauthorized",
                "message": "Authenticated user is missing or inactive.",
            },
        )
    return user
