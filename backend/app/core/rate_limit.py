"""Thread-safe in-memory sliding-window rate limiting dependencies.

Limitation: State is stored per Python worker process. Multi-worker production
deployments should enforce shared rate limits at the reverse proxy or in Redis.
"""

from collections import deque
import math
from threading import Lock
import time

from fastapi import Depends, HTTPException, Request, status

from app.core.config import Settings, get_settings
from app.core.security import get_current_user
from app.models.user import User

_MAX_TRACKED_KEYS = 10000


class RateLimiter:
    """Sliding-window in-memory rate limiter (single-process)."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._events: dict[str, deque[float]] = {}

    def check(self, *, key: str, max_requests: int, window_seconds: int) -> tuple[bool, int]:
        """Record a request if under quota; return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            if len(self._events) >= _MAX_TRACKED_KEYS and key not in self._events:
                self._prune_expired(cutoff)

            bucket = self._events.get(key)
            if bucket is None:
                bucket = deque()
                self._events[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_requests:
                retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def _prune_expired(self, cutoff: float) -> None:
        stale_keys = [
            bucket_key
            for bucket_key, timestamps in self._events.items()
            if not timestamps or timestamps[-1] <= cutoff
        ]
        for bucket_key in stale_keys:
            del self._events[bucket_key]

    def reset(self) -> None:
        """Clear all recorded rate-limit buckets (used in tests)."""
        with self._lock:
            self._events.clear()


default_rate_limiter = RateLimiter()


def _client_ip(request: Request, settings: Settings) -> str:
    """Resolve client IP, trusting X-Forwarded-For only when trust_proxy_headers=True."""
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            first_hop = forwarded.split(",")[0].strip()
            if first_hop:
                return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit_by_ip(scope: str, limit_attr: str):
    """Create a FastAPI dependency that rate-limits anonymous endpoints by client IP."""

    def _dependency(
        request: Request,
        settings: Settings = Depends(get_settings),
    ) -> None:
        if not settings.rate_limit_enabled:
            return
        max_requests = int(getattr(settings, limit_attr))
        key = f"{scope}:ip:{_client_ip(request, settings)}"
        allowed, retry_after = default_rate_limiter.check(
            key=key,
            max_requests=max_requests,
            window_seconds=settings.rate_limit_window_seconds,
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(retry_after)},
                detail={
                    "error_code": "rate_limit_exceeded",
                    "message": "Too many requests. Please wait before retrying.",
                },
            )

    return _dependency


def rate_limit_by_user(scope: str, limit_attr: str):
    """Create a FastAPI dependency that rate-limits authenticated routes per user."""

    def _dependency(
        current_user: User = Depends(get_current_user),
        settings: Settings = Depends(get_settings),
    ) -> None:
        if not settings.rate_limit_enabled:
            return
        max_requests = int(getattr(settings, limit_attr))
        key = f"{scope}:user:{current_user.id}"
        allowed, retry_after = default_rate_limiter.check(
            key=key,
            max_requests=max_requests,
            window_seconds=settings.rate_limit_window_seconds,
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={"Retry-After": str(retry_after)},
                detail={
                    "error_code": "rate_limit_exceeded",
                    "message": "Too many requests. Please wait before retrying.",
                },
            )

    return _dependency
