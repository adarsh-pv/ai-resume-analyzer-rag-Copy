"""Consistent exception handlers and safe error response formatting."""

import logging

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)


def build_error_payload(
    *,
    error_code: str,
    message: str,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a standardized error payload preserving the `detail` envelope."""
    detail: dict[str, object] = {
        "error_code": error_code,
        "message": message,
    }
    if extra:
        detail.update(extra)
    return {"detail": detail}


async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    """Normalize FastAPI HTTPException responses into a consistent JSON shape."""
    if isinstance(exc.detail, dict):
        detail = {
            "error_code": exc.detail.get("error_code", f"http_{exc.status_code}"),
            "message": exc.detail.get("message", "Request failed."),
            **{
                k: v
                for k, v in exc.detail.items()
                if k not in {"error_code", "message"}
            },
        }
        payload: dict[str, object] = {"detail": detail}
    else:
        payload = build_error_payload(
            error_code=f"http_{exc.status_code}",
            message=str(exc.detail) if exc.detail else "Request failed.",
        )

    return JSONResponse(
        status_code=exc.status_code,
        content=payload,
        headers=exc.headers,
    )


async def validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return structured 422 validation errors without exposing internal objects."""
    sanitized_errors = [
        {
            "loc": [str(part) for part in err.get("loc", ())],
            "msg": str(err.get("msg", "Invalid value.")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=build_error_payload(
            error_code="validation_error",
            message="Request validation failed.",
            extra={"errors": sanitized_errors},
        ),
    )


async def sqlalchemy_exception_handler(
    _request: Request,
    exc: SQLAlchemyError,
) -> JSONResponse:
    """Log database errors server-side and return a safe 503 response."""
    logger.exception("Unhandled SQLAlchemy error during request: %s", exc.__class__.__name__)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=build_error_payload(
            error_code="database_error",
            message="A database error occurred. Please try again later.",
        ),
    )


async def unhandled_exception_handler(
    _request: Request,
    _exc: Exception,
) -> JSONResponse:
    """Log unexpected errors server-side and hide internal tracebacks from clients."""
    logger.exception("Unhandled server exception")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=build_error_payload(
            error_code="internal_server_error",
            message="An unexpected internal error occurred.",
        ),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers on the FastAPI application."""
    app.add_exception_handler(HTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(SQLAlchemyError, sqlalchemy_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_exception_handler)
