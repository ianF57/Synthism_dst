"""Domain exceptions for SynthSim.

Pure-Python error classes with stable machine-readable codes and optional
structured details, with no web-framework dependencies.
"""

from __future__ import annotations

from typing import Any

#: Stable machine-readable error codes.
CODE_BAD_REQUEST = "bad_request"
CODE_VALIDATION_FAILED = "validation_failed"
CODE_NOT_FOUND = "not_found"
CODE_CONFLICT = "conflict"
CODE_PAYLOAD_TOO_LARGE = "payload_too_large"
CODE_ENGINE_UNAVAILABLE = "engine_unavailable"
CODE_INTERNAL = "internal_error"


class AppError(Exception):
    """Base domain error carrying a machine-readable code and optional detail."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail or {}


class NotFound(AppError):
    """Raised when a requested run, trace, or evaluation record does not exist."""

    def __init__(self, what: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(CODE_NOT_FOUND, f"{what} not found", status_code=404, detail=detail)


class Conflict(AppError):
    """Raised on invalid state transitions (e.g., cancelling a finished run)."""

    def __init__(self, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(CODE_CONFLICT, message, status_code=409, detail=detail)


class ValidationFailed(AppError):
    """Raised when simulation inputs fail schema or safety validation."""

    def __init__(self, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(CODE_VALIDATION_FAILED, message, status_code=422, detail=detail)


class TooLarge(AppError):
    """Raised when seed text, upload payload, or item counts exceed hard limits."""

    def __init__(self, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(CODE_PAYLOAD_TOO_LARGE, message, status_code=413, detail=detail)
