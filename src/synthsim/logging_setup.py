"""Structured logging.

Two formats, chosen by ``LOG_FORMAT``:

``text``
    Human-readable, for a terminal during development.
``json``
    One JSON object per line, for a log shipper in a deployed environment.

Every record carries ``service``, ``environment`` and — when the caller passes
``extra={"run_id": ...}`` — whatever correlation fields the call site supplies.
Secrets are never logged; see :func:`synthsim.config.redacted`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

SERVICE_NAME = "synthsim"

#: Attributes present on every ``LogRecord``; anything else was supplied by the
#: call site via ``extra=`` and is worth emitting in the JSON payload.
_RESERVED: frozenset[str] = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename",
        "funcName", "levelname", "levelno", "lineno", "module", "msecs",
        "message", "msg", "name", "pathname", "process", "processName",
        "relativeCreated", "stack_info", "stacklevel", "thread", "threadName",
        "taskName",
    }
)


class JsonFormatter(logging.Formatter):
    """Render a record as a single line of JSON."""

    def __init__(self, environment: str = "development") -> None:
        super().__init__()
        self.environment = environment

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "service": SERVICE_NAME,
            "environment": self.environment,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            if key in payload:
                continue
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                value = repr(value)
            payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Readable single-line output with any ``extra`` fields appended."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RESERVED and not key.startswith("_")
        }
        if not extras:
            return base
        rendered = " ".join(f"{k}={v!r}" for k, v in sorted(extras.items()))
        return f"{base}  [{rendered}]"


def configure_logging(
    level: str = "INFO", fmt: str = "text", environment: str | None = None
) -> None:
    """Install a single stdout handler on the root logger.

    ``environment`` is passed in rather than read from ``os.environ``: settings
    are loaded by pydantic-settings from ``.env`` as well as the process
    environment, so reading the variable here stamped JSON logs
    ``"environment": "development"`` in a process whose settings said
    production.

    Idempotent: repeated calls (e.g. once per test) replace the handler rather
    than stacking duplicates.
    """
    environment = environment or os.getenv("ENVIRONMENT", "development")
    if fmt == "json":
        formatter: logging.Formatter = JsonFormatter(environment)
    else:
        formatter = TextFormatter()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    for existing in list(root.handlers):
        root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level.upper())
