"""Structured JSON logging with request correlation IDs and PII masking."""

import contextvars
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

# Patterns to prevent accidental leakage of sensitive identifiers into logs
_PII_PATTERNS = [
    (re.compile(r"\b\d{12,19}\b"), "[MASKED_ACCOUNT_OR_CARD]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[MASKED_PAN]"),
    (re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"), "[MASKED_EMAIL]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1[MASKED_TOKEN]"),
]


def mask_sensitive_text(text: str) -> str:
    """Redact potential un-tokenized account numbers, PANs, emails, or bearer tokens."""
    masked = text
    for pattern, replacement in _PII_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON with PII masking."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "message": mask_sensitive_text(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = mask_sensitive_text(self.formatException(record.exc_info))
        if hasattr(record, "extra_fields") and isinstance(record.extra_fields, dict):
            safe_extra = {
                k: mask_sensitive_text(str(v)) if isinstance(v, str) else v
                for k, v in record.extra_fields.items()
            }
            payload.update(safe_extra)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for structured JSON output."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.handlers.clear()
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
