import json
import logging
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_STANDARD_LOG_ATTRS: frozenset[str] = frozenset(
    logging.makeLogRecord({}).__dict__.keys()
) | {"message", "asctime"}

_SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "authorization",
        "api_key",
        "plaintext_key",
        "key_hash",
        "pepper",
        "prompt",
        "messages",
        "password",
        "secret",
        "token",
        "access_token",
    }
)


def _sanitize_extra(key: str, value: Any) -> Any:
    if key.lower() in _SENSITIVE_FIELD_NAMES:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): _sanitize_extra(str(k), v) for k, v in value.items()}
    return value


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter with correlation ID and secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_var.get(),
            "message": record.getMessage(),
        }

        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_ATTRS or key.startswith("_"):
                continue
            payload[key] = _sanitize_extra(key, value)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)
