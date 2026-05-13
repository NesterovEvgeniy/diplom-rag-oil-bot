import re
from typing import Any


REDACTION_TEXT = "***redacted***"
SECRET_KEY_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|authorization|bearer)\b"
)
SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|authorization)\s*[:=]\s*([^\s,;]+)"
)
BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[a-z0-9._\-+/=]+")


def is_secret_field_name(name: str) -> bool:
    normalized = str(name or "").lower()
    if "token_usage" in normalized:
        return False
    if any(marker in normalized for marker in ("api_key", "apikey", "token", "secret", "password")):
        return True
    return bool(SECRET_KEY_PATTERN.search(normalized))


def redact_text(value: Any, secret_values: list[str] | tuple[str, ...] | None = None) -> str:
    text = str(value or "")
    if not text:
        return ""

    redacted = text
    for secret in secret_values or []:
        secret_text = str(secret or "")
        if len(secret_text) >= 4:
            redacted = redacted.replace(secret_text, REDACTION_TEXT)

    redacted = BEARER_PATTERN.sub(f"bearer {REDACTION_TEXT}", redacted)
    redacted = SECRET_ASSIGNMENT_PATTERN.sub(
        lambda match: f"{match.group(1)}={REDACTION_TEXT}",
        redacted,
    )
    return redacted


def redact_mapping(values: dict[str, Any]) -> dict[str, Any]:
    return {
        key: REDACTION_TEXT if is_secret_field_name(key) else value
        for key, value in values.items()
    }


def safe_error_type(exc: BaseException | None) -> str:
    if exc is None:
        return ""
    return exc.__class__.__name__


def safe_error_message(
    exc: BaseException | str | None,
    secret_values: list[str] | tuple[str, ...] | None = None,
) -> str:
    if exc is None:
        return ""
    return redact_text(str(exc), secret_values=secret_values)


__all__ = [
    "REDACTION_TEXT",
    "is_secret_field_name",
    "redact_mapping",
    "redact_text",
    "safe_error_message",
    "safe_error_type",
]
