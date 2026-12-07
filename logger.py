import json
import logging
import os
import re
from pathlib import Path
from datetime import datetime, timezone

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "agent.log"

_SENSITIVE_KEYS = {
    "api_key",
    "gemini_api_key",
    "token",
    "password",
    "secret",
    "authorization",
}


def sanitize_text(text: str) -> str:
    """Redact API keys, bearer tokens, and recognizable key patterns from text."""
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]+", "Bearer [REDACTED]", text)
    text = re.sub(r"\b(?:AIza|AQ\.)[A-Za-z0-9._\-]+\b", "[REDACTED]", text)
    return text


def sanitize_data(value):
    """Recursively redact sensitive fields before writing to logs."""
    if isinstance(value, dict):
        sanitized = {}
        for k, v in value.items():
            if isinstance(k, str) and k.lower() in _SENSITIVE_KEYS:
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = sanitize_data(v)
        return sanitized
    if isinstance(value, list):
        return [sanitize_data(item) for item in value]
    if isinstance(value, str):
        return sanitize_text(value)
    return value


def get_logger() -> logging.Logger:
    """Return a configured logger that writes structured tool logs to logs/agent.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tool_agent")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


def log_tool_execution(
    tool_name: str,
    inputs: dict,
    output: dict,
    duration_ms: float,
    status: str,
    log_file: Path | None = None,
) -> None:
    """Log every attempted tool call with sanitized inputs, output/error, duration, and status."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tool_name": tool_name,
        "inputs": sanitize_data(inputs),
        "output": sanitize_data(output),
        "duration_ms": round(duration_ms, 2),
        "status": status,
    }
    line = json.dumps(entry, ensure_ascii=False, default=str)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    else:
        get_logger().info(line)
