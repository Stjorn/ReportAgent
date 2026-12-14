from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


LLM_TIMEOUT_SECONDS = _env_int("LLM_TIMEOUT_SECONDS", 60)
LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 2, minimum=0)
NL2SQL_CONNECT_TIMEOUT_SECONDS = _env_int("NL2SQL_CONNECT_TIMEOUT_SECONDS", 5)
NL2SQL_READ_TIMEOUT_SECONDS = _env_int("NL2SQL_READ_TIMEOUT_SECONDS", 90)
MAX_REPORT_QUERIES = _env_int("MAX_REPORT_QUERIES", 12)
REPORT_QUERY_CONCURRENCY = _env_int("REPORT_QUERY_CONCURRENCY", 4)
MAX_CHARS_PER_RESULT = _env_int("MAX_CHARS_PER_RESULT", 8000)
MAX_APPENDIX_RESULT_CHARS = _env_int("MAX_APPENDIX_RESULT_CHARS", 1200)
MAX_WEBSOCKET_MESSAGE_CHARS = _env_int("MAX_WEBSOCKET_MESSAGE_CHARS", 10000)
WEBSOCKET_HOST = os.getenv("REPORT_WS_HOST", "localhost")
WEBSOCKET_PORT = _env_int("REPORT_WS_PORT", 8080)
WEBSOCKET_API_KEY = os.getenv("REPORT_WS_API_KEY", "")
