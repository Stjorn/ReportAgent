from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent
LOCAL_DIR = PROJECT_ROOT / ".local"
load_dotenv(PROJECT_ROOT / ".env")


def _resource_dir(name: str, default: Path) -> Path:
    """Resolve .env paths from the checkout, even if the service starts elsewhere."""
    return (PROJECT_ROOT / (os.getenv(name) or default)).resolve()


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value")

DB_URI = os.getenv("DB_URI", "")
DB_SCHEMA = os.getenv("DB_SCHEMA", "")

_DEFAULT_INCLUDE_TABLES = [
    "ST_TABLE_D",
    "ST_FIELD_D",
    "ST_PPTN_R",
    "ST_RIVER_R",
    "ST_STBPRP_B",
    "ST_ADDVCD_D",
    "ST_RVFCCH_B",
    "ST_FORECAST_F",
    "ST_HIWRCH_B",
]
INCLUDE_TABLES = [
    item.strip()
    for item in os.getenv("NL2SQL_INCLUDE_TABLES", ",".join(_DEFAULT_INCLUDE_TABLES)).split(",")
    if item.strip()
]

DASHSCOPE_APIKEY = os.getenv("DASHSCOPE_APIKEY", "")
BASE_URL = os.getenv("BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
NL2SQL_MODEL = os.getenv("NL2SQL_MODEL", "qwen3-max")

SERVICE_HOST = os.getenv("NL2SQL_HOST", "127.0.0.1")
SERVICE_PORT = _env_int("NL2SQL_PORT", 8001)
SERVICE_PATH = os.getenv("NL2SQL_PATH", "/nl2sql")
SERVICE_API_KEY = os.getenv("NL2SQL_SERVICE_API_KEY", "")
LLM_TIMEOUT_SECONDS = _env_int("LLM_TIMEOUT_SECONDS", 60)
LLM_MAX_RETRIES = _env_int("LLM_MAX_RETRIES", 2, minimum=0)

DB_CONNECT_TIMEOUT_SECONDS = _env_int("DB_CONNECT_TIMEOUT_SECONDS", 10)
DB_STATEMENT_TIMEOUT_SECONDS = _env_int("DB_STATEMENT_TIMEOUT_SECONDS", 30)
DB_MAX_RESULT_ROWS = _env_int("DB_MAX_RESULT_ROWS", 500)
DB_MAX_SQL_CHARS = _env_int("DB_MAX_SQL_CHARS", 20000)
DB_ENFORCE_READ_ONLY_ACCOUNT = _env_bool("DB_ENFORCE_READ_ONLY_ACCOUNT", True)

CHROMA_DB_DIR = _resource_dir("CHROMA_DB_DIR", LOCAL_DIR / "chroma" / "chroma_db")
LTM_CHROMA_DB_DIR = _resource_dir("LTM_CHROMA_DB_DIR", LOCAL_DIR / "chroma" / "chroma_ltm")
RULES_CHROMA_DB_DIR = _resource_dir("RULES_CHROMA_DB_DIR", LOCAL_DIR / "chroma" / "chroma_rules")
HF_MODEL_DIR = _resource_dir("HF_MODEL_DIR", LOCAL_DIR / "models" / "bge-small-zh")
QWEN_MODEL_DIR = _resource_dir("QWEN_MODEL_DIR", LOCAL_DIR / "models" / "qwen3-0_6b")

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

REDIS_URL = os.getenv("REDIS_URL", "")
MEMORY_TTL_SECONDS = _env_int("NL2SQL_MEMORY_TTL_SECONDS", 1800)
MEMORY_MAX_SESSIONS = _env_int("NL2SQL_MEMORY_MAX_SESSIONS", 256)
MEMORY_MAX_EXCHANGES = _env_int("NL2SQL_MEMORY_MAX_EXCHANGES", 20)
MEMORY_MAX_CHARS = _env_int("NL2SQL_MEMORY_MAX_CHARS", 24000)
MEMORY_LOCK_TIMEOUT_SECONDS = _env_int("NL2SQL_MEMORY_LOCK_TIMEOUT_SECONDS", 360)
SESSION_ID_MAX_LENGTH = _env_int("NL2SQL_SESSION_ID_MAX_LENGTH", 128)

NEO4J_TIMEOUT_SECONDS = _env_int("NEO4J_TIMEOUT_SECONDS", 15)
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "").strip()
GRAPH_NAMESPACE = os.getenv("NEO4J_GRAPH_NAMESPACE", "report-agent").strip() or "report-agent"


def ensure_dirs() -> None:
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    LTM_CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)
    RULES_CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)


def qualify_table_name(table_name: str) -> str:
    if not table_name:
        return table_name
    return table_name if "." in table_name or not DB_SCHEMA else f"{DB_SCHEMA}.{table_name}"


def qualify_column_name(column_name: str) -> str:
    parts = (column_name or "").split(".")
    if len(parts) == 2:
        return f"{DB_SCHEMA}.{parts[0]}.{parts[1]}" if DB_SCHEMA else column_name
    if len(parts) >= 3:
        return f"{parts[0]}.{parts[1]}.{parts[2]}"
    return column_name
