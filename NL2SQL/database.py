"""Shared SQLAlchemy engine construction for runtime and maintenance commands."""

from __future__ import annotations

from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url

from NL2SQL.config.settings import (
    DB_CONNECT_TIMEOUT_SECONDS,
    DB_STATEMENT_TIMEOUT_SECONDS,
    DB_URI,
)


def _connect_args(uri: str) -> dict[str, Any]:
    backend = make_url(uri).get_backend_name()
    if backend == "mssql":
        return {"timeout": DB_CONNECT_TIMEOUT_SECONDS}
    if backend in {"mysql", "mariadb", "postgresql"}:
        return {"connect_timeout": DB_CONNECT_TIMEOUT_SECONDS}
    if backend == "sqlite":
        return {"timeout": DB_CONNECT_TIMEOUT_SECONDS}
    return {}


def create_database_engine(uri: str | None = None) -> Engine:
    """Create a pooled engine with bounded connection and statement execution."""

    database_uri = (uri or DB_URI).strip()
    if not database_uri:
        raise RuntimeError("DB_URI 未配置")
    engine = create_engine(
        database_uri,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args=_connect_args(database_uri),
    )

    @event.listens_for(engine, "before_cursor_execute")
    def _set_statement_timeout(conn, cursor, statement, parameters, context, executemany):
        if hasattr(cursor, "timeout"):
            cursor.timeout = DB_STATEMENT_TIMEOUT_SECONDS

    return engine
