from __future__ import annotations

import datetime as dt
import decimal
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

from sqlalchemy import text
from sqlalchemy.engine import Engine


_LEADING_COMMENTS = re.compile(
    r"\A(?:\s+|--[^\r\n]*(?:\r?\n|\Z)|/\*.*?\*/)*",
    flags=re.DOTALL,
)
_READ_ONLY_START = re.compile(r"\A(?:SELECT|WITH)\b", flags=re.IGNORECASE)
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|EXEC(?:UTE)?|"
    r"GRANT|REVOKE|BACKUP|RESTORE|DBCC|INTO)\b",
    flags=re.IGNORECASE,
)


@dataclass
class QueryExecution:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    elapsed_ms: float
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


def validate_read_only_sql(sql: str) -> str:
    """Reject non-query and obvious multi-statement SQL before execution."""

    candidate = _LEADING_COMMENTS.sub("", sql or "").strip()
    if not candidate:
        raise ValueError("SQL 为空")
    if not _READ_ONLY_START.match(candidate):
        raise ValueError("评测执行器只允许 SELECT 或 WITH 查询")

    without_trailing_semicolon = candidate[:-1].rstrip() if candidate.endswith(";") else candidate
    if ";" in without_trailing_semicolon:
        raise ValueError("评测执行器不允许多条 SQL")
    if _FORBIDDEN_KEYWORDS.search(without_trailing_semicolon):
        raise ValueError("SQL 包含评测执行器禁止的写入或管理关键字")
    return candidate


def execute_read_only(engine: Engine, sql: str) -> QueryExecution:
    """Execute one validated query and retain raw columns/rows for comparison."""

    import time

    started = time.perf_counter()
    try:
        safe_sql = validate_read_only_sql(sql)
        with engine.connect() as connection:
            result = connection.execute(text(safe_sql))
            rows = [tuple(row) for row in result.fetchall()]
            columns = list(result.keys())
        return QueryExecution(
            columns=columns,
            rows=rows,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    except Exception as exc:
        return QueryExecution(
            columns=[],
            rows=[],
            elapsed_ms=(time.perf_counter() - started) * 1000,
            error=f"{exc.__class__.__name__}: {exc}",
        )


def _canonical_scalar(value: Any, tolerance: float) -> Any:
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, decimal.Decimal)):
        number = float(value)
        if math.isnan(number):
            return ("number", "nan")
        if math.isinf(number):
            return ("number", "inf" if number > 0 else "-inf")
        if tolerance > 0:
            return ("number", round(number / tolerance))
        return ("number", number)
    if isinstance(value, dt.datetime):
        return ("datetime", value.isoformat(sep=" "))
    if isinstance(value, (dt.date, dt.time)):
        return (value.__class__.__name__, value.isoformat())
    if isinstance(value, bytes):
        return ("bytes", value.hex())
    return ("text", str(value).rstrip())


def _canonical_rows(
    rows: Iterable[tuple[Any, ...]], tolerance: float
) -> list[tuple[Any, ...]]:
    return [
        tuple(_canonical_scalar(value, tolerance) for value in row)
        for row in rows
    ]


def results_equal(
    actual: QueryExecution,
    expected: QueryExecution,
    *,
    ordered: bool = False,
    numeric_tolerance: float = 1e-6,
) -> tuple[bool, str]:
    """Compare result sets while preserving duplicate rows."""

    if not actual.succeeded:
        return False, f"candidate_error: {actual.error}"
    if not expected.succeeded:
        return False, f"expected_sql_error: {expected.error}"
    if len(actual.columns) != len(expected.columns):
        return False, (
            f"column_count_mismatch: candidate={len(actual.columns)}, "
            f"expected={len(expected.columns)}"
        )
    if len(actual.rows) != len(expected.rows):
        return False, (
            f"row_count_mismatch: candidate={len(actual.rows)}, "
            f"expected={len(expected.rows)}"
        )

    actual_rows = _canonical_rows(actual.rows, numeric_tolerance)
    expected_rows = _canonical_rows(expected.rows, numeric_tolerance)
    equal = (
        actual_rows == expected_rows
        if ordered
        else Counter(actual_rows) == Counter(expected_rows)
    )
    return equal, "match" if equal else "result_values_mismatch"
