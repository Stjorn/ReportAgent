from __future__ import annotations

import datetime as dt
import decimal
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from NL2SQL.sql_safety import validate_read_only_sql


@dataclass
class QueryExecution:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    elapsed_ms: float
    error: str | None = None
    truncated: bool = False

    @property
    def succeeded(self) -> bool:
        return self.error is None


def execute_read_only(
    bind: Engine | Connection,
    sql: str,
    *,
    max_rows: int = 10000,
) -> QueryExecution:
    """Execute one validated query and retain raw columns/rows for comparison."""

    import time

    started = time.perf_counter()
    try:
        safe_sql = validate_read_only_sql(sql)
        owns_connection = isinstance(bind, Engine)
        connection = bind.connect() if owns_connection else bind
        try:
            result = connection.execute(text(safe_sql))
            fetched = result.fetchmany(max_rows + 1)
            truncated = len(fetched) > max_rows
            rows = [tuple(row) for row in fetched[:max_rows]]
            columns = list(result.keys())
        finally:
            if owns_connection:
                connection.close()
        return QueryExecution(
            columns=columns,
            rows=rows,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            truncated=truncated,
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
    compare_column_names: bool = True,
) -> tuple[bool, str]:
    """Compare result sets while preserving duplicate rows."""

    if not actual.succeeded:
        return False, f"candidate_error: {actual.error}"
    if not expected.succeeded:
        return False, f"expected_sql_error: {expected.error}"
    if actual.truncated or expected.truncated:
        return False, "result_truncated"
    if len(actual.columns) != len(expected.columns):
        return False, (
            f"column_count_mismatch: candidate={len(actual.columns)}, "
            f"expected={len(expected.columns)}"
        )
    if compare_column_names:
        actual_columns = [str(item).strip().casefold() for item in actual.columns]
        expected_columns = [str(item).strip().casefold() for item in expected.columns]
        if actual_columns != expected_columns:
            return False, "column_names_mismatch"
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
