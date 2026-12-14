from __future__ import annotations

import datetime as dt
import decimal
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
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


def _canonical_scalar(value: Any) -> Any:
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float, decimal.Decimal)):
        # Converting integers or SQL DECIMAL to float loses significant digits.
        number = decimal.Decimal(str(value))
        return number if number.is_finite() else ("nonfinite", str(number))
    if isinstance(value, dt.datetime):
        return ("datetime", value.isoformat(sep=" "))
    if isinstance(value, (dt.date, dt.time)):
        return (value.__class__.__name__, value.isoformat())
    if isinstance(value, bytes):
        return ("bytes", value.hex())
    return ("text", str(value).rstrip())


def _canonical_rows(rows: Iterable[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return [tuple(map(_canonical_scalar, row)) for row in rows]


def _rows_close(a: tuple, b: tuple, tolerance: decimal.Decimal) -> bool:
    return len(a) == len(b) and all(
        x == y or (
            isinstance(x, decimal.Decimal) and isinstance(y, decimal.Decimal)
            and abs(x - y) <= tolerance
        )
        for x, y in zip(a, b, strict=True)
    )


def _numeric_groups(rows: list[tuple]) -> dict[tuple, list[tuple]]:
    groups = defaultdict(list)
    for row in rows:
        key = tuple(None if isinstance(x, decimal.Decimal) else x for x in row)
        groups[key].append(tuple(x for x in row if isinstance(x, decimal.Decimal)))
    return groups


def _match_group(actual: list[tuple], expected: list[tuple], tol: decimal.Decimal) -> bool:
    if len(actual) != len(expected):
        return False
    actual.sort()
    expected.sort()
    if all(_rows_close(a, b, tol) for a, b in zip(actual, expected, strict=True)):
        return True
    if len(actual[0]) <= 1:
        return False

    # With several numeric columns, a greedy match can consume another row's
    # only candidate. Find an augmenting path, narrowing by the first column.
    first = [row[0] for row in expected]
    left, right = {}, {}
    for start in range(len(actual)):
        queue = deque([start])
        via = {}
        while queue:
            i = queue.popleft()
            x = actual[i][0]
            for j in range(bisect_left(first, x - tol), bisect_right(first, x + tol)):
                if j in via or not _rows_close(actual[i], expected[j], tol):
                    continue
                via[j] = i
                if j in right:
                    queue.append(right[j])
                    continue
                while j is not None:
                    i = via[j]
                    right[j] = i
                    j, left[i] = left.get(i), j
                break
            else:
                continue
            break
        else:
            return False
    return True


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

    tolerance = decimal.Decimal(str(numeric_tolerance))
    if not tolerance.is_finite() or tolerance < 0:
        raise ValueError("numeric_tolerance 必须为有限非负数")
    actual_rows = _canonical_rows(actual.rows)
    expected_rows = _canonical_rows(expected.rows)
    with decimal.localcontext() as context:
        context.prec = 80  # retain SQL Server decimal(38, s) digits during subtraction
        if ordered:
            equal = all(
                _rows_close(a, b, tolerance)
                for a, b in zip(actual_rows, expected_rows, strict=True)
            )
        elif not tolerance:
            equal = Counter(actual_rows) == Counter(expected_rows)
        else:
            left = _numeric_groups(actual_rows)
            right = _numeric_groups(expected_rows)
            equal = left.keys() == right.keys() and all(
                _match_group(rows, right[key], tolerance) for key, rows in left.items()
            )
    return equal, "match" if equal else "result_values_mismatch"
