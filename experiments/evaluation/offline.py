"""Run the shipped reference queries locally, without a model or a business database."""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import sqlglot
from sqlglot import exp

from experiments.evaluation.models import load_eval_cases
from NL2SQL.sql_safety import validate_read_only_sql

DATA_DIR = Path(__file__).resolve().parents[1] / "finetune" / "data"


def _round_numeric(value: float | None, places: int) -> float | None:
    if value is None:
        return None
    # Measurements have at most two decimal places. Remove binary noise before
    # rounding a decimal tie, e.g. 66.05 mm to 66.1 mm.
    return float(Decimal(f"{value:.8f}").quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


@contextmanager
def open_database(path: Path = DATA_DIR / "hydrology.sqlite3"):
    with closing(sqlite3.connect(":memory:", uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS dbo", (path.resolve().as_uri() + "?mode=ro",))
        db.execute("PRAGMA query_only=ON")
        db.create_function("round", 2, _round_numeric, deterministic=True)
        yield db


def run_query(db: sqlite3.Connection, sql: str) -> list[tuple]:
    tables = [row[0] for row in db.execute("SELECT name FROM dbo.sqlite_master WHERE type='table'")]
    query = validate_read_only_sql(sql, allowed_tables=tables, default_schema="dbo")
    parsed = sqlglot.parse_one(query, read="tsql")
    for literal in list(parsed.find_all(exp.National)):
        literal.replace(exp.Literal.string(literal.this))
    return db.execute(parsed.sql(dialect="sqlite")).fetchall()


def main() -> None:
    cases = load_eval_cases(DATA_DIR / "eval_cases.jsonl")
    with open_database() as db:
        empty = sum(not run_query(db, case.expected_sql) for case in cases)
    print(f"成功执行 {len(cases)} 条参考 SQL，其中 {empty} 条结果为空。")


if __name__ == "__main__":
    main()
