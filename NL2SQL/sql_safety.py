from __future__ import annotations

import re
from collections.abc import Iterable

_LEADING_COMMENTS = re.compile(
    r"\A(?:\s+|--[^\r\n]*(?:\r?\n|\Z)|/\*.*?\*/)*",
    flags=re.DOTALL,
)
_READ_ONLY_START = re.compile(r"\A(?:SELECT|WITH)\b", flags=re.IGNORECASE)
_FORBIDDEN = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|EXEC(?:UTE)?|"
    r"GRANT|REVOKE|BACKUP|RESTORE|DBCC|INTO|USE|DENY|KILL|SHUTDOWN|WAITFOR|"
    r"OPENROWSET|OPENQUERY|OPENDATASOURCE|BULK|LOAD_FILE|SLEEP|BENCHMARK|PG_SLEEP)\b",
    flags=re.IGNORECASE,
)
_TABLE_REFERENCE = re.compile(
    r"\b(?:FROM|JOIN)\s+((?:\[[^\]]+\]|[A-Za-z0-9_]+)(?:\.(?:\[[^\]]+\]|[A-Za-z0-9_]+))?)",
    flags=re.IGNORECASE,
)
_CTE_NAME = re.compile(
    r"(?:\bWITH|,)\s*(\[[^\]]+\]|[A-Za-z0-9_]+)\s+AS\s*\(",
    flags=re.IGNORECASE,
)


def _without_literals_and_comments(sql: str) -> str:
    output: list[str] = []
    index = 0
    length = len(sql)
    while index < length:
        current = sql[index]
        following = sql[index + 1] if index + 1 < length else ""
        if current == "'":
            output.append(" ")
            index += 1
            while index < length:
                if sql[index] == "'" and index + 1 < length and sql[index + 1] == "'":
                    index += 2
                    continue
                if sql[index] == "'":
                    index += 1
                    break
                index += 1
            continue
        if current == "-" and following == "-":
            end = sql.find("\n", index + 2)
            index = length if end < 0 else end + 1
            output.append("\n")
            continue
        if current == "/" and following == "*":
            end = sql.find("*/", index + 2)
            if end < 0:
                raise ValueError("SQL 包含未闭合的块注释")
            index = end + 2
            output.append(" ")
            continue
        output.append(current)
        index += 1
    return "".join(output)


def _normalize_identifier(identifier: str) -> str:
    return identifier.replace("[", "").replace("]", "").strip().upper()


def _validate_with_sqlglot(
    candidate: str,
    allowed_tables: set[str] | None,
    default_schema: str,
) -> None:
    try:
        import sqlglot
        from sqlglot import expressions as exp
    except ImportError:
        return

    try:
        statements = sqlglot.parse(candidate, read="tsql")
    except Exception as exc:
        raise ValueError(f"SQL 解析失败: {exc}") from exc
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("只允许执行一条 SQL 查询")
    statement = statements[0]
    if not isinstance(statement, exp.Query):
        raise ValueError("只允许 SELECT、WITH 或集合查询")

    forbidden_types = tuple(
        expression_type
        for name in (
            "Insert", "Update", "Delete", "Merge", "Drop", "Alter", "Create",
            "Command", "Transaction", "Grant", "Revoke", "Into", "Copy",
        )
        if (expression_type := getattr(exp, name, None)) is not None
    )
    if forbidden_types and any(isinstance(node, forbidden_types) for node in statement.walk()):
        raise ValueError("SQL AST 包含写入、管理或外部访问操作")

    if allowed_tables is None:
        return
    cte_names = {
        _normalize_identifier(cte.alias_or_name)
        for cte in statement.find_all(exp.CTE)
        if cte.alias_or_name
    }
    for table in statement.find_all(exp.Table):
        name = _normalize_identifier(table.name)
        if name in cte_names:
            continue
        schema = _normalize_identifier(table.db or default_schema)
        qualified = f"{schema}.{name}" if schema else name
        if name not in allowed_tables and qualified not in allowed_tables:
            raise ValueError(f"SQL 引用了未授权表: {qualified}")


def validate_read_only_sql(
    sql: str,
    *,
    allowed_tables: Iterable[str] | None = None,
    default_schema: str = "",
    max_chars: int = 20000,
) -> str:
    """Validate one read-only query with lexical and, when available, AST checks."""

    candidate = _LEADING_COMMENTS.sub("", sql or "").strip()
    if not candidate:
        raise ValueError("SQL 为空")
    if len(candidate) > max_chars:
        raise ValueError(f"SQL 长度超过限制: {max_chars}")
    if not _READ_ONLY_START.match(candidate):
        raise ValueError("只允许 SELECT 或 WITH 查询")

    lexical = _without_literals_and_comments(candidate)
    without_trailing = lexical.rstrip()
    if without_trailing.endswith(";"):
        without_trailing = without_trailing[:-1].rstrip()
    if ";" in without_trailing:
        raise ValueError("不允许多条 SQL")
    if _FORBIDDEN.search(without_trailing):
        raise ValueError("SQL 包含禁止的写入、管理或外部访问关键字")

    normalized_allowed = None
    if allowed_tables is not None:
        normalized_allowed = {_normalize_identifier(item) for item in allowed_tables}
        normalized_allowed.update(
            f"{_normalize_identifier(default_schema)}.{item}"
            for item in tuple(normalized_allowed)
            if "." not in item and default_schema
        )
        # Conservative table check remains active if sqlglot is unavailable.
        cte_names = {
            _normalize_identifier(match.group(1))
            for match in _CTE_NAME.finditer(without_trailing)
        }
        for raw_table in _TABLE_REFERENCE.findall(without_trailing):
            table = _normalize_identifier(raw_table)
            basename = table.rsplit(".", 1)[-1]
            if basename in cte_names:
                continue
            if table not in normalized_allowed and basename not in normalized_allowed:
                raise ValueError(f"SQL 引用了未授权表: {table}")

    _validate_with_sqlglot(candidate, normalized_allowed, default_schema)
    return candidate
