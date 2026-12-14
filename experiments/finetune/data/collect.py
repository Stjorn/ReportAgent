from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from experiments.common import load_tools, read_json_or_jsonl, write_jsonl
from experiments.evaluation.executor import execute_read_only, results_equal
from NL2SQL.config.settings import DB_URI
from NL2SQL.prompts import build_stable_system_prompt
from NL2SQL.runtime_context import build_hidden_system_context
from NL2SQL.schema_cache import get_schema


def _tool_arguments(tool_input: Any) -> dict[str, Any]:
    if isinstance(tool_input, dict):
        return tool_input
    if isinstance(tool_input, str):
        try:
            decoded = json.loads(tool_input)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            pass
        return {"input": tool_input}
    return {"input": tool_input}


def build_messages(
    system_content: str,
    question: str,
    intermediate_steps: list[Any],
    final_output: str,
    *,
    now: datetime | None = None,
    trace_id: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Convert LangChain steps to Qwen/OpenAI tool-call messages in real order."""

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_content},
        {
            "role": "system",
            "content": build_hidden_system_context(timezone="Asia/Shanghai", now=now),
        },
        {"role": "user", "content": question},
    ]
    final_sql: str | None = None

    for index, (action, observation) in enumerate(intermediate_steps):
        tool_name = str(getattr(action, "tool", ""))
        arguments = _tool_arguments(getattr(action, "tool_input", {}))
        call_id = f"call_{index:03d}_{trace_id or uuid.uuid4().hex[:8]}"
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }],
        })
        messages.append({
            "role": "tool",
            "content": "" if observation is None else str(observation),
            "tool_call_id": call_id,
            "name": tool_name,
        })
        if tool_name == "execute_sql":
            sql = arguments.get("sql")
            if isinstance(sql, str) and sql.strip():
                final_sql = sql.strip()

    messages.append({"role": "assistant", "content": str(final_output)})
    return messages, final_sql


def _system_content() -> str:
    return build_stable_system_prompt(get_schema())


def validate_trace(
    engine: Any,
    final_sql: str | None,
    *,
    expected_sql: str | None,
    allow_empty: bool,
    require_rules_call: bool,
    tool_names: list[str],
) -> tuple[bool, str, dict[str, Any]]:
    if not final_sql:
        return False, "missing_execute_sql", {}
    execute_positions = [i for i, name in enumerate(tool_names) if name == "execute_sql"]
    field_positions = [i for i, name in enumerate(tool_names) if name == "retrieve_field_docs"]
    rule_positions = [i for i, name in enumerate(tool_names) if name == "retrieve_rules_docs"]
    if not field_positions or field_positions[0] > execute_positions[0]:
        return False, "field_docs_not_called_before_sql", {}
    if require_rules_call and not rule_positions:
        return False, "missing_retrieve_rules_docs", {}
    if require_rules_call and rule_positions[-1] < execute_positions[-1]:
        return False, "rules_called_before_final_sql", {}

    candidate = execute_read_only(engine, final_sql)
    details: dict[str, Any] = {
        "candidate_rows": len(candidate.rows) if candidate.succeeded else None,
        "candidate_error": candidate.error,
    }
    if not candidate.succeeded:
        return False, "sql_execution_failed", details
    if not allow_empty and not candidate.rows:
        return False, "empty_result", details
    if candidate.rows and all(all(value is None for value in row) for row in candidate.rows):
        return False, "all_null_result", details

    if expected_sql:
        expected = execute_read_only(engine, expected_sql)
        equal, reason = results_equal(candidate, expected)
        details["expected_rows"] = len(expected.rows) if expected.succeeded else None
        if not equal:
            return False, reason, details
    return True, "accepted", details


def collect(
    seeds_path: Path,
    accepted_path: Path,
    rejected_path: Path,
    *,
    limit: int | None,
    allow_empty: bool,
    require_rules_call: bool,
) -> dict[str, int]:
    if not DB_URI:
        raise RuntimeError("DB_URI 未配置")

    from NL2SQL.agent import invoke_detailed

    seeds = read_json_or_jsonl(seeds_path)
    if limit is not None:
        seeds = seeds[:limit]
    tools = load_tools()
    system_content = _system_content()
    engine = create_engine(DB_URI)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for index, seed in enumerate(seeds, 1):
        question = seed.get("question")
        seed_id = str(seed.get("id") or f"seed_{index:06d}")
        if not isinstance(question, str) or not question.strip():
            rejected.append({"id": seed_id, "reason": "invalid_question", "seed": seed})
            continue

        print(f"[{index}/{len(seeds)}] {seed_id}: {question}")
        started = time.perf_counter()
        try:
            result = invoke_detailed(
                question.strip(),
                session_id=f"teacher-data:{seed_id}:{uuid.uuid4().hex}",
                max_history=0,
            )
            messages, final_sql = build_messages(
                system_content,
                question.strip(),
                result.get("intermediate_steps", []),
                result.get("output", ""),
            )
            tool_names = [
                message.get("name", "")
                for message in messages
                if message.get("role") == "tool"
            ]
            valid, reason, validation = validate_trace(
                engine,
                final_sql,
                expected_sql=seed.get("expected_sql"),
                allow_empty=allow_empty or bool(seed.get("allow_empty", False)),
                require_rules_call=require_rules_call,
                tool_names=tool_names,
            )
            record = {
                "id": seed_id,
                "conversation": messages,
                "tools": tools,
                "metadata": {
                    "question": question.strip(),
                    "final_sql": final_sql,
                    "tags": seed.get("tags", []),
                    "schema_snapshot": seed.get("schema_snapshot", "current"),
                    "teacher_latency_ms": round(
                        (time.perf_counter() - started) * 1000, 3
                    ),
                    "validation": validation,
                },
            }
            if valid:
                accepted.append(record)
            else:
                rejected.append({"id": seed_id, "reason": reason, "record": record})
            print(f"  {reason}")
        except Exception as exc:
            rejected.append({
                "id": seed_id,
                "reason": "agent_exception",
                "error": f"{exc.__class__.__name__}: {exc}",
                "seed": seed,
            })
            print(f"  agent_exception: {exc}")

    write_jsonl(accepted_path, accepted)
    write_jsonl(rejected_path, rejected)
    return {"input": len(seeds), "accepted": len(accepted), "rejected": len(rejected)}


def main() -> None:
    parser = argparse.ArgumentParser(description="采集并验证 NL2SQL teacher traces")
    parser.add_argument("--seeds", required=True, type=Path)
    parser.add_argument("--accepted", required=True, type=Path)
    parser.add_argument("--rejected", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument("--no-require-rules", action="store_true")
    args = parser.parse_args()
    stats = collect(
        args.seeds,
        args.accepted,
        args.rejected,
        limit=args.limit,
        allow_empty=args.allow_empty,
        require_rules_call=not args.no_require_rules,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
