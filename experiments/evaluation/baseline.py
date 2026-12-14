from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from experiments.evaluation.executor import execute_read_only, results_equal
from experiments.evaluation.models import EvalCase, load_eval_cases
from NL2SQL.config.settings import DB_URI


def _extract_tool_data(
    intermediate_steps: list[Any],
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    calls: list[dict[str, Any]] = []
    final_sql: str | None = None
    failure: str | None = "missing_execute_sql_call"
    for action, observation in intermediate_steps:
        tool_name = str(getattr(action, "tool", ""))
        tool_input = getattr(action, "tool_input", None)
        calls.append({
            "name": tool_name,
            "input": tool_input,
            "observation_preview": str(observation)[:1000],
        })
        if tool_name == "execute_sql":
            if isinstance(tool_input, dict):
                sql = tool_input.get("sql")
            else:
                sql = tool_input
            # A failed or malformed last attempt supersedes earlier successes.
            final_sql = sql.strip() if isinstance(sql, str) else None
            if not final_sql:
                failure = "invalid_execute_sql_input"
                continue
            try:
                result = json.loads(observation) if isinstance(observation, str) else observation
            except json.JSONDecodeError:
                result = None
            if not isinstance(result, dict) or result.get("status") not in ("ok", "empty"):
                failure = "execute_sql_failed"
            elif result.get("truncated"):
                failure = "result_truncated"
            else:
                failure = None
    return calls, final_sql, failure


def evaluate_case(case: EvalCase, engine: Any, invoke_detailed: Any) -> dict[str, Any]:
    started = time.perf_counter()
    session_id = f"eval:{case.id}"
    try:
        agent_result = invoke_detailed(
            case.question,
            session_id=session_id,
            max_history=0,
        )
        agent_error = None
    except Exception as exc:
        agent_result = {}
        agent_error = f"{exc.__class__.__name__}: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000

    tool_calls, generated_sql, failure = _extract_tool_data(
        agent_result.get("intermediate_steps", [])
    )
    candidate_execution = expected_execution = None
    if agent_error or failure:
        correct = False
        reason = f"agent_error: {agent_error}" if agent_error else failure
    else:
        isolation = os.getenv("NL2SQL_EVAL_ISOLATION_LEVEL", "REPEATABLE READ")
        connection = engine.connect()
        try:
            try:
                connection = connection.execution_options(isolation_level=isolation)
            except Exception:
                # Some local test dialects expose a smaller isolation-level set.
                pass
            transaction = connection.begin()
            try:
                candidate_execution = execute_read_only(connection, generated_sql)
                expected_execution = execute_read_only(connection, case.expected_sql)
            finally:
                transaction.rollback()
        finally:
            connection.close()
        correct, reason = results_equal(
            candidate_execution,
            expected_execution,
            ordered=case.ordered,
            numeric_tolerance=case.numeric_tolerance,
            compare_column_names=case.compare_column_names,
        )

    return {
        "id": case.id,
        "question": case.question,
        "tags": list(case.tags),
        "correct": correct,
        "reason": reason,
        "latency_ms": round(latency_ms, 3),
        "tool_call_count": len(tool_calls),
        "tool_calls": tool_calls,
        "generated_sql": generated_sql,
        "expected_sql": case.expected_sql,
        "candidate_row_count": (
            len(candidate_execution.rows) if candidate_execution else None
        ),
        "expected_row_count": (
            len(expected_execution.rows) if expected_execution and expected_execution.succeeded else None
        ),
        "final_output": agent_result.get("output"),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [item["latency_ms"] for item in results]
    call_counts = [item["tool_call_count"] for item in results]
    correct_count = sum(bool(item["correct"]) for item in results)
    reasons = Counter(item["reason"] for item in results if not item["correct"])
    tags = sorted({tag for item in results for tag in item.get("tags", [])})
    by_tag = {}
    for tag in tags:
        tagged = [item for item in results if tag in item.get("tags", [])]
        by_tag[tag] = {
            "total": len(tagged),
            "correct": sum(bool(item["correct"]) for item in tagged),
            "execution_accuracy": (
                sum(bool(item["correct"]) for item in tagged) / len(tagged)
                if tagged else 0.0
            ),
        }
    return {
        "total": len(results),
        "correct": correct_count,
        "execution_accuracy": correct_count / len(results) if results else 0.0,
        "average_latency_ms": statistics.fmean(latencies) if latencies else 0.0,
        "median_latency_ms": statistics.median(latencies) if latencies else 0.0,
        "average_tool_calls": statistics.fmean(call_counts) if call_counts else 0.0,
        "failure_reasons": dict(reasons),
        "by_tag": by_tag,
    }


def run_baseline(
    dataset: Path,
    output: Path,
    limit: int | None = None,
    *,
    minimum_cases: int = 50,
) -> dict[str, Any]:
    if not DB_URI:
        raise RuntimeError("DB_URI 未配置，无法运行 execution accuracy 评测")

    # Heavy agent/model imports are intentionally delayed so dataset validation and
    # executor unit tests can run without loading Chroma, BGE, Neo4j, or the LLM.
    from NL2SQL.agent import invoke_detailed

    cases = load_eval_cases(dataset)
    if limit is not None:
        cases = cases[:limit]
    if len(cases) < minimum_cases:
        raise ValueError(
            f"评测集只有 {len(cases)} 条，低于可信基线要求 {minimum_cases} 条；"
            "冒烟测试请显式传 --minimum-cases 1"
        )
    engine = create_engine(DB_URI)

    results = []
    for index, case in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {case.id}: {case.question}")
        result = evaluate_case(case, engine, invoke_detailed)
        results.append(result)
        print(f"  correct={result['correct']} reason={result['reason']}")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset.resolve()),
        "summary": summarize(results),
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 NL2SQL teacher baseline 评测")
    parser.add_argument("--dataset", required=True, type=Path, help="JSONL 评测集")
    parser.add_argument("--output", required=True, type=Path, help="评测报告 JSON")
    parser.add_argument("--limit", type=int, default=None, help="只运行前 N 条")
    parser.add_argument("--minimum-cases", type=int, default=50)
    args = parser.parse_args()
    report = run_baseline(
        args.dataset,
        args.output,
        args.limit,
        minimum_cases=args.minimum_cases,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
