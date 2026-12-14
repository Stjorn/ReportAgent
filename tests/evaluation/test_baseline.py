import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine

from experiments.evaluation import student_baseline
from experiments.evaluation.baseline import evaluate_case
from experiments.evaluation.models import EvalCase

SQL = "SELECT 3 AS v"


def step(sql, observation):
    return SimpleNamespace(tool="execute_sql", tool_input={"sql": sql}), observation


@pytest.mark.parametrize(
    ("last", "reason"),
    [
        (step(SQL, '{"status":"error"}'), "execute_sql_failed"),
        (step(SQL, "工具执行错误: TimeoutError"), "execute_sql_failed"),
        (step(" ", {"status": "error"}), "invalid_execute_sql_input"),
        (step(SQL, {"status": "ok", "truncated": True}), "result_truncated"),
    ],
)
def test_final_failure_is_not_replayed_or_replaced_by_an_earlier_success(last, reason):
    engine = Mock()
    invoke = Mock(return_value={"intermediate_steps": [step(SQL, {"status": "ok"}), last]})
    result = evaluate_case(EvalCase("a", "query", SQL), engine, invoke)
    assert not result["correct"]
    assert result["reason"] == reason
    engine.connect.assert_not_called()


@pytest.mark.parametrize(
    ("sql", "status", "expected", "correct"),
    [
        (SQL, "ok", SQL, True),
        (SQL, "ok", "SELECT 4 AS v", False),
        (SQL + " WHERE 1=0", "empty", SQL + " WHERE 1=0", True),
    ],
)
def test_final_success_after_retry_is_scored(sql, status, expected, correct):
    engine = create_engine("sqlite:///:memory:")
    steps = [step("SELECT 2", {"status": "error"}), step(sql, json.dumps({"status": status}))]
    invoke = Mock(return_value={"intermediate_steps": steps})
    try:
        result = evaluate_case(EvalCase("a", "query", expected), engine, invoke)
        assert result["correct"] is correct
        assert result["generated_sql"] == sql
    finally:
        engine.dispose()


def test_student_cli_passes_per_case_session_and_disables_history(tmp_path, monkeypatch):
    dataset = tmp_path / "eval.jsonl"
    output = tmp_path / "report.json"
    dataset.write_text(
        "".join(json.dumps({"id": k, "question": k, "expected_sql": SQL}) + "\n" for k in "ab"),
        encoding="utf8",
    )
    agent = Mock()
    agent.invoke_detailed.return_value = {"intermediate_steps": [step(SQL, {"status": "ok"})]}
    monkeypatch.setattr(student_baseline, "NativeNL2SQLAgent", Mock(return_value=agent))
    monkeypatch.setattr(student_baseline, "DB_URI", "sqlite:///:memory:")
    monkeypatch.setattr(sys, "argv", [
        "student_baseline", "--dataset", str(dataset), "--output", str(output), "--minimum-cases", "2",
    ])
    student_baseline.main()
    calls = agent.invoke_detailed.call_args_list
    assert [c.kwargs["max_history"] for c in calls] == [0, 0]
    assert calls[0].kwargs["session_id"] != calls[1].kwargs["session_id"]
    assert json.loads(output.read_text(encoding="utf8"))["summary"]["correct"] == 2
