import sqlite3

import pytest

from experiments.common import read_json_or_jsonl
from experiments.evaluation.models import load_eval_cases
from experiments.evaluation.offline import DATA_DIR, open_database, run_query


def test_public_splits_are_disjoint_and_have_no_future_labels():
    seen = set()
    for name in ("train", "validation"):
        questions = {}
        for row in read_json_or_jsonl(DATA_DIR / f"{name}.jsonl"):
            assert set(row["metadata"]) == {"source_id", "assistant_index"}
            assert row["conversation"][-1]["role"] == "assistant"
            question = next(m["content"] for m in row["conversation"] if m["role"] == "user")
            assert questions.setdefault(row["metadata"]["source_id"], question) == question
        assert not seen.intersection(questions.values())
        seen.update(questions.values())
    evaluation = load_eval_cases(DATA_DIR / "eval_cases.jsonl")
    assert not seen.intersection(case.question for case in evaluation)
    assert all("expected_result" not in case.metadata for case in evaluation)


def test_reference_queries_use_the_read_only_database():
    cases = load_eval_cases(DATA_DIR / "eval_cases.jsonl")
    with open_database() as db:
        assert db.execute("PRAGMA dbo.foreign_key_check").fetchall() == []
        with pytest.raises(sqlite3.OperationalError):
            db.execute("UPDATE dbo.ST_PPTN_R SET DRP=0")
        results = {case.question: run_query(db, case.expected_sql) for case in cases}
    assert len(results) == 96
    assert sum(not rows for rows in results.values()) == 9
    # Only the two complete stations count: (61.9 + 70.2) / 2 rounds up to 66.1.
    assert next(v for q, v in results.items() if q.startswith("清屿县2025-09-22")) == [(2, 66.1)]
