import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from sqlalchemy import create_engine

from experiments.evaluation.baseline import summarize
from experiments.evaluation.executor import (
    QueryExecution,
    execute_read_only,
    results_equal,
    validate_read_only_sql,
)
from experiments.evaluation.models import load_eval_cases


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        with self.engine.begin() as connection:
            connection.exec_driver_sql("CREATE TABLE readings (station TEXT, value REAL)")
            connection.exec_driver_sql(
                "INSERT INTO readings VALUES ('A', 1.0), ('B', 2.0), ('B', 2.0)"
            )

    def test_unordered_comparison_preserves_duplicates(self):
        actual = execute_read_only(
            self.engine, "SELECT station, value FROM readings ORDER BY station DESC"
        )
        expected = execute_read_only(
            self.engine, "SELECT station, value FROM readings ORDER BY station ASC"
        )
        self.assertTrue(results_equal(actual, expected)[0])
        self.assertFalse(results_equal(actual, expected, ordered=True)[0])

    def test_numeric_tolerance(self):
        actual = execute_read_only(self.engine, "SELECT 1.0000001")
        expected = execute_read_only(self.engine, "SELECT 1.0000002")
        self.assertTrue(
            results_equal(
                actual,
                expected,
                numeric_tolerance=1e-5,
                compare_column_names=False,
            )[0]
        )

    def test_rejects_writes_and_multiple_statements(self):
        for sql in (
            "DELETE FROM readings",
            "SELECT * INTO copied FROM readings",
            "SELECT * FROM readings; DROP TABLE readings",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ValueError):
                    validate_read_only_sql(sql)

    def test_absolute_tolerance_and_exact_large_values(self):
        def value(x):
            return QueryExecution(["v"], [(x,)], 0)

        for ordered in (True, False):
            for a, b, tolerance, match in (
                (1.00000049, 1.00000051, 1e-6, True),
                (Decimal("1.000001"), 1, 1e-6, True),
                (1.00000101, 1, 1e-6, False),
                (2**53, 2**53 + 1, 0, False),
                (Decimal("10000000000000000.01"), 10**16, 1e-6, False),
            ):
                with self.subTest(a=a, b=b, ordered=ordered):
                    correct, _ = results_equal(
                        value(a), value(b), ordered=ordered, numeric_tolerance=tolerance
                    )
                    self.assertEqual(correct, match)

    def test_unordered_tolerance_matches_each_reference_only_once(self):
        def values(*rows):
            return QueryExecution(["station", "x", "y"], [("A", *r) for r in rows], 0)

        expected = values((0, 0), (1, 2))
        actual = values((0, 1), (1, 0))
        self.assertTrue(results_equal(actual, expected, numeric_tolerance=1)[0])
        self.assertFalse(results_equal(actual, expected, ordered=True, numeric_tolerance=1)[0])
        repeated = values((0, 0), (0, 0))
        self.assertFalse(results_equal(repeated, expected, numeric_tolerance=1)[0])

    def test_rejects_external_access_and_unauthorized_tables(self):
        with self.assertRaises(ValueError):
            validate_read_only_sql("SELECT * FROM OPENROWSET('x', 'y', 'z')")
        with self.assertRaisesRegex(ValueError, "未授权表"):
            validate_read_only_sql(
                "SELECT * FROM dbo.secret_table",
                allowed_tables=["ST_RIVER_R"],
                default_schema="dbo",
            )

    def test_allows_cte_and_keywords_inside_string_literals(self):
        sql = (
            "WITH ranked AS (SELECT STCD FROM dbo.ST_RIVER_R) "
            "SELECT STCD, 'delete is text' AS note FROM ranked"
        )
        self.assertEqual(
            validate_read_only_sql(
                sql,
                allowed_tables=["ST_RIVER_R"],
                default_schema="dbo",
            ),
            sql,
        )

    def test_load_eval_cases_validates_duplicate_ids(self):
        content = (
            '{"id":"a","question":"q","expected_sql":"SELECT 1"}\n'
            '{"id":"a","question":"q2","expected_sql":"SELECT 2"}\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重复 id"):
                load_eval_cases(path)

    def test_summary_reports_stratified_accuracy(self):
        summary = summarize(
            [
                {"correct": True, "reason": "match", "latency_ms": 10, "tool_call_count": 2, "tags": ["join"]},
                {"correct": False, "reason": "mismatch", "latency_ms": 20, "tool_call_count": 1, "tags": ["join", "time"]},
            ]
        )
        self.assertEqual(summary["by_tag"]["join"]["execution_accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
