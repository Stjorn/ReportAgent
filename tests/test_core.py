from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import patch

import requests

from report_agent.nodes import nl2sql_node, result_review_node, scheduler_node
from report_agent.report_writer import audit_report, generate_deterministic_fallback
from report_agent.template_planner import (
    TemplateStore,
    extract_request_context,
    plan_template_queries,
)
from report_agent.websocket_protocol import create_initial_state, decode_request, extract_api_key


class ReportPipelineTests(unittest.TestCase):
    def test_all_report_templates_have_real_sections(self):
        templates = {item.template_name: item.content for item in TemplateStore().list_templates()}
        self.assertEqual(set(templates), {"日报", "周报", "月报"})
        self.assertTrue(all("##" in content and len(content) > 100 for content in templates.values()))

    def test_request_context_survives_llm_outage(self):
        with patch("report_agent.template_planner._get_llm_client", side_effect=RuntimeError("offline")):
            context = extract_request_context("生成今天的四川省水情日报")
        self.assertEqual(context["report_type"], "日报")
        self.assertEqual(context["region"], "四川省")
        self.assertRegex(context["time"] or "", r"\d{4}-\d{2}-\d{2}")

    def test_relative_date_cache_refreshes_after_midnight(self):
        goal = "生成今天的四川省水情日报"
        with (
            patch.dict("report_agent.template_planner._REQUEST_PARSE_CACHE", clear=True),
            patch("report_agent.helpers.datetime", wraps=datetime) as clock,
            patch("report_agent.template_planner._get_llm_client", side_effect=RuntimeError) as llm,
        ):
            clock.now.return_value = datetime(2026, 12, 31, 23, 59)
            self.assertEqual(extract_request_context(goal)["time"], "2026-12-31")
            self.assertEqual(extract_request_context(goal)["time"], "2026-12-31")
            self.assertEqual(llm.call_count, 1)

            clock.now.return_value = datetime(2027, 1, 1, 0, 1)
            tomorrow = extract_request_context(goal)
            self.assertEqual(tomorrow["time"], "2027-01-01")
            self.assertIn("2027-01-01", tomorrow["normalized_goal"])

    def test_report_planning_survives_llm_outage(self):
        with patch("report_agent.template_planner._get_llm_client", side_effect=RuntimeError("offline")):
            plan = plan_template_queries("生成今天的四川省水情日报")
        self.assertEqual(plan["template_name"], "日报")
        self.assertTrue(plan["queries"])
        self.assertTrue(plan["warnings"])

    def test_scheduler_batches_independent_queries(self):
        state = create_initial_state("生成日报", "session-1")
        state["plan"] = [f"q{index}" for index in range(6)]
        scheduled = scheduler_node(state)
        self.assertGreater(len(scheduled["current_queries"]), 1)
        self.assertEqual(len(scheduled["plan"]) + len(scheduled["current_queries"]), 6)

    def test_nl2sql_timeout_becomes_reviewable_state(self):
        state = create_initial_state("查询水位", "session-1")
        state.update(
            {
                "meaning": "query",
                "current_query": "查询水位",
                "current_queries": ["查询水位"],
            }
        )
        with patch("report_agent.nodes.requests.post", side_effect=requests.Timeout()):
            result = nl2sql_node(state)
        self.assertEqual(result["results"][0]["transport_status"], "error")
        with patch("report_agent.nodes._get_llm_client", side_effect=RuntimeError("offline")):
            reviewed = result_review_node(result)
        self.assertEqual(reviewed["evidence_summary"][0]["status"], "error")
        self.assertTrue(reviewed["errors"])

    def test_websocket_json_carries_session(self):
        message = '{"query":"查询水位","session_id":"user-42","api_key":"secret"}'
        query, session_id = decode_request(
            message,
            "connection",
        )
        self.assertEqual(query, "查询水位")
        self.assertEqual(session_id, "user-42")
        self.assertEqual(extract_api_key(message), "secret")

    def test_grounding_audit_rejects_unknown_numbers_and_citations(self):
        evidence = [{"evidence_id": "E1", "query": "q", "result": "水位 10.2 米"}]
        errors = audit_report("水位为 11.5 米。[E9]", evidence)
        self.assertTrue(any("不存在的数字" in item for item in errors))
        self.assertTrue(any("不存在的证据" in item for item in errors))

    def test_grounding_audit_checks_numbers_against_the_cited_evidence(self):
        evidence = [
            {"evidence_id": "E1", "query": "q1", "result": "水位 10.2 米"},
            {"evidence_id": "E2", "query": "q2", "result": "流量 35 立方米每秒"},
        ]
        errors = audit_report("流量为 35 立方米每秒。[E1]", evidence)
        self.assertTrue(any("本行引用证据" in item for item in errors))

    def test_fallback_excludes_rejected_evidence(self):
        report = generate_deterministic_fallback(
            user_input="生成日报",
            external_query_results=[
                {"query": "成功查询", "result": "水位 10.2 米", "transport_status": "ok"},
                {"query": "失败查询", "result": "SQL error", "transport_status": "ok"},
            ],
            outline=[],
            evidence_summary=[
                {"index": 1, "evidence_id": "E1", "status": "ok"},
                {"index": 2, "evidence_id": "E2", "status": "error"},
            ],
        )
        self.assertIn("成功查询", report)
        self.assertNotIn("失败查询", report)

    def test_follow_up_never_exceeds_global_query_cap(self):
        state = create_initial_state("生成日报", "session-1")
        state.update(
            {
                "meaning": "report",
                "plan": [f"pending-{index}" for index in range(11)],
                "results": [
                    {
                        "query": "failed-query",
                        "result": "request timeout",
                        "transport_status": "error",
                    }
                ],
                "pending_review_start": 0,
            }
        )
        with patch("report_agent.nodes._get_llm_client", side_effect=RuntimeError("offline")):
            reviewed = result_review_node(state)
        self.assertEqual(len(reviewed["plan"]), 11)

    def test_batch_retries_reserve_budget_for_every_completed_query(self):
        for remaining in (0, 1):
            with self.subTest(remaining=remaining), patch("report_agent.nodes.MAX_REPORT_QUERIES", 12):
                state = create_initial_state("生成日报", "batch")
                state["meaning"] = "report"
                state["plan"] = [f"q{i}" for i in range(12 - remaining)]
                with (
                    patch("report_agent.nodes.REPORT_QUERY_CONCURRENCY", 4),
                    patch("report_agent.nodes.requests.post", side_effect=requests.Timeout),
                ):
                    executed = nl2sql_node(scheduler_node(state))
                reviewed = result_review_node(executed)
                self.assertEqual(len(reviewed["results"]) + len(reviewed["plan"]), 12)
                self.assertEqual(sum(reviewed["review_retry_counts"].values()), remaining)
                self.assertEqual(
                    [entry["evidence_id"] for entry in reviewed["evidence_summary"]],
                    ["E1", "E2", "E3", "E4"],
                )


if __name__ == "__main__":
    unittest.main()
