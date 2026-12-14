from __future__ import annotations

import json
import unittest
from threading import Barrier
from unittest.mock import MagicMock, Mock, patch

import requests
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

import experiments.inference.service as student_service
import NL2SQL.agent_mod as service
import NL2SQL.rag.embedder as embedder
from NL2SQL.agent import _build_agent, execute_sql, find_join_path
from NL2SQL.knowledge_graph.graph_builder import _replace_graph_transactionally
from NL2SQL.knowledge_graph.graph_query import SchemaGraphQuery, get_driver
from NL2SQL.schema_engine.m_schema import MSchema
from NL2SQL.sql_safety import validate_read_only_sql
from report_agent.graph import execute_with_progress
from report_agent.websocket_protocol import create_initial_state


class _FakeNL2SQLResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, str]:
        return {"output": "站点 A 水位 10.2 米"}


class _RecordingWebSocket:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, message: str) -> None:
        self.events.append(json.loads(message))


class _FakeChroma:
    ids: set[str] = {"obsolete-id"}

    def __init__(self, **kwargs) -> None:
        pass

    def add_documents(self, documents, ids) -> None:
        self.ids.update(ids)

    def get(self, include) -> dict[str, list[str]]:
        return {"ids": list(self.ids)}

    def delete(self, ids) -> None:
        self.ids.difference_update(ids)


class _FakeTransaction:
    def __init__(self, *, fail: bool = False) -> None:
        self.closed = False
        self.fail = fail

    def run(self, *args, **kwargs) -> None:
        return None

    def merge(self, *args, **kwargs) -> None:
        if self.fail:
            raise RuntimeError("write failed")


class _FakeGraph:
    def __init__(self, *, fail: bool = False) -> None:
        self.transaction = _FakeTransaction(fail=fail)
        self.committed = False
        self.rolled_back = False

    def begin(self) -> _FakeTransaction:
        return self.transaction

    def commit(self, transaction) -> None:
        self.committed = True
        transaction.closed = True

    def rollback(self, transaction) -> None:
        self.rolled_back = True
        transaction.closed = True


class _TinyEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


class RuntimeContractTests(unittest.TestCase):
    def test_sql_allows_one_trailing_semicolon_with_whitespace(self):
        sql = "SELECT STCD FROM dbo.ST_RIVER_R;   \n"
        self.assertEqual(
            validate_read_only_sql(
                sql,
                allowed_tables=["ST_RIVER_R"],
                default_schema="dbo",
            ),
            sql.strip(),
        )

    def test_static_schema_braces_are_not_prompt_variables(self):
        llm = ChatOpenAI(api_key="test", model="test-model")
        executor = _build_agent(llm, "字段默认值示例：{'kind': 'river'}")
        self.assertIsNotNone(executor)

    def test_unsafe_sql_is_a_tool_observation_not_an_agent_crash(self):
        result = json.loads(execute_sql.invoke({"sql": "DROP TABLE dbo.ST_RIVER_R"}))
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "SQLValidationError")

    def test_graph_tool_returns_structured_error_when_backend_is_down(self):
        with patch(
            "NL2SQL.knowledge_graph.graph_query.SchemaGraphQuery",
            side_effect=RuntimeError("backend detail must not leak"),
        ):
            result = json.loads(
                find_join_path.invoke(
                    {"start_column": "dbo.A.ID", "end_column": "dbo.B.ID"}
                )
            )
        self.assertEqual(result, {"status": "error", "error_type": "RuntimeError"})

    def test_service_health_request_and_session_deletion(self):
        with (
            patch.object(service, "initialize_runtime"),
            patch.object(
                service,
                "runtime_status",
                return_value={"initialized": True, "database": "ok"},
            ),
            patch.object(service, "invoke", return_value="查询成功") as invoke,
            patch.object(service, "clear_session") as clear_session,
            patch.object(service, "SERVICE_API_KEY", "secret"),
            TestClient(service.app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.post("/nl2sql", json={"query": "查询水位"}).status_code, 401)
            response = client.post(
                "/nl2sql",
                headers={"X-API-Key": "secret"},
                json={"query": "查询水位", "session_id": "contract-1"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["session_id"], "contract-1")
            invoke.assert_called_once_with("查询水位", session_id="contract-1")
            self.assertEqual(client.delete("/sessions/contract-1").status_code, 401)
            self.assertEqual(
                client.delete(
                    "/sessions/contract-1",
                    headers={"X-API-Key": "secret"},
                ).status_code,
                204,
            )
            clear_session.assert_called_once_with("contract-1")

    def test_student_service_uses_the_same_optional_api_key_contract(self):
        agent = Mock()
        agent.model = "student"
        agent.client.models.list.return_value = []
        agent.invoke_detailed.return_value = {"output": "查询成功"}
        with (
            patch.object(student_service, "NativeNL2SQLAgent", return_value=agent),
            patch.object(student_service, "SERVICE_API_KEY", "secret"),
            TestClient(student_service.app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.post("/nl2sql", json={"query": "查询水位"}).status_code, 401)
            response = client.post(
                "/nl2sql",
                headers={"X-API-Key": "secret"},
                json={"query": "查询水位", "session_id": "student-contract"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["session_id"], "student-contract")

    def test_graph_queries_use_read_routing_and_transaction_timeout(self):
        driver = Mock()
        session = Mock()
        session.run.return_value = [{"n": {"schema_fingerprint": "abc"}}]
        driver.session.return_value = MagicMock()
        driver.session.return_value.__enter__.return_value = session
        with patch("NL2SQL.knowledge_graph.graph_query.get_driver", return_value=driver):
            metadata = SchemaGraphQuery().metadata()

        self.assertEqual(metadata["schema_fingerprint"], "abc")
        query, _ = session.run.call_args.args
        self.assertIsNotNone(query.timeout)
        self.assertEqual(driver.session.call_args.kwargs["default_access_mode"], "READ")

    def test_graph_driver_disables_hidden_retry_delay(self):
        with (
            patch("NL2SQL.knowledge_graph.graph_query.NEO4J_URI", "bolt://localhost:7687"),
            patch("NL2SQL.knowledge_graph.graph_query.NEO4J_USER", "test"),
            patch("NL2SQL.knowledge_graph.graph_query.GraphDatabase.driver") as factory,
        ):
            get_driver.cache_clear()
            get_driver()
        self.assertEqual(factory.call_args.kwargs["max_transaction_retry_time"], 0.1)
        get_driver.cache_clear()

    def test_vector_rebuild_upserts_stable_ids_and_removes_stale_records(self):
        _FakeChroma.ids = {"obsolete-id"}
        documents = [
            Document(page_content="schema", metadata={"table": "dbo.T", "optional": None}),
            Document(page_content="schema", metadata={"table": "dbo.T", "optional": None}),
        ]
        expected_id = embedder._document_id(embedder._normalize_document(documents[0]))
        with (
            patch.object(embedder, "Chroma", _FakeChroma),
            patch.object(embedder, "get_embeddings", return_value=Mock()),
        ):
            embedder._sync_documents(documents, "unused")
            embedder._sync_documents(documents, "unused")
        self.assertEqual(_FakeChroma.ids, {expected_id})

    def test_graph_rebuild_rolls_back_as_one_transaction(self):
        schema = MSchema(schema="dbo")
        schema.add_table("T", fields={"ID": {"type": "int"}})
        graph = _FakeGraph(fail=True)
        with (
            patch(
                "NL2SQL.knowledge_graph.graph_builder.get_cache_status",
                return_value={"schema_fingerprint": "abc", "format_version": 2},
            ),
            patch(
                "NL2SQL.knowledge_graph.graph_builder._load_manual_relations",
                return_value=[],
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                _replace_graph_transactionally(graph, schema)
        self.assertTrue(graph.rolled_back)
        self.assertFalse(graph.committed)


class GraphExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_report_keeps_evidence_aligned_after_a_parallel_retry(self):
        initial = create_initial_state("生成水情日报", "report-retry")
        queries = ["查雨量", "查水位", "查流量"]
        # 两个请求必须同时到达；串行执行会超时失败，不靠比较耗时判断并发。
        batch = Barrier(2, timeout=5)

        def post(url, *, json, **kwargs):
            batch.wait()
            if json["query"] == "查雨量":
                raise requests.Timeout()
            value = "水位 10.2 米" if json["query"] == "查水位" else "流量 35 立方米每秒"
            response = Mock()
            response.json.return_value = {"output": value}
            return response

        with (
            patch("report_agent.nodes.REPORT_QUERY_CONCURRENCY", 2),
            patch("report_agent.nodes.MAX_REPORT_QUERIES", 6),
            patch("report_agent.nodes._get_llm_client", side_effect=RuntimeError("offline")),
            patch("report_agent.template_planner._get_llm_client", side_effect=RuntimeError("offline")),
            patch("report_agent.nodes.plan_template_queries", return_value={"queries": queries}),
            patch("report_agent.nodes.requests.post", side_effect=post) as send,
            patch(
                "report_agent.report_writer._call_writer",
                side_effect=["水位 99 米。[E2]", "水位 10.2 米。[E2]"],
            ) as writer,
        ):
            final = await execute_with_progress(_RecordingWebSocket(), initial)

        self.assertTrue(final["done"])
        self.assertEqual(final["review_retry_counts"], {"查雨量": 1})
        self.assertEqual(
            [(e["evidence_id"], e["query"], e["status"]) for e in final["evidence_summary"]],
            [("E1", "查雨量", "error"), ("E2", "查水位", "ok"),
             ("E3", "查雨量", "error"), ("E4", "查流量", "ok")],
        )
        requests_sent = [call.kwargs["json"] for call in send.call_args_list]
        self.assertEqual(len({item["session_id"] for item in requests_sent}), 3)
        self.assertEqual(writer.call_count, 2)
        self.assertTrue(final["final_report"].startswith("水位 10.2 米。[E2]"))

    async def test_compiled_graph_executes_query_and_streams_completed_stages(self):
        websocket = _RecordingWebSocket()
        initial = create_initial_state("查询今天的水位", "graph-contract")
        with (
            patch("report_agent.nodes._get_llm_client", side_effect=RuntimeError("offline")),
            patch("report_agent.template_planner._get_llm_client", side_effect=RuntimeError("offline")),
            patch("report_agent.nodes.requests.post", return_value=_FakeNL2SQLResponse()),
        ):
            final = await execute_with_progress(websocket, initial)

        self.assertTrue(final["done"])
        self.assertIn("站点 A 水位 10.2 米", final["final_report"])
        self.assertEqual(final["evidence_summary"][0]["evidence_id"], "E1")
        self.assertTrue(websocket.events)
        self.assertTrue(all(event["status"] == "completed" for event in websocket.events))


def test_vector_sync_contract_against_real_chroma(tmp_path):
    first_corpus = [
        Document(page_content="first", metadata={"table": "dbo.A"}),
        Document(page_content="stale", metadata={"table": "dbo.B"}),
    ]
    second_corpus = [Document(page_content="first", metadata={"table": "dbo.A"})]
    with patch.object(embedder, "get_embeddings", return_value=_TinyEmbeddings()):
        first_store = embedder._sync_documents(first_corpus, str(tmp_path))
        assert len(first_store.get(include=[])["ids"]) == 2
        second_store = embedder._sync_documents(second_corpus, str(tmp_path))
        assert second_store.get(include=["documents"])["documents"] == ["first"]


if __name__ == "__main__":
    unittest.main()
