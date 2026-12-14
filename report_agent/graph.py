from __future__ import annotations

import asyncio
import json
import logging
import secrets
import uuid
from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from report_agent.helpers import (
    route_after_result_review,
    route_after_scheduler,
    summarize_result_text,
)
from report_agent.nodes import (
    intent_analysis_node,
    nl2sql_node,
    result_review_node,
    scheduler_node,
    template_query_and_split_node,
    write_report_node,
)
from report_agent.settings import (
    MAX_REPORT_QUERIES,
    WEBSOCKET_API_KEY,
    WEBSOCKET_HOST,
    WEBSOCKET_PORT,
)
from report_agent.state import GraphState
from report_agent.websocket_protocol import create_initial_state, decode_request, extract_api_key

LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("intent_analysis", intent_analysis_node)
    graph.add_node("template_query_and_split", template_query_and_split_node)
    graph.add_node("scheduler", scheduler_node)
    graph.add_node("nl2sql", nl2sql_node)
    graph.add_node("result_review", result_review_node)
    graph.add_node("write_report", write_report_node)
    graph.add_edge(START, "intent_analysis")
    graph.add_edge("intent_analysis", "template_query_and_split")
    graph.add_edge("template_query_and_split", "scheduler")
    graph.add_conditional_edges(
        "scheduler",
        route_after_scheduler,
        {"nl2sql": "nl2sql", "write_report": "write_report"},
    )
    graph.add_edge("nl2sql", "result_review")
    graph.add_conditional_edges(
        "result_review",
        route_after_result_review,
        {"scheduler": "scheduler", "write_report": "write_report"},
    )
    graph.add_edge("write_report", END)
    return graph.compile()


def _state_digest(state: GraphState) -> dict[str, Any]:
    return {
        "session_id": state.get("session_id"),
        "iterations": state.get("iterations", 0),
        "meaning": state.get("meaning"),
        "template_name": state.get("template_name"),
        "report_type": state.get("report_type"),
        "time": state.get("time"),
        "region": state.get("region"),
        "query_tasks_count": len(state.get("query_tasks") or []),
        "current_query": state.get("current_query"),
        "remaining_queries": len(state.get("plan") or []),
        "results_count": len(state.get("results") or []),
        "warnings_count": len(state.get("warnings") or []),
        "errors_count": len(state.get("errors") or []),
        "done": state.get("done", False),
    }


def _public_evidence(state: GraphState) -> list[dict[str, Any]]:
    return [
        {
            "evidence_id": item.get("evidence_id"),
            "index": item.get("index"),
            "query": item.get("query"),
            "status": item.get("status"),
            "supports_conclusion": item.get("supports_conclusion"),
            "result_summary": summarize_result_text(item.get("result") or "", 600),
        }
        for item in state.get("evidence_summary") or []
    ]


async def _send_event(websocket, event_type: str, **payload: Any) -> None:
    await websocket.send(json.dumps({"type": event_type, **payload}, ensure_ascii=False))


async def execute_with_progress(websocket, initial: GraphState) -> GraphState:
    """Run the compiled LangGraph; streamed node updates are the only execution path."""

    state: GraphState = dict(initial)  # type: ignore[assignment]
    graph = build_graph()
    async for update in graph.astream(
        initial,
        config={"recursion_limit": MAX_REPORT_QUERIES * 4 + 12},
        stream_mode="updates",
    ):
        for node_name, node_update in update.items():
            if isinstance(node_update, dict):
                state.update(node_update)
            await _send_event(
                websocket,
                "stage",
                stage=node_name,
                status="completed",
                state=_state_digest(state),
            )
    return state


async def handle_websocket(websocket):
    import websockets

    connection_session = f"ws-{uuid.uuid4().hex}"
    LOGGER.info("WebSocket connected session=%s", connection_session)
    try:
        async for message in websocket:
            try:
                user_text, session_id = decode_request(message, connection_session)
                if WEBSOCKET_API_KEY and not secrets.compare_digest(
                    extract_api_key(message) or "",
                    WEBSOCKET_API_KEY,
                ):
                    await _send_event(websocket, "error", message="invalid API key")
                    continue
                initial = create_initial_state(user_text, session_id)
                await _send_event(websocket, "start", session_id=session_id)
                final_state = await execute_with_progress(websocket, initial)
                await _send_event(
                    websocket,
                    "final",
                    session_id=session_id,
                    final_report=final_state.get("final_report", ""),
                    state=_state_digest(final_state),
                    warnings=final_state.get("warnings", []),
                    errors=final_state.get("errors", []),
                    evidence_summary=_public_evidence(final_state),
                    outline=final_state.get("outline", []),
                )
            except ValueError as exc:
                await _send_event(websocket, "error", message=str(exc))
            except Exception as exc:
                LOGGER.exception("WebSocket request failed session=%s", connection_session)
                await _send_event(
                    websocket,
                    "error",
                    message=f"处理请求时出错: {exc.__class__.__name__}",
                )
    except websockets.exceptions.ConnectionClosed:
        LOGGER.info("WebSocket disconnected session=%s", connection_session)


async def start_websocket_server() -> None:
    import websockets

    server = await websockets.serve(handle_websocket, WEBSOCKET_HOST, WEBSOCKET_PORT)
    LOGGER.info("WebSocket server started at ws://%s:%d", WEBSOCKET_HOST, WEBSOCKET_PORT)
    await server.wait_closed()


def main() -> None:
    logging.basicConfig(level="INFO")
    try:
        asyncio.run(start_websocket_server())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
