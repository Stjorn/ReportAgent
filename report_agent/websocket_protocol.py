from __future__ import annotations

import json

from NL2SQL.memory_store import normalize_session_id
from report_agent.settings import MAX_WEBSOCKET_MESSAGE_CHARS
from report_agent.state import GraphState


def create_initial_state(goal: str, session_id: str) -> GraphState:
    return {
        "goal": goal,
        "session_id": normalize_session_id(session_id),
        "plan": [],
        "current_query": None,
        "current_queries": [],
        "pending_review_start": 0,
        "results": [],
        "iterations": 0,
        "done": False,
        "final_report": "",
        "all_queries_snapshot": [],
        "meaning": None,
        "template_name": None,
        "template_text": None,
        "report_type": None,
        "time": None,
        "region": None,
        "query_tasks": [],
        "errors": [],
        "warnings": [],
        "evidence_summary": [],
        "outline": [],
        "review_retry_counts": {},
    }


def decode_request(message: str, connection_session: str) -> tuple[str, str]:
    if len(message) > MAX_WEBSOCKET_MESSAGE_CHARS:
        raise ValueError(f"消息不能超过 {MAX_WEBSOCKET_MESSAGE_CHARS} 个字符")
    stripped = message.strip()
    if not stripped:
        raise ValueError("请输入有效的问题")
    if not stripped.startswith("{"):
        return stripped, connection_session
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError("JSON 消息格式错误") from exc
    if not isinstance(payload, dict):
        raise ValueError("JSON 消息必须是对象")
    user_text = str(payload.get("query") or payload.get("message") or "").strip()
    if not user_text:
        raise ValueError("JSON 消息缺少 query 或 message")
    session_id = normalize_session_id(payload.get("session_id") or connection_session)
    return user_text, session_id


def extract_api_key(message: str) -> str | None:
    """Read message-level credentials without accepting malformed JSON as credentials."""

    stripped = message.strip()
    if not stripped.startswith("{"):
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("api_key")
    return str(value) if value is not None else None
