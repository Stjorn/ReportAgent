from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ConversationMemory:
    """One session's bounded query/result history."""

    query_reports: list[dict[str, str]] = field(default_factory=list)

    def add_query_result(self, user_query: str, result_content: str) -> None:
        self.query_reports.append({"query": user_query, "report": result_content})

    def clear(self) -> None:
        self.query_reports.clear()

    def get_recent_exchanges(self, n: int = 5) -> str:
        if not self.query_reports or n <= 0:
            return ""
        recent = self.query_reports[-n:]
        offset = len(self.query_reports) - len(recent)
        lines = ["### 最近的查询和结果 ###"]
        for index, item in enumerate(recent, 1):
            lines.append(
                f"查询{offset + index}: {item['query']}\n"
                f"查询结果:\n{item['report']}\n"
            )
        return "\n".join(lines)


class MemoryStore(Protocol):
    def get(self, session_id: str) -> ConversationMemory: ...
    def save(self, session_id: str, memory: ConversationMemory) -> None: ...
    def clear(self, session_id: str) -> None: ...


class InMemoryStore:
    def __init__(self, max_sessions: int = 256):
        self._lock = threading.RLock()
        self._store: OrderedDict[str, ConversationMemory] = OrderedDict()
        self._max_sessions = max_sessions

    def get(self, session_id: str) -> ConversationMemory:
        with self._lock:
            memory = self._store.get(session_id)
            if memory is None:
                if len(self._store) >= self._max_sessions:
                    self._store.popitem(last=False)
                memory = ConversationMemory()
                self._store[session_id] = memory
            else:
                self._store.move_to_end(session_id)
            return memory

    def save(self, session_id: str, memory: ConversationMemory) -> None:
        with self._lock:
            self._store[session_id] = memory
            self._store.move_to_end(session_id)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._store.pop(session_id, None)


class RedisMemoryStore:
    def __init__(
        self,
        redis_url: str,
        *,
        ttl_seconds: int = 1800,
        key_prefix: str = "nl2sql:session:",
    ):
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError(
                "配置了 REDIS_URL，但未安装 redis Python 包"
            ) from exc
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix

    def _key(self, session_id: str) -> str:
        return f"{self.key_prefix}{session_id}"

    def get(self, session_id: str) -> ConversationMemory:
        raw = self.client.get(self._key(session_id))
        if not raw:
            return ConversationMemory()
        try:
            data = json.loads(raw)
            reports = data if isinstance(data, list) else []
            reports = [
                {"query": str(item["query"]), "report": str(item["report"])}
                for item in reports
                if isinstance(item, dict) and "query" in item and "report" in item
            ]
            return ConversationMemory(reports)
        except (json.JSONDecodeError, TypeError, KeyError):
            return ConversationMemory()

    def save(self, session_id: str, memory: ConversationMemory) -> None:
        self.client.set(
            self._key(session_id),
            json.dumps(memory.query_reports, ensure_ascii=False),
            ex=self.ttl_seconds,
        )

    def clear(self, session_id: str) -> None:
        self.client.delete(self._key(session_id))


def create_memory_store(
    redis_url: str = "",
    *,
    ttl_seconds: int = 1800,
    max_sessions: int = 256,
) -> MemoryStore:
    if redis_url:
        return RedisMemoryStore(redis_url, ttl_seconds=ttl_seconds)
    return InMemoryStore(max_sessions=max_sessions)
