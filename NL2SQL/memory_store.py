from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Protocol

from NL2SQL.config.settings import SESSION_ID_MAX_LENGTH

_SESSION_ID_PATTERN = re.compile(r"\A[A-Za-z0-9_.:-]+\Z")


def normalize_session_id(session_id: str | None) -> str:
    value = (session_id or "default").strip()
    if not value:
        value = "default"
    if len(value) > SESSION_ID_MAX_LENGTH:
        raise ValueError(f"session_id 不能超过 {SESSION_ID_MAX_LENGTH} 个字符")
    if not _SESSION_ID_PATTERN.fullmatch(value):
        raise ValueError("session_id 只能包含字母、数字、点、下划线、冒号和连字符")
    return value


@dataclass
class ConversationMemory:
    """A bounded, serializable history for one logical conversation."""

    query_reports: list[dict[str, str]] = field(default_factory=list)
    max_exchanges: int = 20
    max_chars: int = 24000

    def add_query_result(self, user_query: str, result_content: str) -> None:
        self.query_reports.append({"query": str(user_query), "report": str(result_content)})
        self._trim()

    def _trim(self) -> None:
        if len(self.query_reports) > self.max_exchanges:
            self.query_reports = self.query_reports[-self.max_exchanges :]
        while len(self.query_reports) > 1:
            size = sum(
                len(item.get("query", "")) + len(item.get("report", ""))
                for item in self.query_reports
            )
            if size <= self.max_chars:
                break
            self.query_reports.pop(0)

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
    def locked(self, session_id: str) -> AbstractContextManager[None]: ...


class InMemoryStore:
    def __init__(
        self,
        max_sessions: int = 256,
        *,
        max_exchanges: int = 20,
        max_chars: int = 24000,
    ):
        self._lock = threading.RLock()
        self._store: OrderedDict[str, ConversationMemory] = OrderedDict()
        self._max_sessions = max_sessions
        self._max_exchanges = max_exchanges
        self._max_chars = max_chars
        # Fixed lock stripes bound memory while serializing same-session requests.
        self._session_locks = [threading.RLock() for _ in range(64)]

    def _new_memory(self, reports: list[dict[str, str]] | None = None) -> ConversationMemory:
        return ConversationMemory(
            query_reports=[dict(item) for item in (reports or [])],
            max_exchanges=self._max_exchanges,
            max_chars=self._max_chars,
        )

    def _stripe(self, session_id: str) -> threading.RLock:
        digest = hashlib.blake2b(session_id.encode("utf-8"), digest_size=2).digest()
        return self._session_locks[int.from_bytes(digest, "big") % len(self._session_locks)]

    @contextmanager
    def locked(self, session_id: str) -> Iterator[None]:
        normalized = normalize_session_id(session_id)
        with self._stripe(normalized):
            yield

    def get(self, session_id: str) -> ConversationMemory:
        normalized = normalize_session_id(session_id)
        with self._lock:
            memory = self._store.get(normalized)
            if memory is None:
                if len(self._store) >= self._max_sessions:
                    self._store.popitem(last=False)
                memory = self._new_memory()
                self._store[normalized] = memory
            else:
                self._store.move_to_end(normalized)
            return self._new_memory(memory.query_reports)

    def save(self, session_id: str, memory: ConversationMemory) -> None:
        normalized = normalize_session_id(session_id)
        snapshot = self._new_memory(memory.query_reports)
        snapshot._trim()
        with self._lock:
            self._store[normalized] = snapshot
            self._store.move_to_end(normalized)
            while len(self._store) > self._max_sessions:
                self._store.popitem(last=False)

    def clear(self, session_id: str) -> None:
        normalized = normalize_session_id(session_id)
        with self._lock:
            self._store.pop(normalized, None)


class RedisMemoryStore:
    def __init__(
        self,
        redis_url: str,
        *,
        ttl_seconds: int = 1800,
        lock_timeout_seconds: int = 180,
        max_exchanges: int = 20,
        max_chars: int = 24000,
        key_prefix: str = "nl2sql:session:",
    ):
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError("配置了 REDIS_URL，但未安装 redis Python 包") from exc
        self._lock_error = redis.exceptions.LockError
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.ttl_seconds = ttl_seconds
        self.lock_timeout_seconds = lock_timeout_seconds
        self.max_exchanges = max_exchanges
        self.max_chars = max_chars
        self.key_prefix = key_prefix

    def _key(self, session_id: str) -> str:
        return f"{self.key_prefix}{normalize_session_id(session_id)}"

    @contextmanager
    def locked(self, session_id: str) -> Iterator[None]:
        lock = self.client.lock(
            f"{self._key(session_id)}:lock",
            timeout=self.lock_timeout_seconds,
            blocking_timeout=self.lock_timeout_seconds,
        )
        if not lock.acquire(blocking=True):
            raise TimeoutError("等待会话锁超时")
        try:
            yield
        finally:
            try:
                if lock.owned():
                    lock.release()
            except self._lock_error:
                # The request result should not be masked if the Redis lease expired
                # between the ownership check and release.
                pass

    def _new_memory(self, reports: list[dict[str, str]] | None = None) -> ConversationMemory:
        return ConversationMemory(
            query_reports=reports or [],
            max_exchanges=self.max_exchanges,
            max_chars=self.max_chars,
        )

    def get(self, session_id: str) -> ConversationMemory:
        raw = self.client.get(self._key(session_id))
        if not raw:
            return self._new_memory()
        try:
            data = json.loads(raw)
            reports = data if isinstance(data, list) else []
            reports = [
                {"query": str(item["query"]), "report": str(item["report"])}
                for item in reports
                if isinstance(item, dict) and "query" in item and "report" in item
            ]
            memory = self._new_memory(reports)
            memory._trim()
            return memory
        except (json.JSONDecodeError, TypeError, KeyError):
            return self._new_memory()

    def save(self, session_id: str, memory: ConversationMemory) -> None:
        memory._trim()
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
    max_exchanges: int = 20,
    max_chars: int = 24000,
    lock_timeout_seconds: int = 180,
) -> MemoryStore:
    if redis_url:
        return RedisMemoryStore(
            redis_url,
            ttl_seconds=ttl_seconds,
            lock_timeout_seconds=lock_timeout_seconds,
            max_exchanges=max_exchanges,
            max_chars=max_chars,
        )
    return InMemoryStore(
        max_sessions=max_sessions,
        max_exchanges=max_exchanges,
        max_chars=max_chars,
    )
