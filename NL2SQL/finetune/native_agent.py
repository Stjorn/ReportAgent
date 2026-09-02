from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from NL2SQL.finetune.common import load_tools
from NL2SQL.runtime_context import build_hidden_system_context


@dataclass
class NativeToolAction:
    """Minimal LangChain-action-compatible object for the shared evaluator."""

    tool: str
    tool_input: dict[str, Any]


def _stable_system_prompt() -> str:
    import NL2SQL.agent as teacher_agent

    teacher_agent._ensure_initialized()
    return (
        teacher_agent.system_prompt.strip()
        + "\n\n### 数据库表结构 ###\n"
        + teacher_agent.SCHEMA_TEXT
    )


def _tool_map() -> dict[str, Any]:
    from NL2SQL.agent import (
        execute_sql,
        find_join_path,
        retrieve_field_docs,
        retrieve_rules_docs,
    )

    return {
        item.name: item
        for item in (
            execute_sql,
            retrieve_field_docs,
            find_join_path,
            retrieve_rules_docs,
        )
    }


class NativeNL2SQLAgent:
    """OpenAI-compatible native tool-calling loop for SGLang/student models."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_steps: int = 8,
        temperature: float = 0.0,
    ):
        self.base_url = base_url or os.getenv(
            "SGLANG_BASE_URL", "http://127.0.0.1:30000/v1"
        )
        self.model = model or os.getenv("SGLANG_MODEL", "nl2sql-qwen3-0.6b")
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=api_key or os.getenv("SGLANG_API_KEY", "EMPTY"),
        )
        self.max_steps = max_steps
        self.temperature = temperature
        self.tools = load_tools()

    def invoke_detailed(
        self,
        question: str,
        *,
        session_id: str = "default",
        max_history: int = 5,
    ) -> dict[str, Any]:
        import NL2SQL.agent as teacher_agent

        memory = teacher_agent.store.get(session_id)
        messages: list[dict[str, Any]] = [
            # Stable schema stays first for RadixAttention/prefix-cache reuse.
            {"role": "system", "content": _stable_system_prompt()},
            {
                "role": "system",
                "content": build_hidden_system_context(timezone="Asia/Shanghai"),
            },
        ]
        history = memory.get_recent_exchanges(max_history)
        if history:
            messages.append({"role": "system", "content": history})
        messages.append({"role": "user", "content": question})
        tool_map = _tool_map()
        intermediate_steps: list[tuple[NativeToolAction, str]] = []

        for _ in range(self.max_steps):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools,
                tool_choice="auto",
                temperature=self.temperature,
            )
            assistant = response.choices[0].message
            assistant_message = assistant.model_dump(exclude_none=True)
            messages.append(assistant_message)
            if not assistant.tool_calls:
                output = assistant.content or ""
                memory.add_query_result(question, output)
                teacher_agent.store.save(session_id, memory)
                return {
                    "output": output,
                    "intermediate_steps": intermediate_steps,
                    "messages": messages,
                    "usage": (
                        response.usage.model_dump()
                        if response.usage is not None else None
                    ),
                }

            for call in assistant.tool_calls:
                name = call.function.name
                arguments: dict[str, Any] = {}
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments must be an object")
                    if name not in tool_map:
                        raise KeyError(f"unknown tool: {name}")
                    observation = tool_map[name].invoke(arguments)
                    content = "" if observation is None else str(observation)
                except Exception as exc:
                    arguments = arguments if isinstance(arguments, dict) else {}
                    content = f"工具执行错误: {exc.__class__.__name__}: {exc}"
                intermediate_steps.append((
                    NativeToolAction(tool=name, tool_input=arguments),
                    content,
                ))
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": content,
                })

        raise RuntimeError(f"超过最大工具调用轮数: {self.max_steps}")
