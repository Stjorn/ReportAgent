from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from NL2SQL.finetune.common import read_json_or_jsonl

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def validate_record(
    record: dict[str, Any],
    index: int,
    *,
    required_tools: tuple[str, ...] = (),
) -> list[str]:
    errors: list[str] = []
    messages = record.get("conversation") or record.get("messages")
    if not isinstance(messages, list) or not messages:
        return [f"{index}: missing messages/conversation"]
    if messages[0].get("role") != "system":
        errors.append(f"{index}: first message is not system")
    if not any(message.get("role") == "assistant" for message in messages):
        errors.append(f"{index}: no assistant message")

    pending_calls: set[str] = set()
    called_tools: list[str] = []
    for message_index, message in enumerate(messages):
        role = message.get("role")
        if role not in ALLOWED_ROLES:
            errors.append(f"{index}:{message_index}: invalid role {role!r}")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                call_id = call.get("id")
                function = call.get("function") or {}
                if not call_id or not function.get("name"):
                    errors.append(f"{index}:{message_index}: invalid tool call")
                else:
                    pending_calls.add(call_id)
                    called_tools.append(str(function.get("name")))
                try:
                    arguments = function.get("arguments", "{}")
                    if isinstance(arguments, str):
                        json.loads(arguments)
                except json.JSONDecodeError:
                    errors.append(f"{index}:{message_index}: tool arguments are not JSON")
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending_calls:
                errors.append(f"{index}:{message_index}: unmatched tool_call_id {call_id!r}")
            else:
                pending_calls.remove(call_id)
    if pending_calls:
        errors.append(f"{index}: missing tool responses for {sorted(pending_calls)}")
    if messages[-1].get("role") != "assistant":
        errors.append(f"{index}: sample does not end with assistant")
    elif not str(messages[-1].get("content") or "").strip():
        errors.append(f"{index}: final assistant content is empty")
    for tool_name in required_tools:
        if tool_name not in called_tools:
            errors.append(f"{index}: required tool was not called: {tool_name}")
    if "execute_sql" in called_tools and "retrieve_field_docs" in called_tools:
        if called_tools.index("retrieve_field_docs") > called_tools.index("execute_sql"):
            errors.append(f"{index}: retrieve_field_docs must precede execute_sql")
    if "execute_sql" in called_tools and "retrieve_rules_docs" in called_tools:
        if max(i for i, name in enumerate(called_tools) if name == "execute_sql") > called_tools.index("retrieve_rules_docs"):
            errors.append(f"{index}: retrieve_rules_docs must follow the final execute_sql")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="校验 NL2SQL SFT 数据格式")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--minimum-records", type=int, default=50)
    args = parser.parse_args()
    records = read_json_or_jsonl(args.input)
    errors = [
        error
        for index, record in enumerate(records)
        for error in validate_record(
            record,
            index,
            required_tools=("retrieve_field_docs", "execute_sql", "retrieve_rules_docs"),
        )
    ]
    roles = Counter(
        message.get("role")
        for record in records
        for message in (record.get("conversation") or record.get("messages") or [])
    )
    report = {"records": len(records), "roles": dict(roles), "errors": errors[:100]}
    if len(records) < args.minimum_records:
        errors.append(
            f"dataset has {len(records)} records; minimum is {args.minimum_records}"
        )
        report["errors"] = errors[:100]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
