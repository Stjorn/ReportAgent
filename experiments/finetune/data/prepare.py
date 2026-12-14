from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from experiments.common import read_json_or_jsonl, write_jsonl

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


def split_records(
    records: list[dict[str, Any]], final_weight: int = 3
) -> list[dict[str, Any]]:
    """Create one last-assistant training sample for every assistant decision."""

    if final_weight < 1:
        raise ValueError("final_weight 必须至少为 1")
    output: list[dict[str, Any]] = []
    for record_index, record in enumerate(records):
        source_id = record.get("id") or f"sample_{record_index:06d}"
        messages = record.get("conversation") or record.get("messages")
        if not isinstance(messages, list):
            continue
        assistant_positions = [
            index for index, message in enumerate(messages)
            if message.get("role") == "assistant"
        ]
        for position_index, end in enumerate(assistant_positions):
            sample = {
                "id": f"{source_id}::assistant_{position_index:03d}",
                "conversation": copy.deepcopy(messages[:end + 1]),
            }
            if isinstance(record.get("tools"), list):
                sample["tools"] = copy.deepcopy(record["tools"])
            sample["metadata"] = {
                **dict(record.get("metadata") or {}),
                "source_id": source_id,
                "assistant_index": position_index,
                "is_final_assistant": position_index == len(assistant_positions) - 1,
            }
            copies = final_weight if position_index == len(assistant_positions) - 1 else 1
            output.append(sample)
            output.extend(copy.deepcopy(sample) for _ in range(copies - 1))
    return output


def split_by_source(
    records: list[dict[str, Any]],
    *,
    validation_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio 必须位于 0 和 1 之间")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        metadata = record.get("metadata") or {}
        source_id = str(metadata.get("source_id") or record.get("id") or index)
        groups[source_id].append(record)
    source_ids = sorted(groups)
    if len(source_ids) < 2:
        raise ValueError("至少需要两个独立 source_id 才能划分训练集和验证集")
    random.Random(seed).shuffle(source_ids)
    validation_count = min(
        len(source_ids) - 1,
        max(1, round(len(source_ids) * validation_ratio)),
    )
    validation_ids = set(source_ids[:validation_count])
    train = [item for source in source_ids if source not in validation_ids for item in groups[source]]
    validation = [item for source in source_ids if source in validation_ids for item in groups[source]]
    return train, validation


def main() -> None:
    parser = argparse.ArgumentParser(description="校验教师轨迹、拆分决策，按原始问题划分训练集和验证集")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(".local/finetune"))
    parser.add_argument("--check-only", action="store_true", help="只校验轨迹，不写文件")
    parser.add_argument("--minimum-records", type=int, default=50)
    parser.add_argument("--final-weight", type=int, default=3)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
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
    if len(records) < args.minimum_records:
        errors.append(
            f"dataset has {len(records)} records; minimum is {args.minimum_records}"
        )
    report = {"records": len(records), "roles": dict(roles), "errors": errors[:100]}
    if errors:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    if not args.check_only:
        train_path = args.output_dir / "train.jsonl"
        validation_path = args.output_dir / "validation.jsonl"
        if args.input.resolve() in {train_path.resolve(), validation_path.resolve()}:
            parser.error("输入与输出路径重复，请指定其他 --output-dir")
        try:
            decisions = split_records(records, final_weight=args.final_weight)
            train, validation = split_by_source(
                decisions, validation_ratio=args.validation_ratio, seed=args.seed
            )
        except ValueError as exc:
            parser.error(str(exc))
        report["train"] = write_jsonl(train_path, train)
        report["validation"] = write_jsonl(validation_path, validation)
        report["output_dir"] = str(args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
