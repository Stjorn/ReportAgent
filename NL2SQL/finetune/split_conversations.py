from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from NL2SQL.finetune.common import read_json_or_jsonl, write_jsonl


def split_records(
    records: list[dict[str, Any]], final_weight: int = 3
) -> list[dict[str, Any]]:
    """Create one last-assistant training sample for every assistant decision."""

    if final_weight < 1:
        raise ValueError("final_weight 必须至少为 1")
    output: list[dict[str, Any]] = []
    for record in records:
        messages = record.get("conversation") or record.get("messages")
        if not isinstance(messages, list):
            continue
        assistant_positions = [
            index for index, message in enumerate(messages)
            if message.get("role") == "assistant"
        ]
        for position_index, end in enumerate(assistant_positions):
            sample = {
                "id": f"{record.get('id', 'sample')}::assistant_{position_index:03d}",
                "conversation": copy.deepcopy(messages[:end + 1]),
            }
            if isinstance(record.get("tools"), list):
                sample["tools"] = copy.deepcopy(record["tools"])
            sample["metadata"] = {
                **dict(record.get("metadata") or {}),
                "source_id": record.get("id"),
                "assistant_index": position_index,
                "is_final_assistant": position_index == len(assistant_positions) - 1,
            }
            copies = final_weight if position_index == len(assistant_positions) - 1 else 1
            output.extend(copy.deepcopy(sample) for _ in range(copies))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="按 assistant 轮拆分 teacher trace")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--final-weight", type=int, default=3)
    args = parser.parse_args()
    records = read_json_or_jsonl(args.input)
    output = split_records(records, args.final_weight)
    count = write_jsonl(args.output, output)
    print(json.dumps({"input": len(records), "output": count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
