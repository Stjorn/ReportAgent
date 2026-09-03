from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from NL2SQL.finetune.common import read_json_or_jsonl, write_jsonl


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
    parser = argparse.ArgumentParser(description="按原始问题分组划分训练集和验证集")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--train-output", required=True, type=Path)
    parser.add_argument("--validation-output", required=True, type=Path)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = read_json_or_jsonl(args.input)
    train, validation = split_by_source(
        records,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    write_jsonl(args.train_output, train)
    write_jsonl(args.validation_output, validation)
    print(json.dumps({"train": len(train), "validation": len(validation)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
