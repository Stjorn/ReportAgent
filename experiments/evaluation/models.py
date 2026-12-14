from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    """One execution-accuracy evaluation case."""

    id: str
    question: str
    expected_sql: str
    tags: tuple[str, ...] = ()
    ordered: bool = False
    compare_column_names: bool = True
    numeric_tolerance: float = 1e-6
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], line_number: int) -> EvalCase:
        missing = [
            name for name in ("id", "question", "expected_sql")
            if not isinstance(raw.get(name), str) or not raw[name].strip()
        ]
        if missing:
            raise ValueError(
                f"评测集第 {line_number} 行缺少非空字段: {', '.join(missing)}"
            )

        tags = raw.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise ValueError(f"评测集第 {line_number} 行的 tags 必须是字符串数组")

        tolerance = raw.get("numeric_tolerance", 1e-6)
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError(
                f"评测集第 {line_number} 行的 numeric_tolerance 必须是有限非负数"
            )

        known = {
            "id", "question", "expected_sql", "tags", "ordered", "compare_column_names",
            "numeric_tolerance", "metadata",
        }
        metadata = dict(raw.get("metadata") or {})
        metadata.update({key: value for key, value in raw.items() if key not in known})

        return cls(
            id=raw["id"].strip(),
            question=raw["question"].strip(),
            expected_sql=raw["expected_sql"].strip(),
            tags=tuple(tags),
            ordered=bool(raw.get("ordered", False)),
            compare_column_names=bool(raw.get("compare_column_names", True)),
            numeric_tolerance=float(tolerance),
            metadata=metadata,
        )


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load and validate a UTF-8 JSONL evaluation set."""

    source = Path(path)
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"评测集第 {line_number} 行不是合法 JSON: {exc.msg}"
                ) from exc
            if not isinstance(raw, dict):
                raise ValueError(f"评测集第 {line_number} 行必须是 JSON 对象")
            case = EvalCase.from_dict(raw, line_number)
            if case.id in seen_ids:
                raise ValueError(f"评测集包含重复 id: {case.id}")
            seen_ids.add(case.id)
            cases.append(case)

    if not cases:
        raise ValueError(f"评测集为空: {source}")
    return cases
