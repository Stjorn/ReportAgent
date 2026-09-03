from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOLS_PATH = Path(__file__).with_name("tools.json")
DEFAULT_MODEL_PATH = PACKAGE_ROOT / "models" / "qwen3-0_6b"


def load_tools(path: str | Path = DEFAULT_TOOLS_PATH) -> list[dict[str, Any]]:
    tools = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(tools, list) or not tools:
        raise ValueError("工具文件必须是非空 JSON 数组")
    return tools


def read_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    content = source.read_text(encoding="utf-8")
    if content.lstrip().startswith("["):
        data = json.loads(content)
    else:
        data = [
            json.loads(line)
            for line in content.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"数据文件必须是 JSON 对象数组或 JSONL: {source}")
    return data


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
