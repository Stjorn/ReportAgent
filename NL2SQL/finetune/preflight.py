from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

from NL2SQL.config.settings import (
    CHROMA_DB_DIR,
    DASHSCOPE_APIKEY,
    DB_URI,
    HF_MODEL_DIR,
    NEO4J_URI,
    REDIS_URL,
    RULES_CHROMA_DB_DIR,
)
from NL2SQL.finetune.common import DEFAULT_MODEL_PATH, DEFAULT_TOOLS_PATH


def _module(name: str) -> dict[str, Any]:
    return {"ok": importlib.util.find_spec(name) is not None}


def _path(path: Path, *, required: bool = True) -> dict[str, Any]:
    return {
        "ok": path.exists() or not required,
        "path": str(path.resolve()),
        "exists": path.exists(),
    }


def _model_path(path: Path) -> dict[str, Any]:
    report = _path(path)
    config_exists = (path / "config.json").is_file()
    weight_files = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
    report.update(
        {
            "config_exists": config_exists,
            "weight_files": len(weight_files),
            "bytes": sum(item.stat().st_size for item in weight_files),
        }
    )
    report["ok"] = report["ok"] and config_exists and bool(weight_files)
    return report


def build_report(mode: str) -> dict[str, Any]:
    teacher = mode in {"teacher", "all"}
    training = mode in {"training", "all"}
    student = mode in {"student", "all"}
    tool_runtime = teacher or student

    modules = ["openai"]
    if teacher:
        modules.extend(["sqlalchemy", "langchain", "langchain_openai"])
    if tool_runtime:
        modules.extend(
            [
                "chromadb",
                "langchain_chroma",
                "neo4j",
                "py2neo",
                "sentence_transformers",
                "sqlglot",
            ]
        )
    if training:
        modules.extend(["torch", "transformers", "peft", "accelerate"])
    if student:
        modules.append("sglang")
    if REDIS_URL:
        modules.append("redis")

    report: dict[str, Any] = {
        "mode": mode,
        "configuration": {
            "db_uri_configured": bool(DB_URI),
            "neo4j_uri_configured": bool(NEO4J_URI),
            "redis_enabled": bool(REDIS_URL),
        },
        "paths": {},
        "modules": {name: _module(name) for name in sorted(set(modules))},
    }
    if training:
        report["paths"]["base_model"] = _model_path(DEFAULT_MODEL_PATH)
    if tool_runtime:
        report["paths"].update(
            {
                "embedding_model": _model_path(HF_MODEL_DIR),
                "field_chroma": _path(CHROMA_DB_DIR),
                "rules_chroma": _path(RULES_CHROMA_DB_DIR),
                "tools": _path(DEFAULT_TOOLS_PATH),
            }
        )

    if importlib.util.find_spec("torch") is not None:
        import torch

        report["cuda"] = {
            "available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "bf16_supported": (
                torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            ),
            "devices": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        }
    else:
        report["cuda"] = {"available": False, "reason": "torch_not_installed"}

    failures = []
    if tool_runtime and not DB_URI:
        failures.append("DB_URI 未配置")
    if tool_runtime and not NEO4J_URI:
        failures.append("NEO4J_URI 未配置")
    if teacher and not DASHSCOPE_APIKEY:
        failures.append("DASHSCOPE_APIKEY 未配置")
    failures.extend(
        f"路径不存在: {item['path']}"
        for item in report["paths"].values()
        if not item["ok"]
    )
    failures.extend(
        f"Python 模块未安装: {name}"
        for name, item in report["modules"].items()
        if not item["ok"]
    )
    if training and not report["cuda"]["available"]:
        failures.append("训练模式未检测到 CUDA")
    report["failures"] = failures
    report["ok"] = not failures
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="NL2SQL 微调/运行环境预检")
    parser.add_argument(
        "--mode", choices=["teacher", "training", "student", "all"], default="all"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report(args.mode)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
