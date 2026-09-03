from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine

from NL2SQL.config.settings import DB_URI
from NL2SQL.evaluation.baseline import evaluate_case, summarize
from NL2SQL.evaluation.models import load_eval_cases
from NL2SQL.finetune.native_agent import NativeNL2SQLAgent


def main() -> None:
    parser = argparse.ArgumentParser(description="评测 SGLang NL2SQL student")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="nl2sql-qwen3-0.6b")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--minimum-cases", type=int, default=50)
    args = parser.parse_args()
    if not DB_URI:
        raise RuntimeError("DB_URI 未配置")

    cases = load_eval_cases(args.dataset)
    if args.limit:
        cases = cases[:args.limit]
    if len(cases) < args.minimum_cases:
        raise ValueError(
            f"评测集只有 {len(cases)} 条，低于可信基线要求 {args.minimum_cases} 条；"
            "冒烟测试请显式传 --minimum-cases 1"
        )
    engine = create_engine(DB_URI)
    agent = NativeNL2SQLAgent(base_url=args.base_url, model=args.model)
    results = []
    for index, case in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {case.id}")
        results.append(evaluate_case(
            case,
            engine,
            lambda question, **_: agent.invoke_detailed(question),
        ))
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backend": "student",
        "model": args.model,
        "summary": summarize(results),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
