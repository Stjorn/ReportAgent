import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from NL2SQL.config.settings import DB_SCHEMA, DB_URI, INCLUDE_TABLES
from NL2SQL.database import create_database_engine
from NL2SQL.schema_engine.schema_engine import SchemaEngine


def _without_examples(value):
    if isinstance(value, dict):
        return {
            key: _without_examples(item)
            for key, item in value.items()
            if key != "examples"
        }
    if isinstance(value, list):
        return [_without_examples(item) for item in value]
    return value

def main():
    parser = argparse.ArgumentParser(description="生成或检查 NL2SQL schema 缓存")
    parser.add_argument("--check-only", action="store_true", help="只检查现场 schema 是否与缓存一致")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent
    cache_dir = project_root / "schema_cache"
    # 确保递归创建目录，避免上层目录缺失时报错
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "schema.json"

    print("正在生成 schema 缓存（现场连库）...")
    db_engine = create_database_engine(DB_URI)
    try:
        schema_engine = SchemaEngine(
            engine=db_engine,
            schema=DB_SCHEMA,
            include_tables=INCLUDE_TABLES,
        )
        mschema_obj = schema_engine.mschema
    finally:
        db_engine.dispose()
    schema_text = mschema_obj.to_mschema()
    mschema_dump = mschema_obj.dump()

    txt = (schema_text or "").replace("\r\n", "\n")
    tables_count = len(re.findall(r'(?mi)^\s*#\s*Table\s*:', txt))

    payload = {
        "format_version": 2,
        "schema_data": schema_text,
        "mschema_dump": mschema_dump,
        "timestamp": int(time.time()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "schema_fingerprint": hashlib.sha256(
            json.dumps(
                _without_examples(mschema_dump),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "tables_count": tables_count,
    }

    if args.check_only:
        if not cache_file.exists():
            raise SystemExit("schema 缓存不存在")
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached_fingerprint = cached.get("schema_fingerprint") or hashlib.sha256(
            str(cached.get("schema_data") or "").encode("utf-8")
        ).hexdigest()
        if cached_fingerprint != payload["schema_fingerprint"]:
            raise SystemExit("检测到数据库 schema 与缓存不一致，请重新生成缓存并重建图谱/向量库")
        print("schema 缓存与现场数据库一致")
        return

    temporary = cache_file.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    temporary.replace(cache_file)

    print(f"已写入缓存：{cache_file}")
    print(f"表数≈{tables_count}，时间={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(payload['timestamp']))}")

if __name__ == "__main__":
    main()
