import hashlib
import json
import os
import re

from py2neo import Graph, Node, Relationship

from NL2SQL.config.settings import (
    DB_SCHEMA,
    DB_URI,
    GRAPH_NAMESPACE,
    INCLUDE_TABLES,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    qualify_column_name,
    qualify_table_name,
)
from NL2SQL.database import create_database_engine
from NL2SQL.schema_cache import get_cache_status
from NL2SQL.schema_engine.m_schema import MSchema
from NL2SQL.schema_engine.schema_engine import SchemaEngine


def _parse_examples(raw: str) -> list[str]:
    if not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _load_mschema_from_cache() -> MSchema | None:
    cache_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "schema_cache",
        "schema.json",
    )
    if not os.path.exists(cache_path):
        return None

    with open(cache_path, encoding="utf-8") as f:
        payload = json.load(f)

    cached_dump = payload.get("mschema_dump")
    if isinstance(cached_dump, dict) and cached_dump.get("tables"):
        mschema_obj = MSchema()
        mschema_obj.db_id = cached_dump.get("db_id", "Anonymous")
        mschema_obj.schema = cached_dump.get("schema", DB_SCHEMA)
        mschema_obj.tables = cached_dump.get("tables", {})
        mschema_obj.foreign_keys = cached_dump.get("foreign_keys", [])
        print(f"命中结构化 schema 缓存: {cache_path}")
        return mschema_obj

    schema_text = payload.get("schema_data", "")
    if not schema_text:
        return None

    print(f"命中文本 schema 缓存: {cache_path}")
    mschema_obj = MSchema(db_id=payload.get("db_id", ""), schema=DB_SCHEMA)
    current_table = None
    in_fk_section = False

    for raw_line in schema_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "【Foreign keys】":
            in_fk_section = True
            current_table = None
            continue
        if in_fk_section:
            if "=" in line:
                left, right = line.split("=", 1)
                left_parts = left.split(".")
                right_parts = right.split(".")
                if len(left_parts) >= 2 and len(right_parts) >= 2:
                    mschema_obj.add_foreign_key(
                        left_parts[-2],
                        left_parts[-1],
                        DB_SCHEMA,
                        right_parts[-2],
                        right_parts[-1],
                    )
            continue

        table_match = re.match(r"^# Table:\s+(?:[^.]+\.)?([A-Za-z0-9_]+)", line)
        if table_match:
            current_table = table_match.group(1)
            mschema_obj.add_table(current_table, fields={}, comment="")
            continue

        if not current_table or line in {"[", "]"}:
            continue

        field_match = re.match(r"^\(([^:]+):([^,)\]]+)(.*)\),?$", line)
        if not field_match:
            continue

        field_name = field_match.group(1).strip()
        field_type = field_match.group(2).strip()
        extras = field_match.group(3)
        primary_key = "Primary Key" in extras
        examples_match = re.search(r"Examples:\s*\[(.*)\]", extras)
        examples = _parse_examples(examples_match.group(1)) if examples_match else []

        mschema_obj.add_field(
            current_table,
            field_name,
            field_type=field_type,
            primary_key=primary_key,
            examples=examples,
        )

    return mschema_obj

def _load_manual_relations() -> list[dict[str, str]]:
    manual_fk_path = os.path.join(os.path.dirname(__file__), "table_relations.json")
    if not os.path.exists(manual_fk_path):
        return []
    with open(manual_fk_path, encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, list):
        raise ValueError("table_relations.json 顶层必须是数组")
    for index, relation in enumerate(payload):
        if not isinstance(relation, dict) or not relation.get("from") or not relation.get("to"):
            raise ValueError(f"table_relations.json 第 {index + 1} 项缺少 from/to")
    return payload


def _replace_graph_transactionally(graph: Graph, mschema_obj: MSchema) -> int:
    """Replace one namespace atomically so failed rebuilds leave the old graph intact."""

    manual_fks = _load_manual_relations()
    cache_status = get_cache_status()
    metadata_node = Node(
        "SchemaGraphMetadata",
        id=f"{GRAPH_NAMESPACE}:metadata",
        namespace=GRAPH_NAMESPACE,
        schema_fingerprint=cache_status["schema_fingerprint"],
        schema_cache_format=cache_status["format_version"],
        relations_fingerprint=hashlib.sha256(
            json.dumps(manual_fks, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    )

    transaction = graph.begin()
    try:
        transaction.run(
            "MATCH (n {namespace: $namespace}) DETACH DELETE n",
            namespace=GRAPH_NAMESPACE,
        )
        transaction.merge(metadata_node, "SchemaGraphMetadata", "id")

        for table, table_info in mschema_obj.tables.items():
            fq_table = qualify_table_name(table)
            table_node = Node(
                "Table",
                id=f"{GRAPH_NAMESPACE}:{fq_table}",
                namespace=GRAPH_NAMESPACE,
                name=fq_table,
                comment=table_info.get("comment", ""),
            )
            transaction.merge(table_node, "Table", "id")

            for field_name, field_info in table_info["fields"].items():
                fq_col = qualify_column_name(f"{table}.{field_name}")
                col_node = Node(
                    "Column",
                    id=f"{GRAPH_NAMESPACE}:{fq_col}",
                    namespace=GRAPH_NAMESPACE,
                    name=fq_col,
                    type=field_info.get("type", ""),
                    comment=field_info.get("comment", ""),
                )
                transaction.merge(col_node, "Column", "id")
                transaction.merge(Relationship(table_node, "HAS_COLUMN", col_node))
                transaction.merge(Relationship(col_node, "HAS_COLUMN", table_node))

        relations = [
            (f"{table1}.{col1}", f"{table2}.{col2}")
            for table1, col1, _, table2, col2 in mschema_obj.foreign_keys
        ]
        relations.extend((relation["from"], relation["to"]) for relation in manual_fks)
        for source, target in relations:
            source_name = qualify_column_name(source)
            target_name = qualify_column_name(target)
            source_node = Node(
                "Column",
                id=f"{GRAPH_NAMESPACE}:{source_name}",
                namespace=GRAPH_NAMESPACE,
                name=source_name,
            )
            target_node = Node(
                "Column",
                id=f"{GRAPH_NAMESPACE}:{target_name}",
                namespace=GRAPH_NAMESPACE,
                name=target_name,
            )
            transaction.merge(source_node, "Column", "id")
            transaction.merge(target_node, "Column", "id")
            transaction.merge(Relationship(source_node, "FOREIGN_KEY_TO", target_node))
            transaction.merge(Relationship(target_node, "FOREIGN_KEY_TO", source_node))
        graph.commit(transaction)
    except Exception:
        if not transaction.closed:
            graph.rollback(transaction)
        raise
    return len(manual_fks)


def build_schema_graph():
    """
    优先从缓存读取表结构，未命中时尝试连接数据库。
    结合 table_relations.json 中的人工关联，在事务内替换当前命名空间的图谱。
    """
    # 连接 Neo4j
    graph = Graph(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD)
    )

    mschema_obj = _load_mschema_from_cache()
    if mschema_obj is None:
        print("未命中 schema 缓存，回退为现场连库读取结构...")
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

    print(f"事务化替换 Neo4j 命名空间: {GRAPH_NAMESPACE}")
    manual_count = _replace_graph_transactionally(graph, mschema_obj)
    print(f"已加载 {manual_count} 条人工外键关系。")

    print("知识图谱构建完成！")

if __name__ == "__main__":
    build_schema_graph()
