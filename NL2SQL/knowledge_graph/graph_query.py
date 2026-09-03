from functools import lru_cache

from neo4j import READ_ACCESS, GraphDatabase, Query

from NL2SQL.config.settings import (
    GRAPH_NAMESPACE,
    NEO4J_DATABASE,
    NEO4J_PASSWORD,
    NEO4J_TIMEOUT_SECONDS,
    NEO4J_URI,
    NEO4J_USER,
    qualify_column_name,
)


@lru_cache(maxsize=1)
def get_driver():
    if not NEO4J_URI or not NEO4J_USER:
        raise RuntimeError("Neo4j 配置不完整")
    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD),
        connection_timeout=NEO4J_TIMEOUT_SECONDS,
        connection_acquisition_timeout=NEO4J_TIMEOUT_SECONDS,
        max_transaction_retry_time=0.1,
    )


class SchemaGraphQuery:
    def __init__(self):
        self.driver = get_driver()

    def _read(self, cypher: str, **parameters):
        with self.driver.session(
            database=NEO4J_DATABASE or None,
            default_access_mode=READ_ACCESS,
        ) as session:
            return list(
                session.run(
                    Query(cypher, timeout=NEO4J_TIMEOUT_SECONDS),
                    parameters,
                )
            )

    def find_paths(self, start_column: str, end_column: str, limit: int = 5):
        """
        查找两列之间的最短路径（返回列节点路径）
        自动补齐 schema 前缀
        """
        start_column = qualify_column_name(start_column)
        end_column = qualify_column_name(end_column)

        query = """
        MATCH p = allShortestPaths(
            (start:Column {namespace: $namespace, name: $start})
            -[:FOREIGN_KEY_TO|HAS_COLUMN*1..5]-
            (end:Column {namespace: $namespace, name: $end})
        )
        RETURN p LIMIT $limit
        """
        result = self._read(
            query,
            namespace=GRAPH_NAMESPACE,
            start=start_column,
            end=end_column,
            limit=max(1, min(limit, 10)),
        )
        return [item["p"] for item in result]

    def find_path(self, start_column: str, end_column: str):
        paths = self.find_paths(start_column, end_column, limit=1)
        return paths[0] if paths else None

    def extract_tables_from_path(self, path):
        """
        从路径中提取涉及的表名
        """
        tables = set()
        for node in path.nodes:
            if "Table" in node.labels:
                tables.add(node["name"])
            elif "Column" in node.labels:
                table_name = node["name"].rsplit(".", 1)[0]
                tables.add(table_name)
        return sorted(tables)

    def metadata(self) -> dict:
        result = self._read(
            "MATCH (n:SchemaGraphMetadata {namespace: $namespace}) RETURN n LIMIT 1",
            namespace=GRAPH_NAMESPACE,
        )
        return dict(result[0]["n"]) if result else {}

if __name__ == "__main__":
    sq = SchemaGraphQuery()
    p = sq.find_path("dbo.ST_PPTN_R.STCD", "dbo.ST_ADDVCD_D.ADDVCD")
    if p:
        print("路径节点：", [n["name"] for n in p.nodes])
        print("涉及表：", sq.extract_tables_from_path(p))
    else:
        print("没找到路径")
