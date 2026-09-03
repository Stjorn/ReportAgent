# 构建向量知识库

import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from NL2SQL.rag.loader import parse_knowledge_from_db, parse_schema_md_by_table
from NL2SQL.rag.path_config import CHROMA_DB_DIR, RULES_CHROMA_DB_DIR, ensure_dirs
from NL2SQL.rag.retriever import get_embeddings, reset_retriever_caches

ensure_dirs()


def _document_id(document: Document) -> str:
    canonical = json.dumps(
        {"content": document.page_content, "metadata": document.metadata},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_document(document: Document) -> Document:
    metadata = {
        str(key): value if isinstance(value, (str, int, float, bool)) else str(value)
        for key, value in document.metadata.items()
        if value is not None
    }
    return Document(page_content=str(document.page_content), metadata=metadata)


def _sync_documents(documents: list[Document], persist_path: str) -> Chroma:
    """Upsert the desired corpus, then remove stale records after a successful write."""

    if not documents:
        raise ValueError("拒绝用空文档集覆盖现有向量库")
    normalized_by_id: dict[str, Document] = {}
    for document in documents:
        normalized = _normalize_document(document)
        normalized_by_id[_document_id(normalized)] = normalized

    store = Chroma(
        persist_directory=str(Path(persist_path).resolve()),
        embedding_function=get_embeddings(),
    )
    desired_ids = list(normalized_by_id)
    store.add_documents(list(normalized_by_id.values()), ids=desired_ids)

    current_ids = set(store.get(include=[]).get("ids") or [])
    stale_ids = sorted(current_ids.difference(desired_ids))
    if stale_ids:
        store.delete(ids=stale_ids)
    reset_retriever_caches()
    return store

def build_chroma_from_md(md_path: str, persist_path: str = str(CHROMA_DB_DIR)):
    with open(md_path, encoding="utf-8") as f:
        md_text = f.read()

    parsed_docs = parse_schema_md_by_table(md_text)
    documents = [
        Document(page_content=doc["content"], metadata=doc["metadata"])
        for doc in parsed_docs
    ]

    _sync_documents(documents, persist_path)
    print(f" 本地向量库（按表切分）构建完成，保存路径：{persist_path}")


def build_chroma_from_knowledge(persist_path: str = str(RULES_CHROMA_DB_DIR)):
    """
    从 knowledge 表构建向量库
    """
    # 获取 knowledge 表的分块数据
    knowledge_chunks = parse_knowledge_from_db()

    if not knowledge_chunks:
        print("未找到 knowledge 表数据，向量库构建终止")
        return None

    # 转换为 Document 对象
    documents = [
        Document(page_content=doc["content"], metadata=doc["metadata"])
        for doc in knowledge_chunks
    ]

    db = _sync_documents(documents, persist_path)
    print(f"Knowledge 向量库构建完成，共处理 {len(documents)} 条知识，保存路径：{persist_path}")
    return db



if __name__ == "__main__":
    schema_doc = Path(__file__).resolve().parents[1] / "docs" / "schema_doc.md"
    build_chroma_from_md(str(schema_doc))
    # build_chroma_from_knowledge()
