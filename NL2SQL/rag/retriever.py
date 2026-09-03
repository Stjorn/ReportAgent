from __future__ import annotations

import re
import threading
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from NL2SQL.rag.path_config import CHROMA_DB_DIR, HF_MODEL_DIR, RULES_CHROMA_DB_DIR


class LocalBGEEmbeddings(Embeddings):
    """Thread-safe adapter around one process-wide SentenceTransformer instance."""

    def __init__(self, model_name: str = str(HF_MODEL_DIR)):
        from sentence_transformers import SentenceTransformer

        model_path = Path(model_name)
        if not model_path.exists():
            raise RuntimeError(
                f"Embedding 模型不存在: {model_path}. 请按 NL2SQL/models/README.md 准备模型。"
            )
        self.model = SentenceTransformer(str(model_path))
        self._lock = threading.RLock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return self.model.encode(texts, show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        with self._lock:
            return self.model.encode(text, show_progress_bar=False).tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> LocalBGEEmbeddings:
    return LocalBGEEmbeddings()


@lru_cache(maxsize=8)
def _vector_store(persist_path: str):
    from langchain_chroma import Chroma

    path = Path(persist_path)
    if not path.exists():
        raise RuntimeError(f"Chroma 数据目录不存在: {path}")
    return Chroma(
        persist_directory=str(path),
        embedding_function=get_embeddings(),
    )


def load_retriever(persist_path: str = str(CHROMA_DB_DIR), top_k: int = 1):
    return _vector_store(str(Path(persist_path).resolve())).as_retriever(
        search_kwargs={"k": top_k}
    )


def retrieve_context(
    query: str,
    persist_path: str = str(CHROMA_DB_DIR),
    top_k: int = 1,
) -> list[Document]:
    return load_retriever(persist_path, top_k).invoke(query)


def _normalize_table_name(name: str) -> str:
    cleaned = re.sub(r"[\[\]\s]", "", name or "").casefold()
    return cleaned


def get_field_docs_by_tables(table_names: list[str]) -> list[Document]:
    """Retrieve table documents by normalized metadata rather than vector similarity."""

    requested = {_normalize_table_name(name) for name in table_names if name}
    requested_basenames = {name.rsplit(".", 1)[-1] for name in requested}
    if not requested:
        return []

    db = _vector_store(str(Path(CHROMA_DB_DIR).resolve()))
    payload = db.get(include=["documents", "metadatas"])
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    matches: list[Document] = []
    seen: set[str] = set()
    for content, metadata in zip(documents, metadatas, strict=False):
        metadata = dict(metadata or {})
        table = _normalize_table_name(str(metadata.get("table") or ""))
        basename = table.rsplit(".", 1)[-1]
        if table not in requested and basename not in requested_basenames:
            continue
        identity = table or str(content)
        if identity in seen:
            continue
        seen.add(identity)
        matches.append(Document(page_content=str(content or ""), metadata=metadata))
    return matches


def get_rules_by_knowledgecontent(
    query: str,
    score_threshold: float = 0.5,
    *,
    top_k: int = 5,
) -> list[Document]:
    """Use Chroma's configured relevance conversion instead of `1 - distance`."""

    db = _vector_store(str(Path(RULES_CHROMA_DB_DIR).resolve()))
    matches = db.similarity_search_with_relevance_scores(
        query,
        k=top_k,
        score_threshold=score_threshold,
    )
    documents: list[Document] = []
    for document, relevance in matches:
        document.metadata = dict(document.metadata)
        document.metadata["relevance"] = round(float(relevance), 4)
        documents.append(document)
    return documents


def reset_retriever_caches() -> None:
    """Release cached model/vector-store references for controlled reloads and tests."""

    _vector_store.cache_clear()
    get_embeddings.cache_clear()
