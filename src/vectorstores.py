import json
import shutil
from pathlib import Path
from typing import Any, List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma


def _reset_dir(path: str) -> None:
    p = Path(path)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def faiss_index_exists(path: str) -> bool:
    return Path(path).joinpath("index.faiss").exists() and Path(path).joinpath("index.pkl").exists()


def _sanitize_metadata_value(value: Any):
    if value is None:
        return None
    if isinstance(value, list):
        if len(value) == 0:
            return None
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, dict):
        if len(value) == 0:
            return None
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def sanitize_documents_for_chroma(documents: List[Document]) -> List[Document]:
    sanitized_docs: List[Document] = []
    for doc in documents:
        clean_metadata = {}
        for key, value in doc.metadata.items():
            clean_value = _sanitize_metadata_value(value)
            if clean_value is not None:
                clean_metadata[key] = clean_value
        sanitized_docs.append(Document(page_content=doc.page_content, metadata=clean_metadata))
    return sanitized_docs


def build_chroma(documents: List[Document], embedding_model, persist_dir: str, collection_name: str) -> Chroma:
    if not documents:
        raise ValueError(f"Chroma index için document listesi boş: {persist_dir}")
    _reset_dir(persist_dir)
    clean_docs = sanitize_documents_for_chroma(documents)
    return Chroma.from_documents(
        documents=clean_docs,
        embedding=embedding_model,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def build_faiss(documents: List[Document], embedding_model, persist_dir: str) -> FAISS:
    if not documents:
        raise ValueError(f"FAISS index için document listesi boş: {persist_dir}")
    _reset_dir(persist_dir)
    store = FAISS.from_documents(documents, embedding_model)
    store.save_local(persist_dir)
    return store


def load_chroma(embedding_model, persist_dir: str, collection_name: str) -> Chroma:
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_model,
        collection_name=collection_name,
    )


def load_faiss(embedding_model, persist_dir: str) -> FAISS:
    if not faiss_index_exists(persist_dir):
        raise FileNotFoundError(
            "FAISS index bulunamadı: "
            f"{Path(persist_dir).joinpath('index.faiss')}\n"
            "Önce temel indexi oluşturun:\n"
            "  python build_rag.py --rag-types standard hierarchical knowledge_graph\n"
            "Contextual gibi yavaş modlar bitmeden benchmark başlatılırsa bu hata görülür."
        )
    return FAISS.load_local(
        persist_dir,
        embedding_model,
        allow_dangerous_deserialization=True,
    )


def reciprocal_rank_fusion(result_lists: List[List[Tuple[Document, float]]], top_n: int) -> List[Document]:
    scored = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            if not item:
                continue
            doc = item[0]
            key = str(doc.metadata.get("node_id") or hash(doc.page_content))
            if key not in scored:
                scored[key] = {"doc": doc, "score": 0.0}
            scored[key]["score"] += 1.0 / (60 + rank)

    ordered = sorted(scored.values(), key=lambda x: x["score"], reverse=True)
    return [item["doc"] for item in ordered[:top_n]]
