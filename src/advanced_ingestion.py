from __future__ import annotations

from collections import defaultdict
import time
from typing import Dict, Iterable, List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from src.text_processing import short_text, tokenize


def apply_late_chunking_context(chunks: List[Document], max_prefix_chars: int = 700) -> List[Document]:
    """Practical late-chunking style context injection.

    True late chunking pools token embeddings after encoding a whole document. That
    requires embedding-model internals. This implementation keeps the same runtime
    stack and approximates the benefit by adding a compact document/page prefix
    before embedding each chunk.
    """
    grouped: Dict[str, List[Document]] = defaultdict(list)
    for doc in chunks:
        grouped[str(doc.metadata.get("source_path") or doc.metadata.get("source"))].append(doc)

    page_preview: Dict[str, str] = {}
    for _source, docs in grouped.items():
        for doc in docs:
            page_key = f"{doc.metadata.get('source_path')}::p{doc.metadata.get('page')}"
            if page_key not in page_preview:
                same_page = [d.page_content for d in docs if d.metadata.get("page") == doc.metadata.get("page")]
                page_preview[page_key] = short_text(" ".join(same_page), max_prefix_chars)

    output: List[Document] = []
    for doc in chunks:
        page_key = f"{doc.metadata.get('source_path')}::p{doc.metadata.get('page')}"
        prefix = (
            f"[Belge bağlamı | Kaynak: {doc.metadata.get('source')} | "
            f"Sayfa: {doc.metadata.get('page')} | Genel sayfa özeti: {page_preview.get(page_key, '')}]\n\n"
        )
        new_metadata = dict(doc.metadata)
        new_metadata["late_chunking"] = True
        output.append(Document(page_content=prefix + doc.page_content, metadata=new_metadata))
    return output


def contextualize_chunks(chunks: List[Document], llm, cfg: dict) -> List[Document]:
    contextual_cfg = cfg.get("contextual", {})
    max_chunks = contextual_cfg.get("max_chunks", 0)
    max_context_chars = contextual_cfg.get("max_context_chars", 3500)
    prompt_text = contextual_cfg.get(
        "prompt",
        """Aşağıdaki belge parçasına, arama kalitesini artıracak kısa bir Türkçe bağlam cümlesi yaz.\n"
        "Sadece metinden çıkarım yap; yeni bilgi ekleme.\n\n"
        "BELGE/KAYNAK: {source}\n"
        "SAYFA: {page}\n"
        "PARÇA:\n{chunk}\n\n"
        "BAĞLAM CÜMLESİ:""",
    )
    prompt = PromptTemplate.from_template(prompt_text)
    chain = prompt | llm | StrOutputParser()

    output: List[Document] = []
    enrich_limit = len(chunks) if max_chunks <= 0 else min(max_chunks, len(chunks))
    print(f"Contextual enrichment: {enrich_limit}/{len(chunks)} chunk işlenecek.")
    stage_start = time.time()
    for idx, doc in enumerate(chunks, start=1):
        should_enrich = max_chunks <= 0 or idx <= max_chunks
        if should_enrich:
            chunk_start = time.time()
            try:
                context = chain.invoke(
                    {
                        "source": doc.metadata.get("source", "unknown"),
                        "page": doc.metadata.get("page", "?"),
                        "chunk": doc.page_content[:max_context_chars],
                    }
                ).strip()
            except Exception as exc:
                print(f"Contextual enrichment atlandı: {doc.metadata.get('source')} | Hata: {exc}")
                context = ""
            if idx == 1 or idx % 10 == 0 or idx == enrich_limit:
                elapsed = time.time() - stage_start
                per_chunk = elapsed / max(1, min(idx, enrich_limit))
                remaining = max(0, enrich_limit - idx) * per_chunk
                print(
                    f"Contextual progress: {min(idx, enrich_limit)}/{enrich_limit} | "
                    f"son_chunk={time.time() - chunk_start:.1f}s | "
                    f"tahmini_kalan={remaining/60:.1f} dk"
                )
        else:
            context = ""

        new_metadata = dict(doc.metadata)
        new_metadata["contextual_retrieval"] = bool(context)
        if context:
            page_content = f"{context}\n\n{doc.page_content}"
        else:
            page_content = doc.page_content
        output.append(Document(page_content=page_content, metadata=new_metadata))
    return output


def build_local_knowledge_graph(chunks: List[Document], output_path: str, max_terms_per_doc: int = 12) -> None:
    """Build a lightweight local knowledge graph from chunk term co-occurrence.

    This intentionally avoids a Neo4j dependency so the project remains runnable
    from terminal. It creates entity-like term nodes and chunk relations that can
    be searched at query time.
    """
    import json
    from collections import Counter, defaultdict
    from pathlib import Path

    stopwords = {
        "ve", "veya", "ile", "için", "olan", "olarak", "bir", "bu", "şu", "da", "de", "mi", "mı",
        "the", "and", "or", "of", "to", "in", "for", "on", "a", "an", "is", "are",
        "marmara", "üniversitesi", "sayfa", "madde", "göre",
    }
    doc_terms: Dict[str, List[str]] = {}
    term_docs: Dict[str, List[str]] = defaultdict(list)
    node_meta: Dict[str, dict] = {}

    for doc in chunks:
        node_id = str(doc.metadata.get("node_id") or hash(doc.page_content))
        node_meta[node_id] = dict(doc.metadata)
        counts = Counter(t for t in tokenize(doc.page_content) if t not in stopwords and len(t) > 2)
        terms = [t for t, _count in counts.most_common(max_terms_per_doc)]
        doc_terms[node_id] = terms
        for term in terms:
            term_docs[term].append(node_id)

    edges = []
    for term, ids in term_docs.items():
        ids = ids[:80]
        for node_id in ids:
            edges.append({"term": term, "chunk_id": node_id})

    payload = {
        "version": 1,
        "description": "Local term co-occurrence knowledge graph for RAG retrieval.",
        "nodes": node_meta,
        "doc_terms": doc_terms,
        "term_docs": term_docs,
        "edges": edges,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
