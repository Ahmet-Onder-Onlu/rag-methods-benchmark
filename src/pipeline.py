from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, List, Set

from langchain_core.documents import Document

from src.advanced_ingestion import apply_late_chunking_context, build_local_knowledge_graph, contextualize_chunks
from src.config import apply_cli_overrides, load_config
from src.embeddings import create_embeddings
from src.llm import create_llm
from src.pdf_loader import chunk_documents, load_documents
from src.raptor import build_raptor_tree
from src.utils import docs_to_jsonl, ensure_dirs
from src.vectorstores import build_chroma, build_faiss


FAST_ALL_BUILD_TYPES = {
    "standard",
    "context_aware_chunking",
    "late_chunking",
    "hierarchical",
    "raptor",
    "knowledge_graph",
}

FULL_BUILD_TYPES = FAST_ALL_BUILD_TYPES | {"contextual", "fine_tuned_embeddings"}

QUERY_ONLY_BUILD_TYPES = {
    "hybrid",
    "rerank",
    "query_expansion",
    "multi_query",
    "agentic",
    "self_reflective",
}


def normalize_rag_types(types: Iterable[str], contextual_flag: bool = False, late_flag: bool = False) -> Set[str]:
    selected = set(types or ["standard"])
    if "full" in selected:
        selected = set(FULL_BUILD_TYPES)
    elif "all" in selected:
        # all intentionally excludes contextual by default. Contextual retrieval can
        # make one LLM call per chunk and should be enabled explicitly or via full.
        selected = set(FAST_ALL_BUILD_TYPES)

    selected -= QUERY_ONLY_BUILD_TYPES
    selected.discard("fine_tuned_embeddings")  # same build as standard, different embedding model.

    if contextual_flag:
        selected.add("contextual")
    if late_flag:
        selected.add("late_chunking")
    if "raptor" in selected:
        selected.add("hierarchical")
    if "hierarchical" in selected:
        selected.add("raptor")
    if "context_aware_chunking" in selected:
        selected.add("standard")
    if not selected:
        selected.add("standard")
    return selected


def _set_default_paths(cfg: dict) -> None:
    cfg.setdefault("paths", {})
    p = cfg["paths"]
    artifacts_dir = Path(p["artifacts_dir"])
    p.setdefault("chunk_chroma_dir", str(artifacts_dir / "chroma_chunks"))
    p.setdefault("summary_chroma_dir", str(artifacts_dir / "chroma_summaries"))
    p.setdefault("chunk_faiss_dir", str(artifacts_dir / "faiss_chunks"))
    p.setdefault("summary_faiss_dir", str(artifacts_dir / "faiss_summaries"))
    p.setdefault("contextual_chroma_dir", str(artifacts_dir / "chroma_contextual"))
    p.setdefault("contextual_faiss_dir", str(artifacts_dir / "faiss_contextual"))
    p.setdefault("contextual_nodes_jsonl", str(artifacts_dir / "cache" / "contextual_nodes.jsonl"))
    p.setdefault("late_chroma_dir", str(artifacts_dir / "chroma_late"))
    p.setdefault("late_faiss_dir", str(artifacts_dir / "faiss_late"))
    p.setdefault("late_nodes_jsonl", str(artifacts_dir / "cache" / "late_nodes.jsonl"))
    p.setdefault("cache_dir", str(artifacts_dir / "cache"))
    p.setdefault("nodes_jsonl", str(artifacts_dir / "cache" / "all_nodes.jsonl"))
    p.setdefault("graph_json", str(artifacts_dir / "cache" / "knowledge_graph.json"))
    p.setdefault("build_report_json", str(artifacts_dir / "cache" / "build_report.json"))


def _ensure_all_dirs(paths: dict) -> None:
    ensure_dirs(
        [
            paths["artifacts_dir"],
            paths["chunk_chroma_dir"],
            paths["summary_chroma_dir"],
            paths["chunk_faiss_dir"],
            paths["summary_faiss_dir"],
            paths["contextual_chroma_dir"],
            paths["contextual_faiss_dir"],
            paths["late_chroma_dir"],
            paths["late_faiss_dir"],
            paths["cache_dir"],
        ]
    )


def _build_chunk_indexes(docs: List[Document], embeddings, chroma_dir: str, faiss_dir: str, collection_name: str) -> None:
    print(f"{collection_name} Chroma oluşturuluyor...")
    build_chroma(docs, embeddings, chroma_dir, collection_name)
    print(f"{collection_name} FAISS oluşturuluyor...")
    build_faiss(docs, embeddings, faiss_dir)


def run_build_pipeline(config_path: str = "config.yaml", args=None) -> None:
    start = time.time()
    cfg = load_config(config_path)
    if args is not None:
        cfg = apply_cli_overrides(cfg, args)

    _set_default_paths(cfg)
    p = cfg["paths"]
    _ensure_all_dirs(p)

    rag_types = normalize_rag_types(
        getattr(args, "rag_types", cfg.get("build", {}).get("rag_types", ["standard", "hierarchical", "knowledge_graph"])),
        contextual_flag=bool(getattr(args, "contextual", False)),
        late_flag=bool(getattr(args, "late_chunking", False)),
    )
    if getattr(args, "no_raptor", False):
        rag_types.discard("raptor")
        rag_types.discard("hierarchical")
    if getattr(args, "skip_graph", False):
        rag_types.discard("knowledge_graph")

    contextual_max_arg = getattr(args, "contextual_max_chunks", None)
    if contextual_max_arg is not None:
        cfg.setdefault("contextual", {})["max_chunks"] = int(contextual_max_arg)

    if "contextual" in rag_types and cfg.get("contextual", {}).get("max_chunks", 0) <= 0:
        print(
            "UYARI: contextual.max_chunks=0 olduğu için TÜM chunklar için LLM çağrısı yapılacak. "
            "Bu çok uzun sürebilir. Hızlı deneme için örn. --contextual-max-chunks 100 kullanın."
        )

    print(f"Aktif build türleri: {', '.join(sorted(rag_types))}")
    if "contextual" not in rag_types:
        print("Not: 'all' hızlı build contextual enrichment içermez. Contextual için: --rag-types contextual --contextual-max-chunks 100")

    print("Embedding modeli yükleniyor...")
    embeddings = create_embeddings(cfg)

    needs_llm = bool({"raptor", "hierarchical", "contextual"} & rag_types)
    llm = None
    if needs_llm:
        print("LLM yükleniyor...")
        llm = create_llm(cfg)

    data_cfg = cfg.get("data", {})
    globs = data_cfg.get("globs") or [cfg.get("pdf", {}).get("glob", "**/*.pdf"), "**/*.txt", "**/*.md", "**/*.csv"]
    print("Veri dosyaları okunuyor...")
    page_docs = load_documents(p["data_dir"], globs=globs, include_text=True)
    if not page_docs:
        raise ValueError(f"Veri bulunamadı: {p['data_dir']}")
    print(f"Toplam belge/sayfa sayısı: {len(page_docs)}")

    print("Chunk üretimi başlıyor...")
    base_chunk_docs = chunk_documents(
        page_docs=page_docs,
        chunk_size=cfg["chunking"]["chunk_size"],
        chunk_overlap=cfg["chunking"]["chunk_overlap"],
        separators=cfg["chunking"]["separators"],
    )
    print(f"Ham chunk sayısı: {len(base_chunk_docs)}")

    # 1) Always write the standard/base index first. This prevents the benchmark
    # from failing when optional slow strategies are interrupted.
    final_chunk_docs = list(base_chunk_docs)
    summary_docs: List[Document] = []
    all_nodes: List[Document] = list(base_chunk_docs)

    if "raptor" in rag_types or "hierarchical" in rag_types:
        if llm is None:
            llm = create_llm(cfg)
        print("RAPTOR/hierarchical ağacı oluşturuluyor...")
        all_nodes, final_chunk_docs, summary_docs = build_raptor_tree(base_chunk_docs, embeddings, llm, cfg)
        print(f"Toplam düğüm sayısı: {len(all_nodes)}")
        print(f"Chunk düğümleri: {len(final_chunk_docs)}")
        print(f"Summary düğümleri: {len(summary_docs)}")
    else:
        print("RAPTOR/hierarchical kapalı; base chunk index üretilecek.")

    print("Ara kayıtlar yazılıyor...")
    docs_to_jsonl(all_nodes, p["nodes_jsonl"])

    _build_chunk_indexes(final_chunk_docs, embeddings, p["chunk_chroma_dir"], p["chunk_faiss_dir"], "marmara_chunks")

    if summary_docs:
        _build_chunk_indexes(summary_docs, embeddings, p["summary_chroma_dir"], p["summary_faiss_dir"], "marmara_summaries")
    else:
        print("Summary index atlandı: RAPTOR/hierarchical build kapalı veya summary üretilemedi.")

    if "knowledge_graph" in rag_types:
        print("Yerel knowledge graph indexi oluşturuluyor...")
        build_local_knowledge_graph(final_chunk_docs, p["graph_json"], max_terms_per_doc=cfg.get("knowledge_graph", {}).get("max_terms_per_doc", 12))

    optional_reports = {}

    # 2) Optional separate late-chunking index.
    if "late_chunking" in rag_types:
        print("Late-chunking ayrı indexi oluşturuluyor...")
        late_docs = apply_late_chunking_context(base_chunk_docs, max_prefix_chars=cfg.get("late_chunking", {}).get("max_prefix_chars", 700))
        docs_to_jsonl(late_docs, p["late_nodes_jsonl"])
        _build_chunk_indexes(late_docs, embeddings, p["late_chroma_dir"], p["late_faiss_dir"], "marmara_late_chunks")
        optional_reports["late_chunking"] = {"chunk_count": len(late_docs), "faiss_dir": p["late_faiss_dir"]}

    # 3) Optional separate contextual index. This is intentionally after the base
    # index so interrupting it does not destroy standard benchmark readiness.
    if "contextual" in rag_types:
        if llm is None:
            llm = create_llm(cfg)
        print("Contextual retrieval ayrı indexi oluşturuluyor...")
        contextual_docs = contextualize_chunks(base_chunk_docs, llm, cfg)
        docs_to_jsonl(contextual_docs, p["contextual_nodes_jsonl"])
        _build_chunk_indexes(contextual_docs, embeddings, p["contextual_chroma_dir"], p["contextual_faiss_dir"], "marmara_contextual_chunks")
        enriched_count = sum(1 for d in contextual_docs if d.metadata.get("contextual_retrieval"))
        optional_reports["contextual"] = {"chunk_count": len(contextual_docs), "enriched_count": enriched_count, "faiss_dir": p["contextual_faiss_dir"]}

    elapsed = round(time.time() - start, 3)
    report = {
        "rag_types": sorted(rag_types),
        "page_or_document_count": len(page_docs),
        "base_chunk_count": len(base_chunk_docs),
        "chunk_count": len(final_chunk_docs),
        "summary_count": len(summary_docs),
        "nodes_jsonl": p["nodes_jsonl"],
        "graph_json": p.get("graph_json"),
        "optional_indexes": optional_reports,
        "elapsed_seconds": elapsed,
        "embedding_model": cfg["embedding"]["model_name"],
        "llm_model": cfg["llm"]["model_name"],
    }
    Path(p["build_report_json"]).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Tamamlandı.")
    print(json.dumps(report, ensure_ascii=False, indent=2))
