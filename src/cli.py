from __future__ import annotations

import argparse

SUPPORTED_RAG_MODES = [
    "standard",
    "hybrid",
    "rerank",
    "query_expansion",
    "multi_query",
    "agentic",
    "knowledge_graph",
    "contextual",
    "context_aware_chunking",
    "late_chunking",
    "hierarchical",
    "raptor",
    "self_reflective",
    "fine_tuned_embeddings",
]

SUPPORTED_BUILD_TYPES = [
    "standard",
    "hybrid",
    "rerank",
    "query_expansion",
    "multi_query",
    "agentic",
    "context_aware_chunking",
    "contextual",
    "late_chunking",
    "hierarchical",
    "raptor",
    "knowledge_graph",
    "self_reflective",
    "fine_tuned_embeddings",
    "all",
    "full",
]


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="config.yaml", help="YAML config dosyası")
    parser.add_argument("--data-dir", default=None, help="PDF/TXT/MD veri klasörü")
    parser.add_argument("--artifacts-dir", default=None, help="Index ve cache çıktılarının klasörü")
    parser.add_argument("--embedding-model", default=None, help="HF/SentenceTransformer embedding modeli veya fine-tuned model path")
    parser.add_argument("--llm-model", default=None, help="Ollama model adı, örn. qwen2.5:7b-instruct")
    parser.add_argument("--chunk-size", type=int, default=None, help="Chunk karakter boyutu")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Chunk overlap karakter sayısı")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG index build pipeline")
    add_common_args(parser)
    parser.add_argument(
        "--rag-types",
        nargs="+",
        choices=SUPPORTED_BUILD_TYPES,
        default=["standard", "hierarchical", "knowledge_graph"],
        help="Build altyapıları. all=hızlı/benchmark çekirdekleri; full=contextual dahil yavaş tam build.",
    )
    parser.add_argument("--contextual", action="store_true", help="Chunklara LLM ile belge bağlamı ekle")
    parser.add_argument("--contextual-max-chunks", type=int, default=None, help="Contextual enrichment için işlenecek maksimum chunk. 0=tümü")
    parser.add_argument("--late-chunking", action="store_true", help="Pratik late-chunking yaklaşımını aç")
    parser.add_argument("--no-raptor", action="store_true", help="RAPTOR/hierarchical summary tree üretme")
    parser.add_argument("--skip-graph", action="store_true", help="Yerel knowledge graph indexini üretme")
    return parser


def app_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Streamlit RAG UI")
    add_common_args(parser)
    parser.add_argument(
        "--rag-mode",
        choices=SUPPORTED_RAG_MODES,
        default=None,
        help="Sorgu sırasında kullanılacak RAG modu",
    )
    return parser
