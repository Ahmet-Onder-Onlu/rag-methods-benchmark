from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml


def _resolve_path(base_dir: Path, value: Any) -> Any:
    if not isinstance(value, str):
        return value
    p = Path(value)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_dir = Path(config_path).resolve().parent
    cfg.setdefault("paths", {})
    for key, value in list(cfg["paths"].items()):
        if key.endswith("_dir") or key.endswith("_path") or key.endswith("_json") or key.endswith("_jsonl"):
            cfg["paths"][key] = _resolve_path(base_dir, value)

    return cfg


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update a config dictionary without mutating the original."""
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def apply_cli_overrides(cfg: Dict[str, Any], args: Any) -> Dict[str, Any]:
    """Apply argparse values that may be shared by build and app entrypoints."""
    updates: Dict[str, Any] = {"paths": {}, "retrieval": {}, "embedding": {}, "llm": {}, "chunking": {}}

    data_dir = getattr(args, "data_dir", None)
    if data_dir:
        updates["paths"]["data_dir"] = str(Path(data_dir).resolve())

    artifacts_dir = getattr(args, "artifacts_dir", None)
    if artifacts_dir:
        art = Path(artifacts_dir).resolve()
        updates["paths"].update(
            {
                "artifacts_dir": str(art),
                "chunk_chroma_dir": str(art / "chroma_chunks"),
                "summary_chroma_dir": str(art / "chroma_summaries"),
                "chunk_faiss_dir": str(art / "faiss_chunks"),
                "summary_faiss_dir": str(art / "faiss_summaries"),
                "cache_dir": str(art / "cache"),
                "contextual_chroma_dir": str(art / "chroma_contextual"),
                "contextual_faiss_dir": str(art / "faiss_contextual"),
                "contextual_nodes_jsonl": str(art / "cache" / "contextual_nodes.jsonl"),
                "late_chroma_dir": str(art / "chroma_late"),
                "late_faiss_dir": str(art / "faiss_late"),
                "late_nodes_jsonl": str(art / "cache" / "late_nodes.jsonl"),
                "nodes_jsonl": str(art / "cache" / "all_nodes.jsonl"),
                "graph_json": str(art / "cache" / "knowledge_graph.json"),
                "build_report_json": str(art / "cache" / "build_report.json"),
            }
        )

    if getattr(args, "rag_mode", None):
        updates["retrieval"]["mode"] = args.rag_mode

    if getattr(args, "embedding_model", None):
        updates["embedding"]["model_name"] = args.embedding_model

    if getattr(args, "llm_model", None):
        updates["llm"]["model_name"] = args.llm_model

    if getattr(args, "chunk_size", None):
        updates["chunking"]["chunk_size"] = int(args.chunk_size)

    if getattr(args, "chunk_overlap", None) is not None:
        updates["chunking"]["chunk_overlap"] = int(args.chunk_overlap)

    # Drop empty override sections.
    updates = {k: v for k, v in updates.items() if v}
    return deep_update(cfg, updates)
