from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from langchain_core.documents import Document

TOKEN_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9_]+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "") if len(t) > 1]


def lexical_score(query: str, text: str) -> float:
    q = tokenize(query)
    if not q:
        return 0.0
    q_counts = Counter(q)
    t_counts = Counter(tokenize(text))
    if not t_counts:
        return 0.0
    overlap = sum(min(q_counts[t], t_counts.get(t, 0)) for t in q_counts)
    coverage = overlap / max(1, len(q))
    density = overlap / math.sqrt(max(1, sum(t_counts.values())))
    return coverage + density


def dedupe_documents(docs: Iterable[Document], key_field: str = "node_id") -> List[Document]:
    seen = set()
    out: List[Document] = []
    for doc in docs:
        key = str(doc.metadata.get(key_field) or doc.metadata.get("source_path") or hash(doc.page_content))
        if key in seen:
            continue
        seen.add(key)
        out.append(doc)
    return out


def rank_by_lexical(query: str, docs: Sequence[Document], limit: int) -> List[Document]:
    scored = [(doc, lexical_score(query, doc.page_content)) for doc in docs]
    scored.sort(key=lambda item: item[1], reverse=True)
    return [doc for doc, _score in scored[:limit]]


def rrf_merge(result_lists: Sequence[Sequence[Document]], top_n: int, k: int = 60) -> List[Document]:
    scored: Dict[str, Dict] = {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = str(doc.metadata.get("node_id") or hash(doc.page_content))
            if key not in scored:
                scored[key] = {"doc": doc, "score": 0.0}
            scored[key]["score"] += 1.0 / (k + rank)
    ordered = sorted(scored.values(), key=lambda x: x["score"], reverse=True)
    return [item["doc"] for item in ordered[:top_n]]


def short_text(text: str, max_chars: int = 450) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."
