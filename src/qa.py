from __future__ import annotations

import time
from typing import Dict, List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate


def build_context(docs: List[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        block = (
            f"[D{i}]\n"
            f"Dosya: {doc.metadata.get('source', 'Bilinmeyen')}\n"
            f"Sayfa: {doc.metadata.get('page', '?')}\n"
            f"Chunk: {doc.metadata.get('chunk_index', '-')}\n"
            f"Seviye: {doc.metadata.get('level', 0)}\n"
            f"Tür: {doc.metadata.get('node_type', 'chunk')}\n"
            f"Strateji Metadata: contextual={doc.metadata.get('contextual_retrieval', False)}, "
            f"late_chunking={doc.metadata.get('late_chunking', False)}\n"
            f"İçerik:\n{doc.page_content}"
        )
        blocks.append(block)
    return "\n\n".join(blocks)


def answer_question(question: str, retriever, llm, cfg: dict) -> Dict:
    start_total = time.time()
    start_ret = time.time()
    retrieved = retriever.retrieve(question)
    retrieval_time = round(time.time() - start_ret, 3)

    docs = retrieved["final_docs"]
    context = build_context(docs)

    start_llm = time.time()
    prompt = PromptTemplate.from_template(cfg["answer"]["answer_template"])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    llm_time = round(time.time() - start_llm, 3)

    return {
        "question": question,
        "answer": answer,
        "sources": docs,
        "summary_hits": retrieved.get("summary_hits", []),
        "final_chunks": retrieved.get("final_chunks", docs),
        "candidate_count": len(retrieved.get("candidate_chunks", [])),
        "graph_hits": retrieved.get("graph_hits", []),
        "strategy": retrieved.get("strategy", "unknown"),
        "steps": retrieved.get("steps", []),
        "queries": retrieved.get("queries", [question]),
        "retrieval_time": retrieval_time,
        "llm_time": llm_time,
        "total_time": round(time.time() - start_total, 3),
    }
