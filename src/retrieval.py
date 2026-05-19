from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from src.embeddings import create_embeddings
from src.llm import create_llm
from src.text_processing import dedupe_documents, lexical_score, rank_by_lexical, rrf_merge, tokenize
from src.utils import build_node_maps, docs_from_jsonl
from src.vectorstores import faiss_index_exists, load_chroma, load_faiss, reciprocal_rank_fusion


def _doc_from_tuple_list(results: Sequence) -> List[Document]:
    docs: List[Document] = []
    for item in results:
        if isinstance(item, Document):
            docs.append(item)
        elif isinstance(item, (tuple, list)) and item:
            docs.append(item[0])
    return docs


def _llm_text(llm, prompt: str) -> str:
    response = llm.invoke(prompt)
    if hasattr(response, "content"):
        return str(response.content).strip()
    return str(response).strip()


def _safe_load_json(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


class StandardRetriever:
    strategy_name = "standard"

    def __init__(self, chunk_chroma, chunk_faiss, all_chunks: List[Document], cfg: dict):
        self.chunk_chroma = chunk_chroma
        self.chunk_faiss = chunk_faiss
        self.all_chunks = all_chunks
        self.cfg = cfg

    def dense_search(self, question: str, limit: Optional[int] = None, pool: Optional[int] = None) -> List[Document]:
        retrieval_cfg = self.cfg.get("retrieval", {})
        limit = limit or retrieval_cfg.get("final_top_k", 6)
        pool = pool or retrieval_cfg.get("chunk_candidate_pool", max(limit * 4, 20))
        result_lists: List[List] = []
        try:
            result_lists.append(self.chunk_chroma.similarity_search_with_relevance_scores(question, k=pool))
        except Exception as exc:
            print(f"Chroma araması atlandı: {exc}")
        try:
            result_lists.append(self.chunk_faiss.similarity_search_with_score(question, k=pool))
        except Exception as exc:
            print(f"FAISS araması atlandı: {exc}")
        if not result_lists:
            return rank_by_lexical(question, self.all_chunks, limit)
        return reciprocal_rank_fusion(result_lists, top_n=limit)

    def retrieve(self, question: str) -> Dict:
        docs = self.dense_search(question, limit=self.cfg["retrieval"].get("final_top_k", 6))
        return {
            "strategy": self.strategy_name,
            "steps": ["Dense vector search: Chroma + FAISS reciprocal-rank fusion"],
            "queries": [question],
            "summary_hits": [],
            "candidate_chunks": docs,
            "final_docs": docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": docs,
            "graph_hits": [],
        }


class HybridRetriever(StandardRetriever):
    strategy_name = "hybrid"

    def retrieve(self, question: str) -> Dict:
        limit = self.cfg["retrieval"].get("final_top_k", 6)
        pool = self.cfg["retrieval"].get("chunk_candidate_pool", 80)
        dense = self.dense_search(question, limit=pool, pool=pool)
        lexical = rank_by_lexical(question, self.all_chunks, limit=pool)
        docs = rrf_merge([dense, lexical], top_n=limit)
        return {
            "strategy": self.strategy_name,
            "steps": ["Dense vector search", "Local lexical/BM25-style search", "RRF fusion"],
            "queries": [question],
            "summary_hits": [],
            "candidate_chunks": dedupe_documents(dense + lexical),
            "final_docs": docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": docs,
            "graph_hits": [],
        }


class HierarchicalRetriever(StandardRetriever):
    strategy_name = "hierarchical"

    def __init__(self, chunk_chroma, summary_chroma, chunk_faiss, summary_faiss, node_maps: Dict, all_chunks: List[Document], cfg: dict):
        super().__init__(chunk_chroma, chunk_faiss, all_chunks, cfg)
        self.summary_chroma = summary_chroma
        self.summary_faiss = summary_faiss
        self.node_by_id = node_maps["by_id"]
        self.children = node_maps["children"]

    def _summary_search(self, question: str) -> List[Document]:
        if self.summary_chroma is None or self.summary_faiss is None:
            return []
        retrieval_cfg = self.cfg["retrieval"]
        result_lists = []
        try:
            result_lists.append(
                self.summary_chroma.similarity_search_with_relevance_scores(
                    question,
                    k=retrieval_cfg.get("summary_top_k_chroma", 8),
                )
            )
        except Exception as exc:
            print(f"Summary Chroma araması atlandı: {exc}")
        try:
            result_lists.append(
                self.summary_faiss.similarity_search_with_score(
                    question,
                    k=retrieval_cfg.get("summary_top_k_faiss", 8),
                )
            )
        except Exception as exc:
            print(f"Summary FAISS araması atlandı: {exc}")
        if not result_lists:
            return []
        return reciprocal_rank_fusion(result_lists, top_n=retrieval_cfg.get("summary_fused_top_k", 4))

    def _expand_to_chunks(self, summary_docs: List[Document]) -> List[Document]:
        depth_limit = self.cfg["retrieval"].get("candidate_child_expansion_depth", 3)
        fetch_limit = self.cfg["retrieval"].get("child_fetch_limit_per_summary", 80)
        collected: List[Document] = []
        seen: Set[str] = set()

        for summary_doc in summary_docs:
            root_id = str(summary_doc.metadata.get("node_id", ""))
            if not root_id:
                continue

            queue = deque([(root_id, 0)])
            local_count = 0
            while queue and local_count < fetch_limit:
                node_id, depth = queue.popleft()
                child_ids = self.children.get(node_id, [])
                for child_id in child_ids:
                    if child_id in seen:
                        continue
                    child_doc = self.node_by_id.get(child_id)
                    if child_doc is None:
                        continue
                    seen.add(child_id)
                    if int(child_doc.metadata.get("level", 0)) == 0:
                        collected.append(child_doc)
                        local_count += 1
                    elif depth + 1 <= depth_limit:
                        queue.append((child_id, depth + 1))

        return collected

    def _rank_chunks(self, question: str, candidate_chunks: List[Document]) -> List[Document]:
        if not candidate_chunks:
            return []
        limit = self.cfg["retrieval"].get("final_top_k", 6)
        dense_ranked = self.dense_search(question, limit=self.cfg["retrieval"].get("chunk_candidate_pool", 80))
        dense_ids = {str(doc.metadata.get("node_id")): doc for doc in dense_ranked}
        candidate_ids = {str(doc.metadata.get("node_id")) for doc in candidate_chunks}
        overlap = [dense_ids[node_id] for node_id in dense_ids if node_id in candidate_ids]
        if len(overlap) < limit:
            overlap.extend(rank_by_lexical(question, candidate_chunks, limit=limit * 2))
        return dedupe_documents(overlap)[:limit]

    def retrieve(self, question: str) -> Dict:
        summary_docs = self._summary_search(question)
        if not summary_docs:
            fallback = super().retrieve(question)
            fallback["strategy"] = self.strategy_name
            fallback["steps"].insert(0, "Summary index bulunamadı; standard dense retrieval fallback kullanıldı")
            return fallback
        candidate_chunks = self._expand_to_chunks(summary_docs)
        final_chunks = self._rank_chunks(question, candidate_chunks)

        if self.cfg["retrieval"].get("include_summary_docs_in_context", True):
            summary_keep = self.cfg["retrieval"].get("include_summary_docs_count", 2)
            context_docs = summary_docs[:summary_keep] + final_chunks
        else:
            context_docs = final_chunks

        return {
            "strategy": self.strategy_name,
            "steps": [
                "Top-level RAPTOR summary search",
                "Summary children expanded down to level=0 chunks",
                "Candidate chunks reranked with dense retrieval",
            ],
            "queries": [question],
            "summary_hits": summary_docs,
            "candidate_chunks": candidate_chunks,
            "final_docs": context_docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": final_chunks,
            "graph_hits": [],
        }


class RerankRetriever(StandardRetriever):
    strategy_name = "rerank"
    _cross_encoder = None

    def _load_cross_encoder(self):
        if RerankRetriever._cross_encoder is not None:
            return RerankRetriever._cross_encoder
        model_name = self.cfg.get("reranking", {}).get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        try:
            from sentence_transformers import CrossEncoder

            RerankRetriever._cross_encoder = CrossEncoder(model_name)
        except Exception as exc:
            print(f"CrossEncoder yüklenemedi; lexical fallback kullanılacak: {exc}")
            RerankRetriever._cross_encoder = False
        return RerankRetriever._cross_encoder

    def retrieve(self, question: str) -> Dict:
        limit = self.cfg["retrieval"].get("final_top_k", 6)
        candidate_limit = self.cfg.get("reranking", {}).get("candidate_limit", max(limit * 5, 25))
        candidates = self.dense_search(question, limit=candidate_limit, pool=candidate_limit)
        model = self._load_cross_encoder()
        if model:
            pairs = [[question, doc.page_content] for doc in candidates]
            scores = model.predict(pairs)
            ranked_pairs = sorted(zip(candidates, scores), key=lambda item: float(item[1]), reverse=True)
            docs = [doc for doc, _score in ranked_pairs[:limit]]
            step = "Cross-encoder reranking"
        else:
            docs = rank_by_lexical(question, candidates, limit=limit)
            step = "Lexical reranking fallback"
        return {
            "strategy": self.strategy_name,
            "steps": ["Candidate retrieval from dense index", step],
            "queries": [question],
            "summary_hits": [],
            "candidate_chunks": candidates,
            "final_docs": docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": docs,
            "graph_hits": [],
        }


class QueryExpansionRetriever(StandardRetriever):
    strategy_name = "query_expansion"

    def __init__(self, base: StandardRetriever, llm, cfg: dict):
        super().__init__(base.chunk_chroma, base.chunk_faiss, base.all_chunks, cfg)
        self.llm = llm

    def expand(self, question: str) -> str:
        prompt = self.cfg.get("query_expansion", {}).get(
            "prompt",
            "Kullanıcının kısa sorusunu retrieval için Türkçe olarak daha açıklayıcı tek bir arama sorusuna genişlet. "
            "Niyetini değiştirme, sadece ilgili terimleri ekle. Sadece genişletilmiş soruyu yaz.\n\nSoru: {question}",
        )
        try:
            expanded = _llm_text(self.llm, prompt.format(question=question))
            return expanded.split("\n")[0].strip() or question
        except Exception as exc:
            print(f"Query expansion başarısız; orijinal soru kullanılacak: {exc}")
            return question

    def retrieve(self, question: str) -> Dict:
        expanded = self.expand(question)
        docs = self.dense_search(expanded, limit=self.cfg["retrieval"].get("final_top_k", 6))
        return {
            "strategy": self.strategy_name,
            "steps": ["LLM ile tek genişletilmiş query üretildi", "Expanded query ile dense retrieval"],
            "queries": [question, expanded],
            "summary_hits": [],
            "candidate_chunks": docs,
            "final_docs": docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": docs,
            "graph_hits": [],
        }


class MultiQueryRetriever(StandardRetriever):
    strategy_name = "multi_query"

    def __init__(self, base: StandardRetriever, llm, cfg: dict):
        super().__init__(base.chunk_chroma, base.chunk_faiss, base.all_chunks, cfg)
        self.llm = llm

    def make_queries(self, question: str) -> List[str]:
        n_queries = self.cfg.get("multi_query", {}).get("n_queries", 4)
        prompt = self.cfg.get("multi_query", {}).get(
            "prompt",
            "Aynı bilgi ihtiyacı için {n} farklı Türkçe arama sorgusu üret. Her satıra sadece bir sorgu yaz.\n\nSoru: {question}",
        )
        queries = [question]
        try:
            text = _llm_text(self.llm, prompt.format(question=question, n=n_queries - 1))
            for line in text.splitlines():
                q = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
                if q and q.lower() not in {x.lower() for x in queries}:
                    queries.append(q)
        except Exception as exc:
            print(f"Multi-query üretimi başarısız; fallback kullanılacak: {exc}")
            queries.extend([
                f"{question} şartları koşulları",
                f"{question} başvuru süre kurul komisyon",
                f"{question} istisnalar sınırlar maddeler",
            ])
        return queries[:n_queries]

    def retrieve(self, question: str) -> Dict:
        limit = self.cfg["retrieval"].get("final_top_k", 6)
        per_query = self.cfg.get("multi_query", {}).get("per_query_k", limit * 2)
        queries = self.make_queries(question)
        result_lists = [self.dense_search(q, limit=per_query, pool=per_query) for q in queries]
        docs = rrf_merge(result_lists, top_n=limit)
        return {
            "strategy": self.strategy_name,
            "steps": ["LLM ile çoklu query üretildi", "Her query ayrı arandı", "Sonuçlar RRF ile birleştirildi"],
            "queries": queries,
            "summary_hits": [],
            "candidate_chunks": dedupe_documents([doc for docs in result_lists for doc in docs]),
            "final_docs": docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": docs,
            "graph_hits": [],
        }


class KnowledgeGraphRetriever(StandardRetriever):
    strategy_name = "knowledge_graph"

    def __init__(self, base: StandardRetriever, graph_json: str, node_by_id: Dict[str, Document], cfg: dict):
        super().__init__(base.chunk_chroma, base.chunk_faiss, base.all_chunks, cfg)
        self.graph = _safe_load_json(graph_json)
        self.node_by_id = node_by_id

    def graph_search(self, question: str, limit: int) -> List[Document]:
        if not self.graph:
            return []
        term_docs: Dict[str, List[str]] = self.graph.get("term_docs", {})
        doc_terms: Dict[str, List[str]] = self.graph.get("doc_terms", {})
        scores: Dict[str, float] = {}
        query_terms = tokenize(question)
        for term in query_terms:
            for node_id in term_docs.get(term, []):
                scores[node_id] = scores.get(node_id, 0.0) + 2.0
                # Pull immediate neighborhood through shared terms.
                for related_term in doc_terms.get(node_id, [])[:5]:
                    if related_term == term:
                        continue
                    for related_id in term_docs.get(related_term, [])[:10]:
                        scores[related_id] = scores.get(related_id, 0.0) + 0.25
        ranked_ids = [node_id for node_id, _score in sorted(scores.items(), key=lambda item: item[1], reverse=True)]
        docs = [self.node_by_id[node_id] for node_id in ranked_ids if node_id in self.node_by_id]
        return docs[:limit]

    def retrieve(self, question: str) -> Dict:
        limit = self.cfg["retrieval"].get("final_top_k", 6)
        graph_docs = self.graph_search(question, limit=self.cfg.get("knowledge_graph", {}).get("candidate_limit", 30))
        dense_docs = self.dense_search(question, limit=self.cfg["retrieval"].get("chunk_candidate_pool", 80))
        if graph_docs:
            docs = rrf_merge([graph_docs, dense_docs], top_n=limit)
            step = "Local graph term-neighborhood search + dense fusion"
        else:
            docs = dense_docs[:limit]
            step = "Graph index bulunamadı/eşleşmedi; dense fallback"
        return {
            "strategy": self.strategy_name,
            "steps": [step],
            "queries": [question],
            "summary_hits": [],
            "candidate_chunks": dedupe_documents(graph_docs + dense_docs),
            "final_docs": docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": docs,
            "graph_hits": graph_docs[:limit],
        }


class SelfReflectiveRetriever(StandardRetriever):
    strategy_name = "self_reflective"

    def __init__(self, base: StandardRetriever, llm, cfg: dict):
        super().__init__(base.chunk_chroma, base.chunk_faiss, base.all_chunks, cfg)
        self.llm = llm

    def relevance_grade(self, question: str, docs: List[Document]) -> float:
        if not docs:
            return 0.0
        lexical = sum(lexical_score(question, d.page_content) for d in docs[:3]) / max(1, min(3, len(docs)))
        prompt = self.cfg.get("self_reflective", {}).get(
            "grade_prompt",
            "Aşağıdaki sonuçlar soruyu cevaplamaya ne kadar uygun? 1 ile 5 arasında sadece sayı yaz.\n\nSoru: {question}\n\nSonuçlar:\n{context}",
        )
        try:
            context = "\n\n".join(d.page_content[:600] for d in docs[:3])
            text = _llm_text(self.llm, prompt.format(question=question, context=context))
            match = re.search(r"[1-5]", text)
            llm_score = float(match.group(0)) if match else 3.0
        except Exception:
            llm_score = 3.0
        return (lexical + llm_score) / 2.0

    def refine_query(self, question: str) -> str:
        prompt = self.cfg.get("self_reflective", {}).get(
            "refine_prompt",
            "Soru için retrieval sonuçları zayıf kaldı. Aynı niyeti koruyarak daha iyi tek bir Türkçe arama sorgusu yaz. Sadece sorguyu yaz.\n\nSoru: {question}",
        )
        try:
            return _llm_text(self.llm, prompt.format(question=question)).splitlines()[0].strip() or question
        except Exception:
            return f"{question} koşullar maddeler istisnalar"

    def retrieve(self, question: str) -> Dict:
        limit = self.cfg["retrieval"].get("final_top_k", 6)
        initial = self.dense_search(question, limit=limit)
        grade = self.relevance_grade(question, initial)
        queries = [question]
        steps = [f"İlk retrieval yapıldı; relevance grade ≈ {round(grade, 2)}"]
        final_docs = initial
        threshold = self.cfg.get("self_reflective", {}).get("min_grade", 3.0)
        if grade < threshold:
            refined = self.refine_query(question)
            queries.append(refined)
            refined_docs = self.dense_search(refined, limit=limit)
            final_docs = rrf_merge([initial, refined_docs], top_n=limit)
            steps.append("Grade düşük olduğu için query refine edildi ve ikinci arama yapıldı")
        else:
            steps.append("Grade yeterli; ikinci arama yapılmadı")
        return {
            "strategy": self.strategy_name,
            "steps": steps,
            "queries": queries,
            "summary_hits": [],
            "candidate_chunks": final_docs,
            "final_docs": final_docs[: self.cfg["answer"].get("max_context_docs", 8)],
            "final_chunks": final_docs,
            "graph_hits": [],
        }


class AgenticRetriever(StandardRetriever):
    strategy_name = "agentic"

    def __init__(self, tools: Dict[str, StandardRetriever], cfg: dict):
        # Base retriever is always present.
        base = tools["standard"]
        super().__init__(base.chunk_chroma, base.chunk_faiss, base.all_chunks, cfg)
        self.tools = tools

    def choose_tool(self, question: str) -> str:
        q = question.lower()
        if any(k in q for k in ["ilişki", "bağlantı", "ortak", "fark", "kimlerle", "hangi kavramlar"]):
            return "knowledge_graph" if "knowledge_graph" in self.tools else "hybrid"
        if any(k in q for k in ["bütüncül", "özetle", "tüm", "karşılaştır", "genel"]):
            return "hierarchical" if "hierarchical" in self.tools else "multi_query"
        if any(k in q for k in ["emin", "kontrol", "doğrula", "kanıt"]):
            return "self_reflective" if "self_reflective" in self.tools else "rerank"
        if any(k in q for k in ["şart", "koşul", "oran", "süre", "gano", "kredi", "tarih"]):
            return "rerank" if "rerank" in self.tools else "standard"
        return "hybrid" if "hybrid" in self.tools else "standard"

    def retrieve(self, question: str) -> Dict:
        selected = self.choose_tool(question)
        result = self.tools[selected].retrieve(question)
        result["strategy"] = self.strategy_name
        result.setdefault("steps", [])
        result["steps"] = [f"Agentic router selected tool: {selected}"] + result["steps"]
        return result


class AliasRetriever(StandardRetriever):
    def __init__(self, base: StandardRetriever, strategy_name: str, note: str, cfg: dict):
        super().__init__(base.chunk_chroma, base.chunk_faiss, base.all_chunks, cfg)
        self.strategy_name = strategy_name
        self.note = note

    def retrieve(self, question: str) -> Dict:
        result = super().retrieve(question)
        result["strategy"] = self.strategy_name
        result["steps"].insert(0, self.note)
        return result


def _summary_indexes_exist(cfg: dict) -> bool:
    return faiss_index_exists(cfg["paths"].get("summary_faiss_dir", ""))


def _load_optional_summary(cfg: dict, embedding_model):
    if not _summary_indexes_exist(cfg):
        return None, None
    summary_chroma = load_chroma(embedding_model, cfg["paths"]["summary_chroma_dir"], "marmara_summaries")
    summary_faiss = load_faiss(embedding_model, cfg["paths"]["summary_faiss_dir"])
    return summary_chroma, summary_faiss


def _load_nodes_or_fallback(path: str, fallback: List[Document]) -> List[Document]:
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        try:
            return docs_from_jsonl(str(p))
        except Exception as exc:
            print(f"Ek node dosyası okunamadı, fallback kullanılacak: {p} | {exc}")
    return fallback


def _make_optional_index_retriever(
    *,
    cfg: dict,
    embedding_model,
    chroma_dir: str,
    faiss_dir: str,
    collection_name: str,
    nodes_jsonl: str,
    fallback_base: StandardRetriever,
    strategy_name: str,
    ready_note: str,
    fallback_note: str,
) -> AliasRetriever:
    if faiss_index_exists(faiss_dir):
        docs = _load_nodes_or_fallback(nodes_jsonl, fallback_base.all_chunks)
        docs = [doc for doc in docs if int(doc.metadata.get("level", 0)) == 0]
        base = StandardRetriever(
            load_chroma(embedding_model, chroma_dir, collection_name),
            load_faiss(embedding_model, faiss_dir),
            docs,
            cfg,
        )
        return AliasRetriever(base, strategy_name, ready_note, cfg)
    return AliasRetriever(fallback_base, strategy_name, fallback_note, cfg)


def load_retrievers(cfg: dict):
    embedding_model = create_embeddings(cfg)
    llm = create_llm(cfg)

    chunk_chroma = load_chroma(embedding_model, cfg["paths"]["chunk_chroma_dir"], "marmara_chunks")
    chunk_faiss = load_faiss(embedding_model, cfg["paths"]["chunk_faiss_dir"])

    nodes_path = Path(cfg["paths"]["nodes_jsonl"])
    if not nodes_path.exists():
        raise FileNotFoundError(
            f"Node cache bulunamadı: {nodes_path}\n"
            "Önce build çalıştırın: python build_rag.py --rag-types standard hierarchical knowledge_graph"
        )
    all_nodes = docs_from_jsonl(str(nodes_path))
    node_maps = build_node_maps(all_nodes)
    all_chunks = [doc for doc in all_nodes if int(doc.metadata.get("level", 0)) == 0]

    standard = StandardRetriever(chunk_chroma, chunk_faiss, all_chunks, cfg)
    hybrid = HybridRetriever(chunk_chroma, chunk_faiss, all_chunks, cfg)
    rerank = RerankRetriever(chunk_chroma, chunk_faiss, all_chunks, cfg)
    summary_chroma, summary_faiss = _load_optional_summary(cfg, embedding_model)
    hierarchical = HierarchicalRetriever(chunk_chroma, summary_chroma, chunk_faiss, summary_faiss, node_maps, all_chunks, cfg)
    query_expansion = QueryExpansionRetriever(standard, llm, cfg)
    multi_query = MultiQueryRetriever(standard, llm, cfg)
    graph = KnowledgeGraphRetriever(standard, cfg["paths"].get("graph_json", ""), node_maps["by_id"], cfg)
    self_reflective = SelfReflectiveRetriever(standard, llm, cfg)

    tools: Dict[str, StandardRetriever] = {
        "standard": standard,
        "hybrid": hybrid,
        "rerank": rerank,
        "hierarchical": hierarchical,
        "raptor": hierarchical,
        "query_expansion": query_expansion,
        "multi_query": multi_query,
        "knowledge_graph": graph,
        "self_reflective": self_reflective,
    }
    tools["agentic"] = AgenticRetriever(tools, cfg)
    tools["contextual"] = _make_optional_index_retriever(
        cfg=cfg,
        embedding_model=embedding_model,
        chroma_dir=cfg["paths"].get("contextual_chroma_dir", ""),
        faiss_dir=cfg["paths"].get("contextual_faiss_dir", ""),
        collection_name="marmara_contextual_chunks",
        nodes_jsonl=cfg["paths"].get("contextual_nodes_jsonl", ""),
        fallback_base=standard,
        strategy_name="contextual",
        ready_note="Contextual Retrieval: ayrı contextual index kullanıldı",
        fallback_note="Contextual Retrieval index bulunamadı; standard dense retrieval fallback kullanıldı",
    )
    tools["context_aware_chunking"] = AliasRetriever(
        standard,
        "context_aware_chunking",
        "Context-aware chunking: RecursiveCharacterTextSplitter ile metadata korunarak oluşturulmuş base chunk index kullanıldı",
        cfg,
    )
    tools["late_chunking"] = _make_optional_index_retriever(
        cfg=cfg,
        embedding_model=embedding_model,
        chroma_dir=cfg["paths"].get("late_chroma_dir", ""),
        faiss_dir=cfg["paths"].get("late_faiss_dir", ""),
        collection_name="marmara_late_chunks",
        nodes_jsonl=cfg["paths"].get("late_nodes_jsonl", ""),
        fallback_base=standard,
        strategy_name="late_chunking",
        ready_note="Late chunking: ayrı prefix-context index kullanıldı",
        fallback_note="Late chunking index bulunamadı; standard dense retrieval fallback kullanıldı",
    )
    tools["fine_tuned_embeddings"] = AliasRetriever(
        standard,
        "fine_tuned_embeddings",
        "Fine-tuned embeddings: --embedding-model ile verilen modelle oluşturulmuş base index kullanılır; model/path verilmediyse standart embeddingdir",
        cfg,
    )

    mode = cfg.get("retrieval", {}).get("mode", "hierarchical")
    retriever = tools.get(mode)
    if retriever is None:
        raise ValueError(f"Bilinmeyen rag_mode: {mode}. Geçerli modlar: {', '.join(sorted(tools))}")
    return retriever, llm
