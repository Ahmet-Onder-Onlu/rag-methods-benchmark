from __future__ import annotations

import sys

import streamlit as st

from src.cli import SUPPORTED_RAG_MODES, app_parser
from src.config import apply_cli_overrides, load_config
from src.qa import answer_question
from src.retrieval import load_retrievers


def _parse_args():
    # Streamlit passes args after: streamlit run main_app.py -- --rag-mode rerank
    return app_parser().parse_args(sys.argv[1:])


def main() -> None:
    args = _parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args)

    st.set_page_config(page_title=cfg.get("ui", {}).get("title", "Advanced RAG"), page_icon="📚", layout="wide")

    st.title(cfg.get("ui", {}).get("title", "Advanced RAG"))
    st.caption(cfg.get("ui", {}).get("caption", "Terminal argümanlarıyla seçilebilir RAG stratejileri"))

    with st.sidebar:
        st.header("RAG Ayarları")
        current_mode = cfg.get("retrieval", {}).get("mode", "hierarchical")
        selected_mode = st.selectbox(
            "Sorgu modu",
            SUPPORTED_RAG_MODES,
            index=SUPPORTED_RAG_MODES.index(current_mode) if current_mode in SUPPORTED_RAG_MODES else 0,
            help="Terminalden --rag-mode ile de verebilirsiniz.",
        )
        if selected_mode != current_mode:
            cfg["retrieval"]["mode"] = selected_mode
        st.code(f"streamlit run main_app.py -- --rag-mode {cfg['retrieval']['mode']}")
        st.markdown("**Aktif embedding:**")
        st.caption(cfg["embedding"]["model_name"])
        st.markdown("**Aktif LLM:**")
        st.caption(cfg["llm"]["model_name"])

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    cache_key = f"{cfg['retrieval']['mode']}::{cfg['embedding']['model_name']}::{cfg['paths']['artifacts_dir']}"

    try:
        if st.session_state.get("retriever_cache_key") != cache_key:
            with st.spinner("Retriever ve LLM yükleniyor..."):
                retriever, llm = load_retrievers(cfg)
            st.session_state.retriever = retriever
            st.session_state.llm = llm
            st.session_state.retriever_cache_key = cache_key
        else:
            retriever = st.session_state.retriever
            llm = st.session_state.llm
    except Exception as exc:
        st.error(f"Başlatma hatası: {exc}")
        st.info("Önce index build edin. Örnek: python build_rag.py --rag-types all")
        st.stop()

    question = st.chat_input("Sorunuzu yazın. Örnek: Yandal başvuru, kabul ve devam koşullarını bütüncül özetle")
    if question:
        with st.spinner(f"{cfg['retrieval']['mode']} modu ile retrieval + cevap üretimi çalışıyor..."):
            result = answer_question(question, retriever, llm, cfg)
        st.session_state.chat_history.append(result)

    if not st.session_state.chat_history:
        st.info("Henüz soru sorulmadı.")
        return

    for idx, item in enumerate(reversed(st.session_state.chat_history), start=1):
        st.markdown(f"### {idx}. Soru")
        st.markdown(f"**Soru:** {item['question']}")
        st.markdown(f"**RAG modu:** `{item.get('strategy', '?')}`")
        st.markdown("**Cevap:**")
        st.write(item["answer"])

        st.caption(
            f"Toplam: {item.get('total_time', '?')} sn | "
            f"Retrieval: {item.get('retrieval_time', '?')} sn | "
            f"LLM: {item.get('llm_time', '?')} sn | "
            f"Summary: {len(item.get('summary_hits', []))} | "
            f"Graph: {len(item.get('graph_hits', []))} | "
            f"Aday: {item.get('candidate_count', 0)} | "
            f"Final: {len(item.get('final_chunks', []))}"
        )

        with st.expander("RAG adımları ve kullanılan sorgular"):
            st.markdown("**Adımlar**")
            for step in item.get("steps", []):
                st.write(f"- {step}")
            st.markdown("**Sorgular**")
            for q in item.get("queries", []):
                st.code(q)

        if item.get("summary_hits"):
            with st.expander(f"Üst seviye RAPTOR düğümleri ({len(item['summary_hits'])})"):
                for i, doc in enumerate(item["summary_hits"], start=1):
                    st.markdown(
                        f"**S{i}** | Level: `{doc.metadata.get('level')}` | "
                        f"Type: `{doc.metadata.get('node_type')}` | "
                        f"Children: `{doc.metadata.get('children_count', 0)}`"
                    )
                    st.code(doc.page_content[:2000])
                    st.divider()

        if item.get("graph_hits"):
            with st.expander(f"Knowledge graph eşleşmeleri ({len(item['graph_hits'])})"):
                for i, doc in enumerate(item["graph_hits"], start=1):
                    st.markdown(
                        f"**G{i}** | {doc.metadata.get('source')} | "
                        f"Sayfa: {doc.metadata.get('page')} | Chunk: {doc.metadata.get('chunk_index')}"
                    )
                    st.code(doc.page_content[:1500])
                    st.divider()

        with st.expander(f"Kullanılan final kaynaklar ({len(item['sources'])})"):
            for i, doc in enumerate(item["sources"], start=1):
                st.markdown(
                    f"**D{i}** | {doc.metadata.get('source')} | "
                    f"Sayfa: {doc.metadata.get('page')} | "
                    f"Chunk: {doc.metadata.get('chunk_index')} | "
                    f"Level: {doc.metadata.get('level')} | "
                    f"Type: {doc.metadata.get('node_type')}"
                )
                st.code(doc.page_content[:2000])
                st.divider()


if __name__ == "__main__":
    main()
