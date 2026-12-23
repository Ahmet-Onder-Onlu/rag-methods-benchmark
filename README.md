# RAG Methods Benchmark

A test bench for comparing retrieval-augmented generation (RAG) strategies on the same documents and questions. Answers are generated locally with Ollama and scored by a Gemini judge, and every run records timing, sources and scores.

A detailed usage guide is available in Turkish: [docs/README.tr.md](docs/README.tr.md).

## Retrieval modes

| Mode | Approach | Index required |
|---|---|---|
| `standard` | Dense retrieval over Chroma and FAISS with reciprocal rank fusion | Base |
| `hybrid` | Dense retrieval combined with BM25-style lexical search | Base |
| `rerank` | Cross-encoder reranking of dense candidates | Base |
| `query_expansion` | LLM rewrites the question into one expanded query | Base |
| `multi_query` | Several generated queries fused into one ranking | Base |
| `agentic` | Selects a retrieval tool based on the question type | Base |
| `self_reflective` | Scores the first retrieval and refines the query if needed | Base |
| `context_aware_chunking` | Chunks that keep document and page context | Base |
| `knowledge_graph` | Term co-occurrence graph fused with dense retrieval | Graph |
| `hierarchical` / `raptor` | Parent–child retrieval over a RAPTOR summary tree | Summary |
| `late_chunking` | Document context added before embedding | Late chunking |
| `contextual` | LLM-written context added to each chunk | Contextual (slow) |
| `fine_tuned_embeddings` | Base index built with a custom embedding model | Rebuilt base |

## Getting started

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull qwen2.5:7b-instruct  # then set llm.model_name in config.yaml to the same name
export GEMINI_API_KEY="..."      # used only for scoring
```

Place PDF, TXT, MD or CSV files in `data/` and build the main indexes:

```bash
python build_rag.py --rag-types standard hierarchical knowledge_graph
```

Explore one mode in the browser:

```bash
streamlit run main_app.py -- --rag-mode hybrid
```

Run and summarise a benchmark:

```bash
python benchmark_rag.py --rag-modes standard hybrid rerank --max-questions 2
python benchmark_summary.py --results-file artifacts/benchmark/results.jsonl
```

## Scoring

| Metric | Weight | Question |
|---|---:|---|
| Accuracy | 0.45 | Does the answer address the question correctly? |
| Source grounding | 0.30 | Is the answer supported by the retrieved sources? |
| Completeness | 0.15 | Are conditions, exceptions and figures covered? |
| Clarity | 0.10 | Is the answer clear and usable? |

Results are appended to `artifacts/benchmark/results.jsonl`, one JSON object per answer. The included results come from short trial runs with very few questions, so they show the output format and should not be read as a ranking of the methods.

## Project structure

```
build_rag.py            builds the indexes
main_app.py             Streamlit interface
benchmark_rag.py        runs and scores the benchmark
benchmark_summary.py    summarises the results
config.yaml             models, chunking and retrieval settings
benchmark/              questions and judge configuration
src/                    ingestion, retrieval, generation and evaluation modules
```
