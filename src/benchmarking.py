from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

import yaml
from langchain_core.documents import Document

from src.cli import SUPPORTED_RAG_MODES
from src.config import apply_cli_overrides, deep_update, load_config
from src.qa import answer_question
from src.retrieval import load_retrievers
from src.text_processing import short_text


DEFAULT_SCORE_KEYS = ["accuracy", "source_grounding", "completeness", "clarity"]


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_relative(base_file: str, value: str) -> str:
    p = Path(value)
    if p.is_absolute():
        return str(p)
    return str((Path(base_file).resolve().parent.parent / p).resolve())


def load_questions(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Questions JSON bulunamadı: {path}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        questions = payload
    else:
        questions = payload.get("questions", [])
    if not questions:
        raise ValueError("Questions JSON içinde soru bulunamadı. Beklenen format: {'questions': [...]} veya [...].")
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(questions, start=1):
        prompt = item.get("prompt") or item.get("question")
        if not prompt:
            raise ValueError(f"{idx}. soru için prompt/question alanı eksik.")
        normalized.append(
            {
                "id": str(item.get("id") or f"q{idx:03d}"),
                "prompt": str(prompt),
                "expected_answer": str(item.get("expected_answer") or item.get("reference_answer") or ""),
                "tags": item.get("tags", []),
                "metadata": item.get("metadata", {}),
            }
        )
    return normalized


def doc_to_source(doc: Document, max_chars: int = 1000) -> Dict[str, Any]:
    metadata = dict(doc.metadata or {})
    return {
        "source": metadata.get("source"),
        "source_path": metadata.get("source_path"),
        "page": metadata.get("page"),
        "chunk_index": metadata.get("chunk_index"),
        "node_id": metadata.get("node_id"),
        "level": metadata.get("level"),
        "node_type": metadata.get("node_type"),
        "preview": short_text(doc.page_content, max_chars),
    }


def build_sources_text(sources: List[Dict[str, Any]], max_chars: int = 9000) -> str:
    blocks = []
    for i, source in enumerate(sources, start=1):
        blocks.append(
            f"[D{i}] source={source.get('source')} page={source.get('page')} chunk={source.get('chunk_index')}\n"
            f"{source.get('preview', '')}"
        )
    return short_text("\n\n".join(blocks), max_chars)


def safe_json_loads(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def clamp_score(value: Any, minimum: float = 0.0, maximum: float = 10.0) -> float:
    try:
        score = float(value)
    except Exception:
        score = 0.0
    return max(minimum, min(maximum, score))


def weighted_score(scores: Dict[str, float], weights: Dict[str, float], score_min: float, score_max: float) -> Dict[str, float]:
    total_weight = sum(float(weights.get(k, 0.0)) for k in DEFAULT_SCORE_KEYS)
    if total_weight <= 0:
        weights = {"accuracy": 1.0, "source_grounding": 0.0, "completeness": 0.0, "clarity": 0.0}
        total_weight = 1.0
    raw = sum(scores[k] * float(weights.get(k, 0.0)) for k in DEFAULT_SCORE_KEYS) / total_weight
    denom = max(1e-9, score_max - score_min)
    normalized = ((raw - score_min) / denom) * 10.0
    normalized = max(0.0, min(10.0, normalized))
    return {
        "weighted_score_0_10": round(raw, 4),
        "final_score_0_10": round(normalized, 4),
        "min_score_possible": score_min,
        "max_score_possible": score_max,
    }


class GeminiJudge:
    def __init__(self, judge_cfg: Dict[str, Any]):
        self.cfg = judge_cfg
        self.model = judge_cfg.get("model", "gemini-3-flash-preview")
        try:
            from google import genai  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "google-genai paketi bulunamadı. Kurulum: pip install google-genai"
            ) from exc
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise RuntimeError("GEMINI_API_KEY veya GOOGLE_API_KEY environment variable tanımlı değil.")
        self.client = genai.Client()

    def judge(self, *, question: str, expected_answer: str, answer: str, sources: List[Dict[str, Any]], rag_mode: str) -> Dict[str, Any]:
        source_text = build_sources_text(sources)
        expected_block = expected_answer.strip() or "Referans cevap verilmedi. Değerlendirmeyi soru, model cevabı ve getirilen kaynak parçalarına göre yap."
        prompt = f"""
Sen bir RAG benchmark hakemisin. Görevin, verilen cevabın soruyu karşılayıp karşılamadığını ve getirilen kaynaklara dayanıp dayanmadığını ölçmek.

PUANLAR 0-10 ARASI OLMALI:
- accuracy: Cevap soruya doğru cevap veriyor mu? Referans cevap varsa onunla uyumlu mu?
- source_grounding: Cevap getirilen kaynak parçalarıyla destekleniyor mu? Kaynak dışı iddia var mı?
- completeness: Soru kapsamındaki önemli koşul, istisna, süre, oran, madde veya alt başlıklar yeterince kapsanmış mı?
- clarity: Cevap açık, sade ve kullanılabilir mi?

Sert davran:
- Kaynakta olmayan kesin iddiaları düşür.
- Soruya temas etmeyen ama uzun cevapları ödüllendirme.
- Doğru kaynak gelmiş ancak cevap eksikse completeness düşük olsun.
- Kaynak alakasızsa source_grounding düşük olsun.

RAG_MODE: {rag_mode}
SORU:
{question}

REFERANS/BEKLENEN CEVAP:
{expected_block}

MODEL CEVABI:
{answer}

GETİRİLEN KAYNAKLAR:
{source_text}

Sadece geçerli JSON döndür. Markdown yazma.
Beklenen şema:
{{
  "accuracy": 0,
  "source_grounding": 0,
  "completeness": 0,
  "clarity": 0,
  "rationale": "kısa gerekçe",
  "verdict": "pass|warn|fail"
}}
""".strip()
        config = {
            "temperature": float(self.cfg.get("temperature", 0.0)),
            "response_mime_type": "application/json",
        }
        try:
            response = self.client.models.generate_content(model=self.model, contents=prompt, config=config)
        except TypeError:
            # Older SDK fallback.
            response = self.client.models.generate_content(model=self.model, contents=prompt)
        payload = safe_json_loads(getattr(response, "text", "") or str(response))
        return payload


class NoJudge:
    def __init__(self, judge_cfg: Dict[str, Any]):
        self.model = "none"

    def judge(self, *, question: str, expected_answer: str, answer: str, sources: List[Dict[str, Any]], rag_mode: str) -> Dict[str, Any]:
        return {
            "accuracy": 0,
            "source_grounding": 0,
            "completeness": 0,
            "clarity": 0,
            "rationale": "Judge kapalı olduğu için puan üretilmedi.",
            "verdict": "warn",
        }


def create_judge(judge_cfg: Dict[str, Any]):
    provider = str(judge_cfg.get("provider", "gemini")).lower()
    if provider in {"none", "off", "disabled", "skip"}:
        return NoJudge(judge_cfg)
    if provider != "gemini":
        raise ValueError(f"Desteklenmeyen judge provider: {provider}. Geçerli: gemini veya none")
    return GeminiJudge(judge_cfg)


def append_jsonl(path: str, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def expand_modes(modes: Iterable[str]) -> List[str]:
    mode_list = list(modes or [])
    if not mode_list or "all" in mode_list:
        return list(SUPPORTED_RAG_MODES)
    invalid = [m for m in mode_list if m not in SUPPORTED_RAG_MODES]
    if invalid:
        raise ValueError(f"Geçersiz rag mode: {invalid}. Geçerli modlar: {SUPPORTED_RAG_MODES}")
    return mode_list


def benchmark_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG benchmark runner with Gemini judge")
    parser.add_argument("--config", default="config.yaml", help="Ana RAG config.yaml")
    parser.add_argument("--benchmark-config", default="benchmark/benchmark_config.yaml", help="Benchmark YAML config")
    parser.add_argument("--questions-file", default=None, help="Benchmark soru JSON dosyası")
    parser.add_argument("--results-file", default=None, help="Append edilecek JSONL sonuç dosyası")
    parser.add_argument("--rag-modes", nargs="+", default=None, help="Test edilecek RAG modları veya all")
    parser.add_argument("--run-name", default=None, help="Koşuya verilecek okunabilir ad")
    parser.add_argument("--judge-model", default=None, help="Gemini judge model adı")
    parser.add_argument("--judge-provider", default=None, choices=["gemini", "none"], help="Judge provider")
    parser.add_argument("--max-questions", type=int, default=None, help="İlk N soruyu çalıştır")
    parser.add_argument("--data-dir", default=None, help="Ana config override")
    parser.add_argument("--artifacts-dir", default=None, help="Ana config override")
    parser.add_argument("--embedding-model", default=None, help="Ana config override")
    parser.add_argument("--llm-model", default=None, help="Ana config override")
    parser.add_argument("--chunk-size", type=int, default=None, help="Ana config override")
    parser.add_argument("--chunk-overlap", type=int, default=None, help="Ana config override")
    return parser


def run_benchmark(args: argparse.Namespace) -> None:
    bench_cfg_path = args.benchmark_config
    bench_cfg = load_yaml(bench_cfg_path)
    benchmark_cfg = bench_cfg.get("benchmark", {})
    judge_cfg = bench_cfg.get("judge", {})

    if args.judge_model:
        judge_cfg["model"] = args.judge_model
    if args.judge_provider:
        judge_cfg["provider"] = args.judge_provider

    questions_file = args.questions_file or benchmark_cfg.get("questions_file", "benchmark/questions.json")
    results_file = args.results_file or benchmark_cfg.get("results_file", "artifacts/benchmark/results.jsonl")
    questions_file = resolve_relative(bench_cfg_path, questions_file)
    results_file = resolve_relative(bench_cfg_path, results_file)

    questions = load_questions(questions_file)
    max_questions = args.max_questions if args.max_questions is not None else benchmark_cfg.get("max_questions")
    if max_questions:
        questions = questions[: int(max_questions)]

    modes = expand_modes(args.rag_modes or benchmark_cfg.get("rag_modes", ["hierarchical"]))
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    run_name = args.run_name or benchmark_cfg.get("run_name") or benchmark_cfg.get("name") or "rag_benchmark"

    base_cfg = load_config(args.config)
    base_cfg = apply_cli_overrides(base_cfg, args)

    judge = create_judge(judge_cfg)
    weights = judge_cfg.get("weights", {}) or {}
    score_min = float(judge_cfg.get("score_min", 0))
    score_max = float(judge_cfg.get("score_max", 10))
    passing_score = float(judge_cfg.get("passing_score", 7.0))

    print(f"Benchmark başladı | run_id={run_id} | modes={','.join(modes)} | soru_sayısı={len(questions)}")
    print(f"Sonuçlar append edilecek: {results_file}")

    for mode in modes:
        mode_cfg = deep_update(base_cfg, {"retrieval": {"mode": mode}})
        print(f"\n=== RAG mode: {mode} ===")
        mode_load_error: Optional[str] = None
        retriever = None
        llm = None
        try:
            retriever, llm = load_retrievers(mode_cfg)
        except Exception as exc:
            mode_load_error = f"load_error: {type(exc).__name__}: {exc}"
            print(mode_load_error)

        for q_index, question_item in enumerate(questions, start=1):
            prompt = question_item["prompt"]
            print(f"[{mode} | {q_index}/{len(questions)}] {question_item['id']} çalışıyor...")
            error: Optional[str] = None
            answer_result: Dict[str, Any]
            try:
                if mode_load_error:
                    raise RuntimeError(mode_load_error)
                answer_result = answer_question(prompt, retriever, llm, mode_cfg)
            except Exception as exc:
                error = f"answer_error: {type(exc).__name__}: {exc}"
                answer_result = {
                    "question": prompt,
                    "answer": "",
                    "sources": [],
                    "retrieval_time": 0.0,
                    "llm_time": 0.0,
                    "total_time": 0.0,
                    "strategy": mode,
                    "steps": [],
                    "queries": [prompt],
                    "summary_hits": [],
                    "graph_hits": [],
                    "candidate_count": 0,
                    "final_chunks": [],
                }

            source_items = [doc_to_source(doc) for doc in answer_result.get("sources", [])]
            judge_start = time.time()
            if error:
                judge_payload = {
                    "accuracy": 0,
                    "source_grounding": 0,
                    "completeness": 0,
                    "clarity": 0,
                    "rationale": error,
                    "verdict": "fail",
                }
            else:
                try:
                    judge_payload = judge.judge(
                        question=prompt,
                        expected_answer=question_item.get("expected_answer", ""),
                        answer=answer_result.get("answer", ""),
                        sources=source_items,
                        rag_mode=mode,
                    )
                except Exception as exc:
                    error = f"judge_error: {type(exc).__name__}: {exc}"
                    judge_payload = {
                        "accuracy": 0,
                        "source_grounding": 0,
                        "completeness": 0,
                        "clarity": 0,
                        "rationale": error,
                        "verdict": "fail",
                    }
            judge_time = round(time.time() - judge_start, 3)

            scores = {key: clamp_score(judge_payload.get(key), score_min, score_max) for key in DEFAULT_SCORE_KEYS}
            computed = weighted_score(scores, weights, score_min, score_max)
            verdict = str(judge_payload.get("verdict") or "warn").lower()
            if computed["final_score_0_10"] >= passing_score and verdict not in {"fail"}:
                normalized_verdict = "pass"
            elif computed["final_score_0_10"] < max(4.0, passing_score * 0.55):
                normalized_verdict = "fail"
            else:
                normalized_verdict = "warn"

            record = {
                "schema_version": "rag_benchmark.v1",
                "run_id": run_id,
                "run_name": run_name,
                "timestamp_utc": now_utc_iso(),
                "question_id": question_item["id"],
                "prompt": prompt,
                "expected_answer": question_item.get("expected_answer", ""),
                "tags": question_item.get("tags", []),
                "rag_mode": mode,
                "answer": answer_result.get("answer", ""),
                "sources": source_items,
                "timing": {
                    "rag_time_sec": float(answer_result.get("retrieval_time", 0.0)),
                    "inference_time_sec": float(answer_result.get("llm_time", 0.0)),
                    "total_time_sec": float(answer_result.get("total_time", 0.0)),
                    "judge_time_sec": judge_time,
                },
                "metrics": {
                    "accuracy_0_10": round(scores["accuracy"], 4),
                    "source_grounding_0_10": round(scores["source_grounding"], 4),
                    "completeness_0_10": round(scores["completeness"], 4),
                    "clarity_0_10": round(scores["clarity"], 4),
                    **computed,
                    "verdict": normalized_verdict,
                },
                "judge": {
                    "provider": str(judge_cfg.get("provider", "gemini")),
                    "model": getattr(judge, "model", judge_cfg.get("model")),
                    "rationale": str(judge_payload.get("rationale", "")),
                    "raw_verdict": str(judge_payload.get("verdict", "")),
                },
                "rag_debug": {
                    "strategy_reported": answer_result.get("strategy", mode),
                    "queries": answer_result.get("queries", [prompt]),
                    "steps": answer_result.get("steps", []),
                    "summary_hit_count": len(answer_result.get("summary_hits", [])),
                    "graph_hit_count": len(answer_result.get("graph_hits", [])),
                    "candidate_count": int(answer_result.get("candidate_count", 0)),
                    "final_chunk_count": len(answer_result.get("final_chunks", [])),
                },
                "error": error,
            }
            append_jsonl(results_file, record)
            print(
                f"score={record['metrics']['final_score_0_10']} | "
                f"acc={record['metrics']['accuracy_0_10']} | "
                f"rag={record['timing']['rag_time_sec']}s | "
                f"infer={record['timing']['inference_time_sec']}s | "
                f"verdict={record['metrics']['verdict']}"
            )

    print("\nBenchmark tamamlandı.")
    print(f"Append sonuç dosyası: {results_file}")


if __name__ == "__main__":
    run_benchmark(benchmark_parser().parse_args())
