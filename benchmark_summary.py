from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse benchmark JSONL and print compact summary")
    parser.add_argument("--results-file", default="artifacts/benchmark/results.jsonl")
    parser.add_argument("--run-id", default=None, help="Sadece belirli run_id için özetle")
    parser.add_argument("--output-json", default=None, help="Opsiyonel summary JSON çıktısı")
    return parser.parse_args()


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Sonuç dosyası bulunamadı: {path}")
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def avg(values: List[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.results_file)
    if args.run_id:
        rows = [r for r in rows if r.get("run_id") == args.run_id]
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("rag_mode", "unknown"))].append(row)

    summary = []
    for mode, items in sorted(grouped.items()):
        summary.append(
            {
                "rag_mode": mode,
                "count": len(items),
                "avg_final_score_0_10": avg([float(i.get("metrics", {}).get("final_score_0_10", 0)) for i in items]),
                "avg_accuracy_0_10": avg([float(i.get("metrics", {}).get("accuracy_0_10", 0)) for i in items]),
                "avg_rag_time_sec": avg([float(i.get("timing", {}).get("rag_time_sec", 0)) for i in items]),
                "avg_inference_time_sec": avg([float(i.get("timing", {}).get("inference_time_sec", 0)) for i in items]),
                "avg_total_time_sec": avg([float(i.get("timing", {}).get("total_time_sec", 0)) for i in items]),
            }
        )
    summary.sort(key=lambda x: x["avg_final_score_0_10"], reverse=True)

    print(json.dumps({"count": len(rows), "summary": summary}, ensure_ascii=False, indent=2))
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"count": len(rows), "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
