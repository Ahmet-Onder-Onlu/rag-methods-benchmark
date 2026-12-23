# Marmara Advanced RAG Benchmark Lab

Bu proje; aynı veri seti üzerinde farklı RAG stratejilerini kurmak, Streamlit ile denemek ve Gemini judge modeliyle parse edilebilir benchmark üretmek için hazırlanmıştır.

Temel hedef:

1. `data/` klasörüne PDF/TXT/MD/CSV verilerini koy.
2. `build_rag.py` ile önce indexleri üret.
3. `main_app.py` ile RAG çıktısını elle kontrol et.
4. `benchmark_rag.py` ile modları aynı soru setinde ölç.
5. Sonuçları `artifacts/benchmark/results.jsonl` dosyasına append ederek biriktir.

> Önemli düzeltme: Önceki sürümde `--rag-types all` contextual retrieval'i index yazılmadan önce başlatabiliyordu. Contextual enrichment chunk başına LLM çağrısı yaptığı için çok uzun sürüyor ve yarıda kalırsa `artifacts/faiss_chunks/index.faiss` oluşmuyordu. Bu sürümde temel FAISS/Chroma index önce yazılır; contextual ve late-chunking ayrı opsiyonel indexler olarak üretilir.

---

## Desteklenen RAG modları

| Mod | Açıklama | Ek build gerekir mi? |
|---|---|---:|
| `standard` | Chroma + FAISS dense retrieval, RRF fusion | Evet: base index |
| `hybrid` | Dense retrieval + lexical/BM25-benzeri arama | Hayır, base index yeterli |
| `rerank` | Dense adayları CrossEncoder ile yeniden sıralar | Hayır, base index yeterli |
| `query_expansion` | Soruyu LLM ile tek genişletilmiş arama sorgusuna çevirir | Hayır, base index yeterli |
| `multi_query` | Birden çok arama sorgusu üretir, sonuçları RRF ile birleştirir | Hayır, base index yeterli |
| `agentic` | Soru tipine göre uygun retrieval aracını seçer | Hayır, base index yeterli; graph/summary varsa kullanır |
| `knowledge_graph` | Yerel term co-occurrence graph + dense fusion | Evet: graph index |
| `contextual` | Chunklara LLM ile kısa bağlam eklenmiş ayrı indexi kullanır | Opsiyonel, yavaş |
| `context_aware_chunking` | Metadata ve belge/sayfa bağlamı korunmuş base chunk index | Hayır, base index yeterli |
| `late_chunking` | Pratik late-chunking: chunk embedding öncesi belge/sayfa prefix bağlamı | Opsiyonel, ayrı index |
| `hierarchical` | RAPTOR summary tree üzerinden parent-child retrieval | Evet: summary index |
| `raptor` | `hierarchical` ile aynı retriever alias'ı | Evet: summary index |
| `self_reflective` | İlk retrieval kalitesini puanlar; düşükse sorguyu refine eder | Hayır, base index yeterli |
| `fine_tuned_embeddings` | Verilen özel embedding modeliyle kurulan base indexi kullanır | Evet: aynı modelle yeniden build |

---

## Proje yapısı

```text
marmara_advanced_rag/
├── build_rag.py
├── main_app.py
├── benchmark_rag.py
├── benchmark_summary.py
├── config.yaml
├── requirements.txt
├── data/
├── benchmark/
│   ├── benchmark_config.yaml
│   └── questions.json
├── artifacts/
│   ├── chroma_chunks/          # base dense index
│   ├── faiss_chunks/           # base FAISS index
│   ├── chroma_summaries/       # RAPTOR summary index
│   ├── faiss_summaries/
│   ├── chroma_contextual/      # contextual ayrı index
│   ├── faiss_contextual/
│   ├── chroma_late/            # late-chunking ayrı index
│   ├── faiss_late/
│   ├── cache/
│   └── benchmark/results.jsonl
└── src/
```

---

## 1) Kurulum

Python 3.10+ önerilir.

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

Ollama LLM için:

```bash
ollama pull qwen2.5:7b-instruct
ollama serve
```

Gemini judge için API key:

```bash
export GEMINI_API_KEY="BURAYA_API_KEY"
# Windows PowerShell:
# $env:GEMINI_API_KEY="BURAYA_API_KEY"
```

Ana cevap üretim LLM'i Ollama'dır. Gemini sadece benchmark judge olarak kullanılır.

---

## 2) Veri ekleme

```bash
mkdir -p data
cp /path/to/files/*.pdf data/
```

Windows PowerShell örneği:

```powershell
mkdir data
copy C:\Users\Truva\Desktop\veriler\*.pdf data\
```

---

## 3) Önce hızlı ve güvenli build

İlk önerilen komut budur:

```bash
python build_rag.py --rag-types standard hierarchical knowledge_graph
```

Bu komut şu ana dosyaları üretir:

```text
artifacts/faiss_chunks/index.faiss
artifacts/faiss_chunks/index.pkl
artifacts/chroma_chunks/
artifacts/cache/all_nodes.jsonl
artifacts/cache/knowledge_graph.json
artifacts/cache/build_report.json
```

Bu dosyalar oluşmadan benchmark çalıştırırsan şu tarz hata alırsın:

```text
could not open artifacts/faiss_chunks/index.faiss for reading
```

Bu hata benchmark hatası değil; base indexin henüz oluşmadığını gösterir.

Kontrol:

```bash
ls artifacts/faiss_chunks
# Windows PowerShell:
# dir artifacts\faiss_chunks
```

---

## 4) `all`, `full` ve contextual farkı

Bu sürümde:

```bash
python build_rag.py --rag-types all
```

hızlı benchmark çekirdeğini üretir:

```text
standard + context_aware_chunking + late_chunking + hierarchical/raptor + knowledge_graph
```

`all` artık contextual enrichment'i otomatik açmaz. Çünkü contextual retrieval chunk başına LLM çağrısı yapar ve büyük veri setlerinde saatler sürebilir.

Contextual'ı küçük bir denemeyle ayrı üret:

```bash
python build_rag.py --rag-types contextual --contextual-max-chunks 100
```

Tüm chunklara contextual uygulamak istersen:

```bash
python build_rag.py --rag-types contextual --contextual-max-chunks 0
```

Tam ve yavaş build:

```bash
python build_rag.py --rag-types full
```

`full`, contextual dahil tüm opsiyonel buildleri açar. Büyük veri setinde uzun sürebilir.

---

## 5) Streamlit ile kontrol

```bash
streamlit run main_app.py -- --rag-mode standard
streamlit run main_app.py -- --rag-mode hybrid
streamlit run main_app.py -- --rag-mode rerank
streamlit run main_app.py -- --rag-mode query_expansion
streamlit run main_app.py -- --rag-mode multi_query
streamlit run main_app.py -- --rag-mode agentic
streamlit run main_app.py -- --rag-mode knowledge_graph
streamlit run main_app.py -- --rag-mode contextual
streamlit run main_app.py -- --rag-mode context_aware_chunking
streamlit run main_app.py -- --rag-mode late_chunking
streamlit run main_app.py -- --rag-mode hierarchical
streamlit run main_app.py -- --rag-mode self_reflective
```

Notlar:

- `contextual` ayrı contextual index varsa onu kullanır; yoksa crash etmez, standard fallback kullanır ve debug adımında bunu yazar.
- `late_chunking` ayrı late index varsa onu kullanır; yoksa standard fallback kullanır.
- `hierarchical/raptor` summary index yoksa standard fallback kullanır.

---

## 6) Benchmark soru dosyası

`benchmark/questions.json` formatı:

```json
{
  "questions": [
    {
      "id": "q001",
      "prompt": "Bilgisayar mühendisliğinde yandal başvuru, kabul ve devam koşullarını bütüncül özetle.",
      "expected_answer": "",
      "tags": ["yandal", "başvuru"]
    }
  ]
}
```

`expected_answer` boş bırakılabilir. Bu durumda Gemini judge; soru, model cevabı ve getirilen kaynak parçalarına göre puan verir.

---

## 7) Benchmark YAML ayarı

`benchmark/benchmark_config.yaml` içinde temel metrikler:

```yaml
judge:
  provider: "gemini"
  model: "gemini-3-flash-preview"
  weights:
    accuracy: 0.45
    source_grounding: 0.30
    completeness: 0.15
    clarity: 0.10
  score_min: 0
  score_max: 10
  passing_score: 7.0
```

Metrikler:

| Metrik | Ağırlık | Anlamı |
|---|---:|---|
| `accuracy` | 0.45 | Cevap soruyu doğru karşılıyor mu? |
| `source_grounding` | 0.30 | Cevap getirilen kaynaklara dayanıyor mu? |
| `completeness` | 0.15 | Koşul, istisna, süre, oran, madde gibi detayları kapsıyor mu? |
| `clarity` | 0.10 | Cevap açık ve kullanılabilir mi? |

Skor hesabı:

```text
weighted_score = weighted average(accuracy, source_grounding, completeness, clarity)
final_score = ((weighted_score - score_min) / (score_max - score_min)) * 10
```

---

## 8) Benchmark çalıştırma

Önce kuru deneme:

```bash
python benchmark_rag.py --judge-provider none --rag-modes standard --max-questions 1
```

Sonra seçili modlar:

```bash
python benchmark_rag.py --rag-modes standard hybrid rerank hierarchical knowledge_graph --max-questions 2
```

Tüm modlar:

```bash
python benchmark_rag.py --rag-modes all
```

Bu sürümde bir modun opsiyonel indexi eksikse bütün benchmark çökmez. Ya fallback kullanır ya da hata satırını JSONL'e append eder.

---

## 9) JSONL çıktı formatı

Sonuç dosyası:

```text
artifacts/benchmark/results.jsonl
```

Append-only çalışır; eski sonuçların üzerine yazmaz.

Her satır tek başına parse edilebilir JSON objesidir. Ana alanlar:

```text
prompt
answer
rag_mode
timing.rag_time_sec
timing.inference_time_sec
timing.total_time_sec
timing.judge_time_sec
metrics.accuracy_0_10
metrics.source_grounding_0_10
metrics.completeness_0_10
metrics.clarity_0_10
metrics.final_score_0_10
metrics.verdict
sources
rag_debug.steps
error
```

Örnek:

```json
{
  "schema_version": "rag_benchmark.v1",
  "run_id": "20260518T054812Z_40618da7",
  "question_id": "q001",
  "prompt": "...",
  "rag_mode": "hierarchical",
  "answer": "...",
  "timing": {
    "rag_time_sec": 0.432,
    "inference_time_sec": 5.812,
    "total_time_sec": 6.244,
    "judge_time_sec": 1.107
  },
  "metrics": {
    "accuracy_0_10": 8.0,
    "source_grounding_0_10": 9.0,
    "completeness_0_10": 7.0,
    "clarity_0_10": 8.0,
    "weighted_score_0_10": 8.25,
    "final_score_0_10": 8.25,
    "verdict": "pass"
  },
  "error": null
}
```

---

## 10) Sonuçları özetleme

```bash
python benchmark_summary.py --results-file artifacts/benchmark/results.jsonl
```

Belirli run için:

```bash
python benchmark_summary.py \
  --results-file artifacts/benchmark/results.jsonl \
  --run-id 20260518T054812Z_40618da7
```

JSON summary almak için:

```bash
python benchmark_summary.py \
  --results-file artifacts/benchmark/results.jsonl \
  --output-json artifacts/benchmark/summary.json
```

---

## 11) Fine-tuned embedding

Build ve benchmark aynı embedding modeliyle yapılmalıdır.

```bash
python build_rag.py \
  --rag-types standard hierarchical knowledge_graph \
  --embedding-model ./models/my_finetuned_embedding

python benchmark_rag.py \
  --rag-modes fine_tuned_embeddings \
  --embedding-model ./models/my_finetuned_embedding
```

---

## 12) Baştan sona önerilen akış

```bash
# 1. Kurulum
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Ollama
ollama pull qwen2.5:7b-instruct
ollama serve

# 3. Gemini judge
export GEMINI_API_KEY="BURAYA_API_KEY"

# 4. Veri
mkdir -p data
cp /path/to/files/*.pdf data/

# 5. Güvenli ana build
python build_rag.py --rag-types standard hierarchical knowledge_graph

# 6. Opsiyonel hızlı all build
python build_rag.py --rag-types all

# 7. Opsiyonel contextual küçük test
python build_rag.py --rag-types contextual --contextual-max-chunks 100

# 8. Streamlit kontrol
streamlit run main_app.py -- --rag-mode hierarchical

# 9. Kuru benchmark
python benchmark_rag.py --judge-provider none --rag-modes standard --max-questions 1

# 10. Gerçek benchmark
python benchmark_rag.py --rag-modes all

# 11. Özet
python benchmark_summary.py --results-file artifacts/benchmark/results.jsonl
```

---

## 13) GPU ve contextual retrieval notu

Embedding modeli GPU kullanabilir; `config.yaml` içinde `embedding.device: auto` ise CUDA varsa otomatik seçilir.

Contextual retrieval ise embedding değil, LLM generation işlemidir. Bu yüzden GPU kullanımını belirleyen şey Python tarafı değil, Ollama'nın modeli GPU'da çalıştırıp çalıştırmadığıdır.

Kontrol:

```bash
nvidia-smi
ollama ps
```

`contextual.max_chunks: 100` varsayılanı hızlı test için seçilmiştir. Tüm veri seti için `0` yaparsan chunk sayısına bağlı olarak çok uzun sürebilir.
