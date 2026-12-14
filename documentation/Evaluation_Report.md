# Testing & Evaluation Report

## 1. Evaluation Datasets

All evaluation is conducted on datasets strictly isolated from `data/faqs.csv`:
- **`evaluation/validation_set.csv` (30 queries)**: Used solely to calibrate confidence thresholds via `python evaluation/evaluate.py --calibrate`.
- **`evaluation/test_set.csv` (60 queries)**: Held-out benchmark comprising **24 paraphrases**, **12 spelling errors**, **6 ambiguous queries**, and **18 out-of-scope queries**.

---

## 2. Accuracy Comparison (`evaluation/test_set.csv`, 60 Queries)

| Metric | Original TF-IDF (0.50) | Updated TF-IDF (0.55) | BGE Embeddings (0.60) | **Optimized Dynamic Hybrid (0.45)** |
|---|---:|---:|---:|---:|
| **Top-1 Retrieval Accuracy** (42 in-scope) | 26/42 (62%) | 30/42 (71%) | **38/42 (90%)** | **38/42 (90%)** |
| **Top-3 Retrieval Accuracy** | 35/42 (83%) | 37/42 (88%) | 39/42 (93%) | **41/42 (98%)** |
| **Answered Correctly at Threshold** | 15/42 (36%) | 18/42 (43%) | 27/42 (64%) | **37/42 (88%)** |
| **Wrong Answers** | 3/42 (7%) | **2/42 (5%)** | **2/42 (5%)** | 3/42 (7%) |
| **False Fallbacks** | 24/42 (57%) | 22/42 (52%) | 13/42 (31%) | **2/42 (5%)** |
| **Out-of-Scope Refused** (18 OOS) | 18/18 (100%) | 18/18 (100%) | 18/18 (100%) | **18/18 (100%)** |
| **Overall Decision Accuracy** (60 total) | 33/60 (55%) | 36/60 (60%) | 45/60 (75%) | **55/60 (91.7%)** |

---

## 3. Before vs. After Optimization Benchmark (`evaluation/benchmark.py`)

| Metric | Before Optimization | After Optimization |
|---|---:|---:|
| **Startup Time** | 10,309.4 ms | **7,576.6 ms** (-26.5%) |
| **Cold Avg Response Latency** | 29.68 ms | **23.21 ms** (-21.8%) |
| **Cold P50 / P95 / P99 Latency** | 29.80 / 38.21 / 40.74 ms | **22.18 / 30.48 / 35.27 ms** |
| **Warm Cached Avg Latency** | — | **0.02 ms** |
| **Avg Embed / Retrieve Time** | — | **17.54 / 4.68 ms** |
| **Precision@1 / Precision@3** | 0.905 / 0.976 | **0.905 / 0.976** |
| **Recall@3 / MRR** | 0.935 / 0.929 | **0.935 / 0.929** |
| **Out-of-Scope Refused** | 18/18 (100.0%) | **18/18 (100.0%)** |
| **Avg Answer Relevance** | — | **0.520** |
| **Faithfulness / Hallucination Rate** | — | **100.0% / 0.0%** |
| **Mixed Workload Cache Hit Rate** | 0.0% | **25.0% (20/80)** |

---

## 4. Unit & End-to-End Test Suite (`pytest -v`)

All **24 tests** in `tests/test_engine.py` pass, covering knowledge-base schema, NLP preprocessing, spell correction, top-3 sorting, threshold configuration, out-of-scope logging, CRUD helpers, multi-CSV loading, response caching, contextual follow-ups, SQLite analytics persistence, role-based user isolation, manual evaluation ratings, and PDF report generation.
