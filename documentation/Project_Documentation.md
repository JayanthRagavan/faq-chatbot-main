# Vidhya AI – Intelligent College Helpdesk Assistant
**Complete Technical Documentation (Open-Source & Cost-Free Edition)**

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Knowledge Base Creation](#3-knowledge-base-creation)
4. [Natural Language Processing](#4-natural-language-processing)
5. [Intelligent Query Matching](#5-intelligent-query-matching)
6. [RAG Workflow](#6-rag-workflow)
7. [Application Interface](#7-application-interface)
8. [Admin Portal & Analytics](#8-admin-portal--analytics)
9. [Dataset Documentation](#9-dataset-documentation)
10. [Testing and Evaluation](#10-testing-and-evaluation)
11. [Results and Analysis](#11-results-and-analysis)
12. [Installation and Execution](#12-installation-and-execution)
13. [Deployment Guide](#13-deployment-guide)
14. [Security and Limitations](#14-security-and-limitations)
15. [Future Enhancements](#15-future-enhancements)
16. [Conclusion](#16-conclusion)
17. [References](#17-references)
- [Appendix A: Assignment Requirements Mapping (A–F)](#appendix-a-assignment-requirements-mapping-a-f)
- [Appendix B: Glossary](#appendix-b-glossary)

---

## 1. Project Overview

### 1.1 Introduction
**Vidhya AI – Intelligent College Helpdesk Assistant** is an automated, open-source question-answering and analytics platform built using **Python, Pandas, NLTK, Scikit-learn, Sentence Transformers, SQLite, and React (Vite + Recharts)**. It runs completely locally without requiring any paid LLM APIs.

### 1.2 Problem Statement
Colleges receive hundreds of repetitive student queries daily across **Admissions, Academics, Placements, Scholarships, Examinations, Campus Facilities, and Fees & Payments**. Manual helpdesk handling creates response delays, while naive keyword-matching bots fail on paraphrased questions, spelling mistakes, and out-of-scope requests.

### 1.3 Objectives & Scope
- Answer student queries accurately from a structured CSV knowledge base using semantic and lexical similarity.
- Handle minor spelling errors, synonyms, and varied question formulations.
- Return the best answer along with its **category**, **similarity score**, and **top-3 related questions**.
- Refuse unsupported/out-of-scope queries safely with a configurable confidence threshold.
- Provide role-based Student and Admin portals with persistent user-wise query tracking, domain analytics, manual RAG evaluation, and downloadable PDF/CSV reports.

---

## 2. System Architecture

The system follows a modular three-tier architecture:
- **Presentation Layer (`frontend/src/`)**: React 18 + Vite 5 + Recharts SPA (`App.jsx`, `AdminAnalytics.jsx`, `UserHistoryPanel.jsx`, `styles.css`).
- **API & Orchestration Layer (`ui/api_server.py`, `main.py`)**: Built-in Python `ThreadingHTTPServer` exposing REST endpoints and serving the built React bundle (`frontend/dist/`), plus an interactive CLI (`main.py`).
- **NLP, Retrieval & Storage Layer (`chatbot/`, `data/`, `logs/`)**: Modular Python engine (`faq_engine.py`, `preprocess.py`, `spellcheck.py`, `vectorizer.py`, `embedder.py`, `similarity.py`, `knowledge_base.py`, `analytics_store.py`, `pdf_report.py`) backed by CSV knowledge bases and an indexed SQLite database (`logs/query_analytics.db`).

```mermaid
flowchart TB
    User["Student / Admin Browser (React UI)"] --> Server["Python ThreadingHTTPServer (ui/api_server.py)"]
    CLI["CLI (main.py)"] --> Engine["FAQEngine (chatbot/faq_engine.py)"]
    Server --> Engine
    Server --> Store["AnalyticsStore (chatbot/analytics_store.py)"]
    Engine --> NLP["preprocess.py + spellcheck.py"]
    Engine --> Ret["vectorizer.py + embedder.py + similarity.py"]
    Engine --> CSV["data/faqs.csv + data/smu_faqs_preprocessed.csv"]
    Store --> DB["logs/query_analytics.db (SQLite)"]
```
*Figure 1: High-level system architecture of Vidhya AI.*

*(Detailed workflow diagrams for all 6 subsystems are in `documentation/Architecture.md`.)*

---

## 3. Knowledge Base Creation

### 3.1 Structure & Categories
- **`data/faqs.csv`**: Contains **70+ core Q&A pairs** across six required categories:
  1. `Admissions` (`ADM-*`)
  2. `Academics` (`ACA-*`)
  3. `Placements` (`PLC-*`)
  4. `Scholarships` (`SCH-*`)
  5. `Examinations` (`EXM-*`)
  6. `Campus Facilities` (`CMP-*`)
- **`data/smu_faqs_preprocessed.csv`**: Contains **250 preprocessed Q&A pairs** derived from `tootooba/SMU_FAQDataset` via `notebooks/smu_faq_preprocessing.ipynb`, yielding **321 unique FAQs** when loaded together.
- **Schema**: `id, category, question, answer`.

### 3.2 Adding Q&A Without Modifying Core Code
Administrators can extend the knowledge base in three code-free ways:
1. Appending rows directly to `data/faqs.csv`.
2. Running the CLI helper: `python tools/add_faq.py --category Placements --question "..." --answer "..."`.
3. Using the **Manage FAQs** (`Add` / `Edit` / `Delete`) or **KB Improvement** tabs in the Admin UI (`chatbot/knowledge_base.py`), which automatically validate required fields, prevent duplicate questions, generate unique category-prefixed IDs, and reload `FAQEngine`.

---

## 4. Natural Language Processing

Implemented in `chatbot/spellcheck.py` and `chatbot/preprocess.py`:
1. **Spelling Correction (`SpellCorrector`)**: Compares unknown words against the KB vocabulary, `ENGLISH_STOP_WORDS`, `SYNONYMS`, and `pyspellchecker` using `difflib.SequenceMatcher` (cutoff `0.75` for words >= 4 chars, `0.66` for 3-letter domain typos like `gim -> gym`, plus `0.84` cross-letter fallback). Valid English words (e.g., `flight`) are left untouched.
2. **Lowercasing & Normalization**: Converts text to lowercase, preserves `wi-fi -> wifi`, and removes punctuation/digits.
3. **Synonym Normalization**: Maps domain variants (`tuition -> fee`, `dorm/hostel/accommodation -> housing`, `bursary/bursaries -> scholarship`, `recheck -> revaluation`, `canteen/mess -> cafeteria`) both before and after lemmatization.
4. **Tokenization**: Uses `nltk.tokenize.word_tokenize` (with regex/whitespace fallback if NLTK data is offline or restricted).
5. **Stop-Word Removal**: Removes English stop-words while retaining domain-critical tokens (`fee`, `fees`, `back`, `full`, `system`, `bill`, `after`, `before`).
6. **Lemmatization**: Uses `WordNetLemmatizer` with a rule-based plural/suffix fallback.

---

## 5. Intelligent Query Matching

### 5.1 TF-IDF Vectorization (`chatbot/vectorizer.py`)
Uses a Scikit-learn `FeatureUnion` combining **word uni/bi-grams** (`ngram_range=(1, 2)`, weight `0.75`) and **character n-grams** (`analyzer="char_wb"`, `ngram_range=(3, 5)`, weight `0.25`) with `sublinear_tf=True`:

$$\text{TF-IDF}(t, d) = (1 + \log \text{tf}_{t,d}) \times \log\left(\frac{1 + N}{1 + \text{df}_t}\right)$$

### 5.2 Semantic Embeddings (`chatbot/embedder.py`)
Uses open-source `BAAI/bge-small-en-v1.5` (with `all-MiniLM-L6-v2` fallback) generating 384-dimensional L2-normalized vectors, enriched with category context (`"{category}: {question}"`) and cached via `@lru_cache(maxsize=512)`.

### 5.3 Cosine Similarity & Dynamic Hybrid Fusion (`chatbot/similarity.py`, `chatbot/faq_engine.py`)
$$\cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$

In `hybrid` mode (`--method auto` default):
- **Query-Adaptive Weighting**: $\alpha = \text{clip}(0.65 + 0.30 \times (\max(\text{emb}) - \max(\text{tfidf})), 0.45, 0.88)$.
- **Reciprocal Rank Fusion (RRF)**: $\text{RRF}(d) = \sum_{r} \frac{1}{60 + \text{rank}_r(d)}$, blended as `0.92 * linear + 0.08 * (linear * rrf)` so out-of-scope scores are never inflated.
- **Top-10 Q+A Tie-Breaker**: Refines candidate ranking using `0.88 * score + 0.12 * qa_emb`.
- **Top-3 Related Questions & Confidence Threshold**: Fetches `top_k=4` deduplicated matches, returning the answer + category + score + 3 related questions when `score >= threshold` (`0.45` for hybrid, `0.55` for TF-IDF, `0.60` for embeddings), or `FALLBACK_MESSAGE` + `"Did you mean"` suggestions otherwise.

---

## 6. RAG Workflow

1. **Contextual Follow-up Expansion**: Short pronoun follow-ups (e.g., `"where is it?"`) are expanded with the previous turn's matched topic (`_contextualize_query`).
2. **Exact & Semantic Caching**: Exact LRU cache (`256` entries) and semantic cosine cache (`>= 0.97`, `128` entries) serve repeated queries in `~0.02 ms`.
3. **Retrieval & Grounding**: Retrieves top-k deduplicated FAQ chunks from the knowledge base.
4. **Polarity / Negation Guard**: When a query contains negations (`without`, `no`, `not`, `exempt`) and the raw FAQ starts with `Yes.`/`No.`, the misleading prefix is stripped and framed clearly against the matched FAQ.
5. **Fallback & Unknown Logging**: Unsupported queries return `FALLBACK_MESSAGE` and are logged to `logs/unknown_questions.csv` and SQLite.

*(Note: Optional cloud integrations for Pinecone and Gemini exist in `chatbot/pinecone_store.py`, `chatbot/gemini_rag.py`, and `api/index.js`, but the core local system runs 100% free without any external APIs.)*

---

## 7. Application Interface

- **Web UI (`frontend/src/App.jsx`)**: Light Blue, Yellow & White high-contrast React interface featuring Sign In / Student Registration / Guest mode, popular sample prompts, message cards with Category/Similarity/Semantic+TF-IDF badges, spelling-correction notices, 3 clickable Related Questions / Did You Mean buttons, PDF upload, CSV chat export, and Clear Chat.
- **CLI (`main.py`)**: Supports `--method`, `--threshold`, `--csv`, and `--include-smu`, displaying the answer, category, similarity score, spelling fixes, and related questions.

---

## 8. Admin Portal & Analytics

Accessible only to `Staff / Admin` accounts (`admin`):
- **Manage FAQs**: Add, Edit, and Delete FAQs in `data/faqs.csv`.
- **Unknown Questions Log**: Inspect and clear low-confidence queries.
- **Isolated Model Evaluation**: Run evaluation directly against `evaluation/test_set.csv` (60 queries) without touching student logs.
- **Interactive Query Analytics (`frontend/src/AdminAnalytics.jsx`)**:
  - **SQLite Storage (`logs/query_analytics.db`)**: `users`, `sessions`, `query_analytics`, and `query_keywords` tables.
  - **6 Summary Cards** & **Date Filters** (`Today`, `Last 7 Days`, `Last 30 Days`, `Custom`, `All Time`).
  - **Clickable Domain Chart (Bar / Doughnut)** across 8 domains (including `Fees and Payments` and `Other / Unsupported Queries`) with drill-down panel, keyword highlighting, frequency, timestamp, confidence, and sorting.
  - **Domain-Wise Top-10 Keyword Frequency Chart** (clickable to filter matching questions), **User Activity Chart**, **Daily Trends**, and **Unanswered Analysis**.
  - **RAG Evaluation & Reports**: Manual rating (`Correct` / `Partially Correct` / `Incorrect`), **KB Improvement Queue** (`➕ Add Verified Answer`), and downloadable **PDF** (`/api/admin/evaluation/report.pdf`) and **CSV** reports.

### Backend API Endpoints (`ui/api_server.py`)
- Auth & User: `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/guest`, `GET /api/auth/me`, `GET /api/user/analytics`
- Chat & KB: `GET /api/health`, `GET /api/status`, `POST /api/ask`, `GET/POST/PUT/DELETE /api/faqs`, `GET/DELETE /api/unknown`
- Admin Analytics & Eval: `GET /api/admin/analytics/summary`, `/domains`, `/users`, `/domain/{domain}`, `/keywords`, `/keyword/{keyword}`, `/trends`, `/unanswered`, `GET /api/admin/evaluation/metrics`, `POST /api/admin/evaluation/rate`, `GET /api/admin/evaluation/report.pdf`, `GET /api/admin/kb/suggestions`, `POST /api/admin/kb/resolve`

---

## 9. Dataset Documentation

- **`data/faqs.csv`**: 70+ core fictional college FAQs across 6 categories.
- **`data/smu_faqs_preprocessed.csv`**: 250 preprocessed FAQs from `tootooba/SMU_FAQDataset`.
- **`evaluation/validation_set.csv`**: 30 labeled queries used exclusively for threshold calibration.
- **`evaluation/test_set.csv`**: 60 labeled queries (24 paraphrases, 12 spelling errors, 6 ambiguous, 18 out-of-scope) used exclusively for reporting.

---

## 10. Testing and Evaluation

- **Automated Test Suite (`tests/test_engine.py`)**: 24 `pytest` unit and end-to-end tests covering preprocessing, spellcheck, retrieval, threshold calibration, fallback logging, CRUD helpers, caching, contextual follow-ups, SQLite analytics persistence, role-based isolation, manual rating, and PDF report generation.
- **Metrics Measured**: Top-1/Top-3 Accuracy, Precision@K, Recall@K, Mean Reciprocal Rank ($\text{MRR} = \frac{1}{|Q|}\sum \frac{1}{\text{rank}_i}$), Decision Accuracy, Out-of-Scope Refusal Rate, Cold/Warm Latency (Avg, P50, P95, P99), Answer Relevance, Faithfulness, and Cache Hit Rate.

---

## 11. Results and Analysis

Measured on `evaluation/test_set.csv` (60 queries) via `evaluation/evaluate.py` and `evaluation/benchmark.py`:
- **Original TF-IDF (0.50)**: 62% Top-1, 83% Top-3, 36% Answered Correctly, 55% Overall Decision Accuracy.
- **Updated TF-IDF (0.55)**: 71% Top-1, 88% Top-3, 43% Answered Correctly, 60% Overall Decision Accuracy.
- **BGE Embeddings (0.60)**: 90% Top-1, 93% Top-3, 64% Answered Correctly, 75% Overall Decision Accuracy.
- **Optimized Dynamic Hybrid + RRF (0.45)**: **90.5% Precision@1 (38/42)**, **97.6% Precision@3 (41/42)**, **0.935 Recall@3**, **0.929 MRR**, **91.7% Decision Accuracy (55/60)**, **100% Out-of-Scope Refusal (18/18)**, **100% Faithfulness / 0% Hallucination**, **23.21 ms cold avg latency** (`0.02 ms` warm cached).

*Limitations*: English-only, small core KB (fictional sample data), and in-memory/ephemeral storage when deployed on read-only serverless environments.

---

## 12. Installation and Execution (Windows)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
npm --prefix frontend install
npm --prefix frontend run build
python ui/api_server.py
```
- Web UI: `http://localhost:8000`
- CLI: `python main.py --method auto`
- Tests: `pytest -v`
- Benchmark: `python evaluation/benchmark.py`

---

## 13. Deployment Guide

The repository includes `vercel.json` and `api/index.js` for single-project deployment on Vercel (`npm run build` in `frontend/` -> `frontend/dist/`, routing `/api/*` to `api/index.js`). Locally, `python ui/api_server.py` serves both the built React app and Python APIs on port `8000` with zero external services required.

---

## 14. Security and Limitations

- Passwords hashed with `PBKDF2-HMAC-SHA256` and per-user random salts; sessions authenticated via bearer tokens.
- Students can only query their own `/api/user/analytics` records; `/api/admin/*` routes enforce `Staff / Admin` role checks (`401`/`403`).
- No unnecessary personal data is stored in `query_analytics`.

---

## 15. Future Enhancements

- Multilingual query translation and regional language support.
- Voice-to-text student input and text-to-speech responses.
- Thumbs-up/down student feedback buttons in chat.
- Cross-encoder re-ranking for even finer disambiguation.
- Scheduled automated KB gap reports.

---

## 16. Conclusion

**Vidhya AI** successfully delivers an intelligent, cost-free College Helpdesk Assistant that satisfies all assignment requirements, achieves **91.7% decision accuracy** with **100% out-of-scope refusal** and **23.21 ms** average cold latency, and provides a full role-based Admin Analytics and RAG Evaluation portal.

---

## 17. References

1. Python Software Foundation — Python 3 Documentation (`https://docs.python.org/3/`)
2. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12 (2011)
3. Bird, Klein, & Loper, *Natural Language Processing with Python (NLTK)*, O'Reilly Media
4. McKinney, *Data Structures for Statistical Computing in Python (Pandas)*, SciPy (2010)
5. Reimers & Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*, EMNLP (2019)
6. Cormack, Clarke, & Buettcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR (2009)

---

## Appendix A: Assignment Requirements Mapping (A–F)

| Requirement | Implementation |
|---|---|
| **A. Knowledge Base** (50+ Q&As, 6 categories, code-free updates) | `data/faqs.csv` (70+ FAQs), `data/smu_faqs_preprocessed.csv` (250 FAQs), `tools/add_faq.py`, `chatbot/knowledge_base.py` |
| **B. NLP Pipeline** (tokenization, normalization, stop-words, typos) | `chatbot/preprocess.py`, `chatbot/spellcheck.py` |
| **C. Intelligent Matching** (TF-IDF/embeddings, cosine, top-3, threshold, fallback) | `chatbot/vectorizer.py`, `chatbot/embedder.py`, `chatbot/similarity.py`, `chatbot/faq_engine.py` |
| **D. Application Interface** (Web/CLI showing answer, category, score) | `frontend/src/App.jsx`, `ui/api_server.py`, `main.py` |
| **E. Evaluation** (30+ test queries, accuracy, error analysis) | `evaluation/validation_set.csv` (30), `evaluation/test_set.csv` (60), `evaluation/evaluate.py`, `evaluation/benchmark.py` |
| **F. Admin & Analytics** (Manage FAQs, export, user/domain analytics, reports) | `frontend/src/AdminAnalytics.jsx`, `chatbot/analytics_store.py`, `chatbot/pdf_report.py` |

---

## Appendix B: Glossary

- **Cosine Similarity**: Measure of angular similarity between two vectors in $[0, 1]$.
- **MRR (Mean Reciprocal Rank)**: Average inverse rank of the first relevant result.
- **Precision@K / Recall@K**: Fraction of top-K results that are relevant / fraction of relevant items retrieved in top-K.
- **RRF (Reciprocal Rank Fusion)**: Rank-aggregation method combining multiple retrieval lists.
- **TF-IDF**: Term Frequency–Inverse Document Frequency lexical weighting scheme.
