# System Architecture & Technical Workflows

This document details the architecture and core processing workflows of **Vidhya AI – Intelligent College Helpdesk Assistant**.

---

## 1. Overall System Architecture

```mermaid
flowchart TB
    subgraph Client["React Frontend (frontend/src/)"]
        UI["App.jsx (Chat, Auth, Profile)"]
        Hist["UserHistoryPanel.jsx"]
        Admin["AdminAnalytics.jsx (Recharts)"]
    end

    subgraph Server["Python HTTP API Server (ui/api_server.py)"]
        Auth["Role-Based Auth Middleware"]
        AskAPI["/api/ask & /api/faqs"]
        AnalyticsAPI["/api/user/* & /api/admin/*"]
    end

    subgraph Core["NLP & Hybrid RAG Engine (chatbot/)"]
        Pre["preprocess.py & spellcheck.py"]
        Vec["vectorizer.py (Word+Char TF-IDF)"]
        Emb["embedder.py (BGE-small-en-v1.5)"]
        Sim["similarity.py (Cosine + RRF)"]
        Eng["faq_engine.py (Cache + Thresholds)"]
    end

    subgraph Storage["Local Persistent Storage"]
        CSV["data/faqs.csv & smu_faqs_preprocessed.csv"]
        SQLite["logs/query_analytics.db (SQLite)"]
        Logs["logs/unknown_questions.csv"]
    end

    UI & Hist & Admin --> Auth
    Auth --> AskAPI & AnalyticsAPI
    AskAPI --> Eng
    Eng --> Pre --> Vec & Emb --> Sim
    Eng --> CSV & Logs
    AskAPI --> SQLite
    AnalyticsAPI --> SQLite
```
*Figure 1: Overall end-to-end system architecture connecting the React frontend, Python API server, Hybrid RAG engine, and local storage.*

---

## 2. NLP Preprocessing Pipeline

```mermaid
flowchart LR
    Raw["Raw Student Query"] --> Spell["SpellCorrector (difflib + pyspellchecker)"]
    Spell --> Lower["Lowercase & Wi-Fi Normalization"]
    Lower --> Punct["Remove Punctuation & Digits"]
    Punct --> Syn1["Surface Synonym Mapping"]
    Syn1 --> Tok["Tokenization (NLTK / Regex Fallback)"]
    Tok --> Stop["Stop-Word Removal"]
    Stop --> Lem["Lemmatization (WordNet / Rule Fallback)"]
    Lem --> Syn2["Canonical Synonym Mapping"]
```
*Figure 2: NLP preprocessing and spelling-correction pipeline implemented in `chatbot/spellcheck.py` and `chatbot/preprocess.py`.*

---

## 3. Query Matching & Hybrid Retrieval Workflow

```mermaid
flowchart TD
    Q["Corrected Query"] --> Cache{"Exact / Semantic Cache Hit?"}
    Cache -- "Yes (cosine >= 0.97)" --> Fast["Return Cached Result (~0.02 ms)"]
    Cache -- "No" --> Dual["Compute BGE Embedding + TF-IDF Vector"]
    Dual --> Fusion["Dynamic Alpha + RRF Fusion"]
    Fusion --> Rerank["Top-10 Q+A Semantic Tie-Breaker"]
    Rerank --> Dedup["Deduplicate Answers & Select Top-K"]
    Dedup --> Guard{"Score >= Threshold & Coverage OK?"}
    Guard -- "Yes" --> Ans["Return Answer + Category + Score + Top-3 Related"]
    Guard -- "No" --> Fall["Return Fallback + Log Unknown + Did You Mean"]
```
*Figure 3: Hybrid query matching, caching, Reciprocal Rank Fusion, and confidence-threshold decision workflow.*

---

## 4. Retrieval-Augmented Answer Generation (RAG) Workflow

```mermaid
flowchart LR
    Query["Student Query + History"] --> Ctx["Contextual Follow-up Expansion"]
    Ctx --> Ret["Hybrid Retriever (Top-K Chunks)"]
    Ret --> Gate{"Confidence >= Threshold?"}
    Gate -- "No" --> Refusal["Safe Fallback Message"]
    Gate -- "Yes" --> Pol["Polarity / Negation Guard"]
    Pol --> Ground["Grounded Response + Source Metadata"]
```
*Figure 4: Grounded RAG workflow ensuring responses remain faithful to retrieved college knowledge-base entries.*

---

## 5. User & Administrator Interaction Workflow

```mermaid
flowchart TD
    Login["Sign In / Register / Guest"] --> Role{"User Role?"}
    Role -- "Student" --> Chat["Ask Questions & Upload PDFs"]
    Chat --> MyHist["View Own Query History (/api/user/analytics)"]
    Role -- "Staff / Admin" --> Chat
    Role -- "Staff / Admin" --> Portal["Admin Portal"]
    Portal --> Manage["Manage FAQs (Add / Edit / Delete)"]
    Portal --> Analytics["Domain & User Analytics Charts"]
    Portal --> Eval["Manual RAG Rating & PDF/CSV Reports"]
    Portal --> KBImp["Resolve Unanswered Queries into KB"]
```
*Figure 5: Role-based interaction flow separating private Student access from Staff/Admin analytics and KB management.*

---

## 6. Evaluation Workflow

```mermaid
flowchart LR
    Val["validation_set.csv (30 queries)"] --> Cal["Threshold Calibration (--calibrate)"]
    Cal --> Thr["Optimal Thresholds (TF-IDF 0.55, Emb 0.60, Hybrid 0.45)"]
    Test["test_set.csv (60 queries)"] --> Eval["evaluate.py & benchmark.py"]
    Thr --> Eval
    Eval --> Metrics["Precision@K, Recall@K, MRR, Latency, Faithfulness"]
```
*Figure 6: Two-stage evaluation workflow using disjoint validation and test datasets.*
