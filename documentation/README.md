# Vidhya AI – Intelligent College Helpdesk Assistant

**Vidhya AI** is a cost-free, open-source College Helpdesk Chatbot built with **Python, Pandas, NLTK, Scikit-learn, Sentence Transformers, SQLite, and React (Vite + Recharts)**. It answers student queries across **Admissions, Academics, Placements, Scholarships, Examinations, Campus Facilities, and Fees & Payments**, understands paraphrased and misspelled questions, returns the top-3 related questions, and refuses out-of-scope queries reliably.

---

## Key Features

- **Extensible Knowledge Base**: 70+ core Q&A pairs in `data/faqs.csv` and 250 preprocessed FAQs in `data/smu_faqs_preprocessed.csv` (321 unique FAQs total) across 6+ categories; add/edit/delete FAQs via CSV, `tools/add_faq.py`, or the Admin UI without touching core code.
- **NLP Preprocessing & Spell Correction**: Lowercasing, punctuation removal, domain synonym normalization (`chatbot/preprocess.py`), stop-word removal, lemmatization, and edit-distance typo correction (`chatbot/spellcheck.py`).
- **Dynamic Hybrid Retrieval (100% Free & Local)**: Combines `BAAI/bge-small-en-v1.5` semantic embeddings (`chatbot/embedder.py`) with Word + Character TF-IDF (`chatbot/vectorizer.py`), Reciprocal Rank Fusion (RRF), cosine similarity (`chatbot/similarity.py`), confidence thresholds, and exact/semantic response caching (`chatbot/faq_engine.py`).
- **Role-Based React Portal**: Individual Student & Admin login (`chatbot/analytics_store.py`), personal query history (`📜 My Query History`), clickable 3 related questions, PDF upload, CSV chat export, and Clear Chat.
- **Admin Analytics & RAG Evaluation Dashboard**: Interactive Recharts (`frontend/src/AdminAnalytics.jsx`) for domain-wise distribution, clickable domain/keyword drill-downs, keyword highlighting, user activity, daily trends, manual answer rating (`Correct` / `Partially Correct` / `Incorrect`), KB improvement queue, and downloadable PDF/CSV reports.

---

## Quick Setup & Execution (Windows)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Build React frontend (first time or after UI edits)
npm --prefix frontend install
npm --prefix frontend run build

# 4. Run the combined React + Python backend server
python ui/api_server.py
```

Open **http://localhost:8000** in your browser.

### Additional Commands
```powershell
python main.py --method auto                  # Interactive CLI
pytest -v                                     # Run all 24 unit & E2E tests
python evaluation/evaluate.py --method all    # Compare TF-IDF, Embeddings & Hybrid
python evaluation/benchmark.py                # Latency, IR & faithfulness benchmark
```
