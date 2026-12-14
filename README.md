# 🎓 SANA AI – College Helpdesk Assistant (FAQ Chatbot)

![Demo](docs/screenshot.png)

A chatbot that answers student questions about **admissions, academics, placements, scholarships, examinations and campus facilities** from a CSV knowledge base. It matches by similarity (not exact keywords), shows the **category** and **similarity score**, suggests the **top-3 related questions**, and **refuses** questions it cannot answer reliably. Built for *VIDHYA B.Tech Assignment 1 - Intelligent College Helpdesk Assistant*.

> The 70 FAQs in `data/faqs.csv` are **fictional sample data**. Replace the rows with your college's real information (no code change needed).

## Features (mapped to the assignment)

| Requirement | Where |
|---|---|
| A. 50+ Q&A pairs, 6 categories, extensible without code changes | `data/faqs.csv` (70 rows: id, category, question, answer); `tools/add_faq.py` |
| B. Tokenization, normalization, stop-words, lemmatization, spelling errors | `chatbot/preprocess.py`, `chatbot/spellcheck.py` |
| C. TF-IDF + cosine similarity **or** sentence embeddings, top-3, threshold, fallback | `chatbot/vectorizer.py`, `chatbot/embedder.py`, `chatbot/similarity.py`, `chatbot/faq_engine.py` |
| D. CLI + Streamlit showing answer, category, score | `main.py`, `ui/streamlit_ui.py` |
| E. Separate 60-query test set, accuracy, error analysis | `evaluation/`, `docs/TECHNICAL_REPORT.md` |
| F. Add FAQs from the web interface with duplicate checks | `ui/streamlit_ui.py`, `chatbot/knowledge_base.py` |
| G. Export chat transcript and clear the conversation | `ui/streamlit_ui.py` |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

NLTK data is downloaded automatically on first run (if the download is blocked, built-in fallbacks are used). The sentence-embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded on first use.

## Run

```bash
streamlit run ui/streamlit_ui.py          # web app
python main.py                            # command line
python main.py --method tfidf --threshold 0.6
pytest                                    # unit tests
python evaluation/evaluate.py --method both
```

`--method auto` (default) uses sentence embeddings when the package and model are available and otherwise falls back to TF-IDF.

### Example (CLI)

```
Student: wat scholarsips are availble
  (spelling corrected: scholarsips -> scholarships, availble -> available)
Assistant: Yes the university offers various scholarships based on academic performance and financial need.
Category: Scholarships | Similarity: 1.00

Student: Can you book a flight ticket for me?
Assistant: I am unable to answer this question. Please ask a question related to college services, or contact the college office.
```
More in [`docs/sample_cli_session.txt`](docs/sample_cli_session.txt).

## Adding knowledge

Append a row to `data/faqs.csv` (`question` and `answer` required; `category` and `id` optional), or:
```bash
python tools/add_faq.py --category Placements --question "..." --answer "..."
```
Then restart, or press **Reload knowledge base** in the Streamlit sidebar. Questions the bot could not answer are logged to `logs/unknown_questions.csv` (shown in the sidebar) to show which FAQs to add next. The Streamlit sidebar also includes an FAQ form with duplicate detection; after adding a row, press **Reload knowledge base**. You can download the current chat as CSV or clear the conversation.

## Configuration

| Setting | How |
|---|---|
| Confidence threshold | `--threshold` (CLI), sidebar slider (web), `FAQEngine(threshold=...)`, defaults in `DEFAULT_THRESHOLDS` |
| Retrieval method | `--method auto/tfidf/embeddings`, sidebar radio |
| Synonyms | `SYNONYMS` dict in `chatbot/preprocess.py` |
| Out-of-scope coverage guard | `MIN_COVERAGE` in `chatbot/faq_engine.py` |

## How it works

```
query -> spell correction (KB vocabulary) -> preprocessing (TF-IDF mode) or embedding
      -> cosine similarity vs all FAQs -> top-3
      -> score >= threshold (and, for TF-IDF, >= 50% of its words known to the KB)?
            yes -> answer + category + score + related questions
            no  -> fallback message + "did you mean" + logged for review
```

## Results (60-query held-out test set)

| Metric | Original TF-IDF (0.50) | Updated TF-IDF (0.55) | BGE Embeddings (0.60) | **Dynamic Hybrid (0.45)** |
|---|---|---|---|---|
| Top-1 retrieval accuracy (in-scope, 42) | 62% | 71% | **90%** | **90% (38/42)** |
| Top-3 retrieval accuracy | 83% | 88% | 93% | **98% (41/42)** |
| Answered correctly at threshold | 36% | 43% | 64% | **88% (37/42)** |
| Wrong answers | 7% | 5% | 5% | 7% (3/42) |
| False fallback | 57% | 52% | 31% | **5% (2/42)** |
| Out-of-scope questions refused | 18/18 (100%) | 18/18 (100%) | 18/18 (100%) | **18/18 (100%)** |
| Overall decision accuracy (60) | 55% | 60% | 75% | **92% (55/60)** |

Thresholds were calibrated on the separate 30-query `evaluation/validation_set.csv` (`python evaluation/evaluate.py --calibrate --method <name>`). Dynamic Hybrid retrieval (`BAAI/bge-small-en-v1.5` category-enriched + Q&A tie-breaker embeddings + word/char TF-IDF with query-adaptive weighting, used by `--method auto`) boosts overall decision accuracy to **92%** (**90%** top-1, **98%** top-3, **88%** answered correctly, **5%** false fallback, **100%** out-of-scope refusal). Full analysis: [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

## Project layout

```
main.py                 CLI            ui/streamlit_ui.py   web app
chatbot/                preprocess, spellcheck, vectorizer, embedder, similarity, faq_engine
data/faqs.csv           knowledge base
evaluation/             validation + test sets, evaluate.py, results, error list
tests/                  pytest suite   tools/add_faq.py     add FAQs from the shell
docs/                   technical report, screenshots, sample session, demo script, AI disclosure
```

## Updates in this package

- Added an in-app FAQ management form with required-field validation and duplicate-question prevention.
- Added unique FAQ ID generation for the six built-in categories.
- Added chat transcript CSV export and a clear-conversation control.
- Added automated tests for FAQ insertion and duplicate handling.

## Limitations
See the report: small knowledge base, TF-IDF cannot handle unseen synonyms, short ambiguous queries, 3-letter typos are not corrected, English only, single-turn (no conversation memory).

## AI-assistance disclosure
See [`docs/AI_DISCLOSURE.md`](docs/AI_DISCLOSURE.md). Licensed under the MIT License.
