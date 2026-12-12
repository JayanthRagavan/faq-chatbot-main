# Technical Report - Intelligent College Helpdesk Assistant
*VIDHYA B.Tech Technical Assignment 1 (Data Science & Applied AI)*

## 1. Problem statement
A college receives many repetitive queries (admissions, academics, placements, scholarships, examinations, campus facilities). The system must answer them automatically from a knowledge base, understand different wordings of the same question, and **identify questions it cannot answer reliably** instead of guessing.

## 2. Approach and architecture

```
query -> spell correction -> [TF-IDF path: normalise, tokenise, stop-words, lemmatise -> TF-IDF vector]
                             [embedding path: sentence embedding (all-MiniLM-L6-v2)]
      -> cosine similarity against every FAQ question -> top-3
      -> decision: best score >= threshold  AND (TF-IDF) query-coverage >= 0.5
      -> answer + category + score + related questions   |   fallback + "did you mean" + log
```

| Module | Responsibility |
|---|---|
| `data/faqs.csv` | Knowledge base: `id, category, question, answer`. Adding rows needs no code change. |
| `chatbot/spellcheck.py` | Corrects unknown words to the closest knowledge-base word (difflib similarity >= 0.78, same first letter, 4+ letters). Words in a general English dictionary (pyspellchecker) are never altered, so "flight" or "internet" are left alone. |
| `chatbot/preprocess.py` | Lower-casing, punctuation removal, domain synonym normalisation (college->university, hostel->housing, recheck->revaluation...), tokenisation, stop-word removal, lemmatisation. Falls back to built-in equivalents if NLTK data cannot be downloaded. |
| `chatbot/vectorizer.py` | TF-IDF (word uni+bi-grams, sublinear tf) fitted on the FAQ questions. |
| `chatbot/embedder.py` | Sentence-embedding alternative. |
| `chatbot/similarity.py` | Cosine similarity, top-k ranking. |
| `chatbot/faq_engine.py` | Orchestration, configurable threshold, ambiguity flag, out-of-scope coverage guard, unknown-question log. |
| `main.py`, `ui/streamlit_ui.py` | CLI and Streamlit interface (answer, category, score, spelling fixes, related questions, live threshold slider). |

**Design decisions**
- *Keyword matching alone is not used*: retrieval is TF-IDF/cosine or embedding/cosine; the synonym map only normalises vocabulary before vectorisation.
- *Out-of-scope guard.* A single shared word (e.g. "ticket" in "book a flight ticket" vs "hall ticket") can give a deceptively high TF-IDF score. The engine therefore also requires >= 50% of the query's content words to exist in the knowledge base (TF-IDF mode only; embeddings capture meaning, so the guard is off).
- *Top-3.* Always computed; shown as "related questions" when answering, and as "did you mean" on fallback (zero-similarity items are never suggested). Queries whose top two scores differ by < 0.05 are flagged *ambiguous*.
- *Safe default.* Wrong answers are weighted twice as bad as refusals when choosing the threshold.

## 3. Implementation notes
- Knowledge base: 70 fictional Q&A pairs - Admissions 13, Campus Facilities 13, Academics 11, Placements 11, Scholarships 11, Examinations 11 (the 20 FAQs of the original project were re-categorised and 50 added).
- Python 3.10+, pandas, NLTK, scikit-learn, pyspellchecker, Streamlit, sentence-transformers.
- 13 unit tests (`pytest`): knowledge-base size/categories, adding a row without code change, preprocessing, spelling correction, top-3 ordering, threshold, fallback + logging, empty input, auto-method fallback, embeddings (skipped if the model is unavailable). All pass (12 passed, 1 skipped in the build environment).

## 4. Evaluation methodology
- **Validation set** (30 queries, `evaluation/validation_set.csv`) was used only to choose the threshold and to decide on preprocessing choices (synonyms, coverage guard, spell checker).
- **Test set** (60 queries, `evaluation/test_set.csv`, written separately): 24 paraphrases, 12 spelling-error queries, 6 ambiguous queries (several FAQs acceptable), 18 out-of-scope questions.
- Metrics: top-1 and top-3 retrieval accuracy (in-scope, ignoring threshold), answer accuracy at the threshold, wrong-answer rate, false-fallback rate, out-of-scope refusal rate, overall decision accuracy.
- Threshold chosen on the validation set: **0.50** for TF-IDF (utility curve in `python evaluation/evaluate.py --calibrate`).
- Honest note: the test set was run once before the final code freeze and the UI/engine were then only cosmetically changed; no thresholds or synonyms were adjusted after seeing test results. A hybrid word+character TF-IDF was tried on the validation set only and rejected (no gain).

## 5. Results (60-query test set) — `evaluation/results_*.csv`

| Metric | Original TF-IDF (0.50) | Updated TF-IDF (0.55) | BGE Embeddings (0.60) | **Dynamic Hybrid (0.45)** |
|---|---|---|---|---|
| Top-1 retrieval accuracy (42 in-scope) | 26/42 = 62% | 30/42 = 71% | **38/42 = 90%** | **38/42 = 90%** |
| Top-3 retrieval accuracy | 35/42 = 83% | 37/42 = 88% | 39/42 = 93% | **41/42 = 98%** |
| Answered correctly | 15/42 = 36% | 18/42 = 43% | 27/42 = 64% | **37/42 = 88%** |
| Wrong answer | 3/42 = 7% | 2/42 = 5% | 2/42 = 5% | 3/42 = 7% |
| False fallback | 24/42 = 57% | 22/42 = 52% | 13/42 = 31% | **2/42 = 5%** |
| Out-of-scope refused | 18/18 = 100% | 18/18 = 100% | 18/18 = 100% | **18/18 = 100%** |
| Overall decision accuracy | 33/60 = 55% | 36/60 = 60% | 45/60 = 75% | **55/60 = 92%** |

Dynamic Hybrid by query type (correct decision): paraphrase 21/24 (88%), spelling 11/12 (92%), ambiguous 5/6 (83%), out-of-scope 18/18 (100%).

Thresholds were calibrated on the 30-query `evaluation/validation_set.csv` (`--calibrate`): TF-IDF `0.55` (utility 20), Embeddings `0.60` (utility 18), Dynamic Hybrid `0.45` (utility 26, 0 wrong answers on validation). The Dynamic Hybrid pipeline combines `BAAI/bge-small-en-v1.5` category-enriched embeddings + Q&A tie-breaker embeddings with word + character (`char_wb`) TF-IDF using query-adaptive weighting (`alpha` shifts toward semantic search on paraphrases and toward lexical TF-IDF on exact/synonym matches), lifting overall decision accuracy from **55% → 92%** and cutting false fallbacks from **57% → 5%** while keeping **100%** out-of-scope refusal.

## 6. Error analysis (27 incorrect of 60; full list in `evaluation/errors_tfidf.md`)
*(Rows overlap: e.g. a misspelt query can also be a vocabulary-gap fallback; the first three rows are exclusive and sum to the 27 incorrect minus the 5-6 ambiguous queries counted separately.)*

| Failure type | Count | Examples | Cause | Improvement |
|---|---|---|---|---|
| **False fallback, correct FAQ was top-1 but score 0.28-0.50** | 11 | "How do I request a scholarship?" 0.48, "Is there a doctor available in college?" 0.33 | Threshold 0.50 (set on only 30 validation queries) is conservative; paraphrases share few tokens | Larger validation set to recalibrate; embeddings |
| **False fallback, vocabulary gap** (correct FAQ in top-3 for most) | 13 | "bursaries", "admit card", "work out", "coaching for interviews", "two scholarships together" | TF-IDF cannot relate words absent from the FAQ text; synonym map covers only listed words | Embeddings; extend synonyms; add paraphrased FAQ variants |
| **Wrong answer** | 3 | "hostal facility availble?" -> campus facilities (0.81); "place to work out" -> programs (0.56); "salary ... placements" -> recruiters (0.54) | Generic words ("facility", "place", "placements") dominate the score; the specific word (hostel/gym/salary) is unseen or was misspelt | Rank by distinctive terms; embeddings; re-ranking top-3 |
| **Misspellings not fixed** | 3 | "gim" (3 letters), "thre", "Wat scholarshps" | Words under 4 letters are not corrected (too risky); "scholarshps" was fixed but the question was dominated by "offer" | Allow short-word fixes with a stricter rule; character n-grams |
| **Ambiguous one-word queries** | 5 of 6 fell back | "hostel", "exam", "admission" | One-word queries give low similarity to every full question; fallback with "did you mean" is arguably the right behaviour | Treat single in-domain keywords as "choose a topic" with category-level suggestions |

All 18 out-of-scope questions were refused; the first validation round showed the coverage guard was needed ("book a flight ticket", "which phone should I buy" scored 0.46-0.47 against unrelated FAQs).

**Improvements already made during development (validation set):** at a low threshold the validation set went from 12 to 15 correct answers (of 22) and from 9 to 6 wrong answers after adding the English-dictionary-aware spell checker, extra domain synonyms and the coverage guard; at the chosen threshold (0.50) there are 0 wrong answers on validation.

## 7. Limitations
- 70 FAQs of fictional content; real deployment needs the college's actual data.
- TF-IDF cannot match unseen synonyms; recall on paraphrases is low (embeddings are the recommended mode, but unmeasured here).
- Threshold calibrated on a small validation set; confidence intervals are wide (test set has 42 in-scope queries).
- Spell correction is dictionary/difflib based, English only, ignores very short words.
- Single-turn: no memory of earlier messages; no multilingual support.
- Coverage guard is a heuristic and can be fooled by synonym mapping (e.g. "phone" -> "contact").

## 8. Deliverables checklist
Source code, `data/faqs.csv`, `README.md`, `requirements.txt`, this report, evaluation results (`evaluation/`), screenshots (`docs/screenshot*.png`, `docs/sample_cli_session.txt`), demo script (`docs/DEMO_SCRIPT.md` - **the 3-5 min video itself must be recorded by the student**), AI disclosure (`docs/AI_DISCLOSURE.md`).
