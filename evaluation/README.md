# Evaluation

| File | Purpose |
|---|---|
| `validation_set.csv` | 30 queries used **only** to choose the confidence threshold (`--calibrate`). |
| `test_set.csv` | 60 queries used **only** to report results: 24 paraphrases, 12 spelling errors, 6 ambiguous, 18 out-of-scope. |
| `evaluate.py` | Computes the metrics, writes `results_<method>.csv` and `errors_<method>.md`. |
| `results_tfidf.csv` | Every test query, spell-corrected form, best match, top-3 ids, score and outcome. |
| `errors_tfidf.md` | Only the incorrect responses (input to the error analysis in `docs/TECHNICAL_REPORT.md`). |

Columns: `query, expected, type`. `expected` is an FAQ **id** (ids survive adding/removing rows),
several acceptable ids separated by `|` for ambiguous queries, or `OUT` for a question that must be refused.

```bash
python evaluation/evaluate.py --calibrate                 # threshold on validation set
python evaluation/evaluate.py                             # TF-IDF on test set
python evaluation/evaluate.py --method both               # TF-IDF vs sentence embeddings
python evaluation/evaluate.py --calibrate --method embeddings
```

The threshold maximises `correct answers + correct refusals - 2 x (wrong answers + out-of-scope leaks)`:
a confidently wrong answer is treated as twice as bad as a refusal.
