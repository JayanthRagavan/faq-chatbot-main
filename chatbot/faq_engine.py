"""
FAQ chatbot engine

Ties the modules together:
  1. Loads the knowledge base from data/faqs.csv (id, category, question, answer)
  2. Builds a retrieval index once at startup (TF-IDF or sentence embeddings)
  3. For every user query:
       a. corrects spelling against the knowledge-base vocabulary
       b. preprocesses it (TF-IDF mode) or embeds it (embeddings mode)
       c. ranks all FAQs by cosine similarity and keeps the top 3
       d. compares the best score with a configurable confidence threshold
       e. answers, or falls back and logs the unsupported question

Adding knowledge never needs a code change: append a row to the CSV
(only `question` and `answer` are required; `category` and `id` are optional).

Public API:
  FAQEngine(csv_path, threshold=None, method="auto")
      .ask(question, threshold=None, top_k=3) -> dict
"""

import csv
import os
import re
from datetime import datetime

import pandas as pd

from chatbot.preprocess import SYNONYMS, preprocess
from chatbot.similarity import get_all_scores, rank_scores
from chatbot.spellcheck import SpellCorrector
from chatbot.vectorizer import build_tfidf, transform_query

# Default confidence threshold per method (chosen on evaluation/validation_set.csv
# with `python evaluation/evaluate.py --calibrate --method <name>`).
DEFAULT_THRESHOLDS = {"tfidf": 0.55, "embeddings": 0.60, "hybrid": 0.45}

# Weight of semantic embeddings vs TF-IDF in hybrid mode:
# score = HYBRID_ALPHA * semantic_score + (1 - HYBRID_ALPHA) * tfidf_score
HYBRID_ALPHA = 0.65

# Out-of-scope guard: minimum share of query content words present in the KB.
# In hybrid/embeddings mode semantic similarity handles paraphrases, so 0.0.
MIN_COVERAGE = {"tfidf": 0.5, "embeddings": 0.0, "hybrid": 0.0}

# Below  suggest_ratio * threshold  the bot does not even offer "did you mean".
SUGGEST_RATIO = 0.5
# If #1 and #2 are closer than this, the question is flagged as ambiguous.
AMBIGUITY_MARGIN = 0.05

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(_BASE_DIR, "data", "faqs.csv")
SMU_CSV = os.path.join(_BASE_DIR, "data", "smu_faqs_preprocessed.csv")
UNKNOWN_LOG = os.path.join(_BASE_DIR, "logs", "unknown_questions.csv")

FALLBACK_MESSAGE = (
    "I am unable to answer this question. "
    "Please ask a question related to college services, or contact the college office."
)


class FAQEngine:
    """
    Parameters
    ----------
    csv_path  : knowledge-base CSV (needs `question` and `answer` columns)
    threshold : minimum cosine similarity needed to answer (None = method default)
    method    : "auto" (default): sentence embeddings if sentence-transformers and its
                model are available, otherwise TF-IDF.  "tfidf" / "embeddings" force one.
                The method actually used is stored in `self.method`.
    """

    def __init__(
        self,
        csv_path: str | list[str] = DEFAULT_CSV,
        threshold: float | None = None,
        method: str = "auto",
        hybrid_alpha: float = HYBRID_ALPHA,
        use_pinecone: bool = False,
        pinecone_api_key: str | None = None,
        pinecone_index: str | None = None,
        use_gemini: bool = False,
        gemini_api_key: str | None = None,
    ):
        if method not in {*DEFAULT_THRESHOLDS, "auto"}:
            raise ValueError(f"method must be one of {sorted([*DEFAULT_THRESHOLDS, 'auto'])}")
        if not 0.0 <= hybrid_alpha <= 1.0:
            raise ValueError("hybrid_alpha must be between 0.0 and 1.0")
        self.requested_method = method
        self.hybrid_alpha = hybrid_alpha
        self.use_pinecone = use_pinecone
        self.pinecone_api_key = pinecone_api_key
        self.pinecone_index = pinecone_index
        self.pinecone_store = None
        self.pinecone_active = False
        self.use_gemini = use_gemini
        self.gemini_api_key = gemini_api_key
        self.fallback_reason = None
        self._load_faqs(csv_path)
        if method == "auto":
            try:
                self._set_method("hybrid", threshold)
            except Exception as exc:  # package or model not available (offline, not installed)
                self.fallback_reason = f"Sentence-embedding model unavailable ({type(exc).__name__}); using TF-IDF instead."
                self._set_method("tfidf", threshold)
        else:
            self._set_method(method, threshold)
        self._ensure_log_file()

    def _set_method(self, method: str, threshold: float | None) -> None:
        self.method = method
        self.threshold = DEFAULT_THRESHOLDS[method] if threshold is None else threshold
        self.min_coverage = MIN_COVERAGE[method]
        self._build_index()

    # -- initialisation -----------------------------------------------------

    def _load_faqs(self, csv_path: str | list[str]) -> None:
        paths = [csv_path] if isinstance(csv_path, str) else list(csv_path)
        frames = []
        for path in paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Knowledge base not found: {path}")
            df = pd.read_csv(path).dropna(subset=["question", "answer"])
            if "question" not in df.columns or "answer" not in df.columns:
                raise ValueError(f"CSV at '{path}' must contain 'question' and 'answer' columns.")
            frames.append(df)
        combined = pd.concat(frames, ignore_index=True)
        # Deduplicate questions case-insensitively while preserving order
        combined["_qkey"] = combined["question"].astype(str).str.strip().str.casefold()
        combined = combined.drop_duplicates(subset=["_qkey"], keep="first").drop(columns=["_qkey"]).reset_index(drop=True)
        self.questions: list[str] = combined["question"].astype(str).tolist()
        self.answers: list[str] = combined["answer"].astype(str).tolist()
        self.categories: list[str] = (
            combined["category"].fillna("General").astype(str).tolist()
            if "category" in combined.columns
            else ["General"] * len(combined)
        )
        self.ids: list[str] = (
            combined["id"].astype(str).tolist()
            if "id" in combined.columns
            else [f"Q{i + 1}" for i in range(len(combined))]
        )
        self._id_to_pos: dict[str, int] = {fid: idx for idx, fid in enumerate(self.ids)}
        self.kb_vocab = set(" ".join(preprocess(t) for t in self.questions + self.answers).split())
        self.speller = SpellCorrector(self.questions + self.answers, extra_words=SYNONYMS)

    def _build_index(self) -> None:
        self.vectorizer = None
        self.tfidf_index = None
        self.emb_index = None
        self.ans_emb_index = None
        if self.method in {"tfidf", "hybrid"}:
            # Index question text only: answers would pull unrelated questions together.
            self.vectorizer, self.tfidf_index = build_tfidf([preprocess(q) for q in self.questions])
        if self.method in {"embeddings", "hybrid"}:
            from chatbot.embedder import build_embeddings

            # Include category context to disambiguate short/ambiguous queries
            enriched = [f"{cat}: {q}" for cat, q in zip(self.categories, self.questions)]
            self.emb_index = build_embeddings(enriched)
            if self.method == "hybrid":
                # Light Q+A index used only as a tie-breaker in hybrid fusion
                qa_enriched = [f"{cat}: {q} {a}" for cat, q, a in zip(self.categories, self.questions, self.answers)]
                self.ans_emb_index = build_embeddings(qa_enriched)
            if self.use_pinecone:
                self._init_pinecone()
        self.index = self.emb_index if self.method == "embeddings" else self.tfidf_index

    def _init_pinecone(self) -> None:
        """Connect to Pinecone and sync the current FAQ embeddings if configured."""
        try:
            from chatbot.pinecone_store import PineconeFAQStore

            dim = int(self.emb_index.shape[1]) if self.emb_index is not None else 384
            store = PineconeFAQStore(
                api_key=self.pinecone_api_key,
                index_name=self.pinecone_index,
                dimension=dim,
            )
            store.upsert_faqs(self.ids, self.categories, self.questions, self.answers, self.emb_index)
            self.pinecone_store = store
            self.pinecone_active = True
        except Exception as exc:
            self.pinecone_store = None
            self.pinecone_active = False
            self.fallback_reason = f"Pinecone unavailable ({type(exc).__name__}: {exc}); using local vector index."

    def sync_pinecone(self) -> int:
        """Upsert all loaded FAQ embeddings into Pinecone and return count synced."""
        if self.emb_index is None:
            from chatbot.embedder import build_embeddings

            enriched = [f"{cat}: {q}" for cat, q in zip(self.categories, self.questions)]
            self.emb_index = build_embeddings(enriched)
        if self.pinecone_store is None:
            from chatbot.pinecone_store import PineconeFAQStore

            dim = int(self.emb_index.shape[1])
            self.pinecone_store = PineconeFAQStore(
                api_key=self.pinecone_api_key,
                index_name=self.pinecone_index,
                dimension=dim,
            )
        count = self.pinecone_store.upsert_faqs(self.ids, self.categories, self.questions, self.answers, self.emb_index)
        self.pinecone_active = True
        return count

    def _coverage(self, text: str) -> float:
        """Share of the query's content words that appear anywhere in the knowledge base."""
        tokens = preprocess(text).split()
        return sum(t in self.kb_vocab for t in tokens) / len(tokens) if tokens else 0.0

    def _ensure_log_file(self) -> None:
        try:
            os.makedirs(os.path.dirname(UNKNOWN_LOG), exist_ok=True)
            if not os.path.exists(UNKNOWN_LOG) or os.path.getsize(UNKNOWN_LOG) == 0:
                with open(UNKNOWN_LOG, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(["timestamp", "question", "best_score"])
        except OSError:
            pass

    @property
    def categories_list(self) -> list[str]:
        return sorted(set(self.categories))

    # -- public API ---------------------------------------------------------

    def ask(self, question: str, threshold: float | None = None, top_k: int = 3) -> dict:
        """
        Answer *question*. Returns a dict with:
          answer, score, category, matched_question, confident, ambiguous,
          corrected_query, corrections, top_matches[{id, question, category, score}],
          method, tfidf_score, semantic_score
        `threshold` overrides the engine default for this call only.
        """
        threshold = self.threshold if threshold is None else threshold
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        question = (question or "").strip()
        corrected, corrections = self.speller.correct(question)

        tfidf_scores = None
        emb_scores = None
        if question:
            if self.method in {"tfidf", "hybrid"}:
                q_tfidf = transform_query(self.vectorizer, preprocess(corrected))
                tfidf_scores = get_all_scores(q_tfidf, self.tfidf_index)
            if self.method in {"embeddings", "hybrid"}:
                from chatbot.embedder import embed_query

                q_emb = embed_query(corrected)
                if self.pinecone_active and self.pinecone_store is not None:
                    import numpy as np

                    emb_scores = np.zeros(len(self.questions), dtype=float)
                    for m in self.pinecone_store.query(q_emb, top_k=min(max(top_k * 5, 25), len(self.questions))):
                        pos = self._id_to_pos.get(m["id"])
                        if pos is not None:
                            emb_scores[pos] = max(0.0, min(1.0, float(m["score"])))
                else:
                    emb_scores = get_all_scores(q_emb, self.emb_index)

            if self.method == "hybrid":
                max_emb = float(emb_scores.max()) if len(emb_scores) else 0.0
                max_tfidf = float(tfidf_scores.max()) if len(tfidf_scores) else 0.0
                # Dynamic query-adaptive weighting: favor semantic on paraphrases, lexical on exact/synonym matches
                dynamic_alpha = min(0.88, max(0.45, self.hybrid_alpha + 0.30 * (max_emb - max_tfidf)))
                scores = dynamic_alpha * emb_scores + (1.0 - dynamic_alpha) * tfidf_scores
                if self.ans_emb_index is not None:
                    ans_scores = get_all_scores(q_emb, self.ans_emb_index)
                    scores = 0.88 * scores + 0.12 * ans_scores
            elif self.method == "embeddings":
                scores = emb_scores
            else:
                scores = tfidf_scores
            ranked = rank_scores(scores, k=top_k)
        else:
            ranked = []

        top_matches = [
            {"id": self.ids[i], "question": self.questions[i], "category": self.categories[i], "score": round(s, 4)}
            for i, s in ranked
            if s > 0                       # never suggest a zero-similarity FAQ
        ]
        best_idx, best_score = ranked[0] if ranked else (0, 0.0)
        coverage = self._coverage(corrected)
        # In TF-IDF mode, allow a slight threshold margin when query vocabulary is strongly in-domain
        # and the top match clearly leads #2, reducing false fallbacks on valid paraphrases.
        effective_threshold = threshold
        if self.method == "tfidf" and len(ranked) > 1 and coverage >= 0.75 and (best_score - ranked[1][1]) >= 0.08:
            effective_threshold = max(0.0, threshold - 0.05)

        confident = bool(ranked) and best_score >= effective_threshold and best_score > 0 and coverage >= self.min_coverage
        ambiguous = confident and len(ranked) > 1 and (best_score - ranked[1][1]) < AMBIGUITY_MARGIN

        rag_used = False
        if confident:
            answer, category = self.answers[best_idx], self.categories[best_idx]
            if self.use_gemini:
                try:
                    from chatbot.gemini_rag import generate_rag_answer, is_gemini_configured

                    if is_gemini_configured(self.gemini_api_key):
                        retrieved = [
                            {
                                "id": self.ids[i],
                                "question": self.questions[i],
                                "answer": self.answers[i],
                                "category": self.categories[i],
                                "score": s,
                            }
                            for i, s in ranked
                            if s > 0
                        ]
                        rag_answer = generate_rag_answer(
                            corrected or question,
                            retrieved,
                            api_key=self.gemini_api_key,
                        )
                        if rag_answer:
                            answer = rag_answer
                            rag_used = True
                except Exception:
                    # Gracefully fall back to the direct retrieved FAQ answer
                    pass
            if not rag_used and re.search(r"\b(without|no|not|never|exempt|skip|waive|don't|dont)\b", question, re.I):
                if re.match(r"^(yes|no)[.,!:\s]+", answer, re.I):
                    stripped = re.sub(r"^(yes|no)[.,!:\s]+", "", answer, count=1, flags=re.I).strip()
                    answer = f'Regarding "{self.questions[best_idx]}": {stripped}'
        else:
            answer, category = FALLBACK_MESSAGE, None
            if question:
                self._log_unknown(question, best_score)
            # Only offer "did you mean" when something is at least vaguely close.
            if best_score < SUGGEST_RATIO * threshold:
                top_matches = []

        confidence_level = "high" if (confident and best_score >= threshold + 0.15) else ("medium" if confident else "low")

        return {
            "answer": answer,
            "score": round(best_score, 4),
            "category": category,
            "matched_question": self.questions[best_idx] if ranked else None,
            "confident": confident,
            "confidence_level": confidence_level,
            "ambiguous": ambiguous,
            "coverage": round(coverage, 2),
            "corrected_query": corrected,
            "corrections": corrections,
            "top_matches": top_matches,
            "method": self.method,
            "rag_used": rag_used,
            "tfidf_score": round(float(tfidf_scores[best_idx]), 4) if tfidf_scores is not None and ranked else None,
            "semantic_score": round(float(emb_scores[best_idx]), 4) if emb_scores is not None and ranked else None,
        }

    # -- logging ------------------------------------------------------------

    def _log_unknown(self, question: str, score: float) -> None:
        try:
            with open(UNKNOWN_LOG, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), question, round(score, 4)])
        except OSError:
            pass
