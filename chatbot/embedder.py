"""
Sentence-embedding retrieval (alternative to TF-IDF)

TF-IDF can only match questions that share words with an FAQ, so
"Can I live on campus?" never reaches "Does the university offer student
housing?". A sentence-embedding model maps text to vectors by *meaning*,
so differently worded questions about the same thing land close together.

Model: sentence-transformers/all-MiniLM-L6-v2 (small, CPU-friendly, ~90 MB,
downloaded automatically on first use).

Public API:
  build_embeddings(questions: list[str]) -> numpy array (n_questions, dim)
  embed_query(question: str)             -> numpy array (1, dim)
"""

from functools import lru_cache

MODEL_NAME = "BAAI/bge-small-en-v1.5"
FALLBACK_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _model():
    # Imported lazily so the TF-IDF mode works without loading torch.
    from sentence_transformers import SentenceTransformer

    for name in (MODEL_NAME, FALLBACK_MODEL_NAME):
        try:
            return SentenceTransformer(name, local_files_only=True)
        except Exception:
            pass
    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception:
        return SentenceTransformer(FALLBACK_MODEL_NAME)


def build_embeddings(questions: list[str]):
    """Embed every FAQ question once at startup (vectors are L2-normalised)."""
    return _model().encode(questions, normalize_embeddings=True, show_progress_bar=False)


@lru_cache(maxsize=512)
def _embed_query_cached(text: str):
    return _model().encode([text], normalize_embeddings=True, show_progress_bar=False)


def embed_query(question: str):
    """Embed one user question into the same vector space (cached for repeated queries)."""
    model = _model()
    # BGE retrieval models perform best when queries carry the retrieval instruction prefix.
    text = question
    if getattr(model, "model_card_data", None) and "bge" in str(model.model_card_data.model_name or "").lower():
        text = f"Represent this sentence for searching relevant passages: {question}"
    return _embed_query_cached(text)
