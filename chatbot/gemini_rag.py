"""
Gemini RAG generation module (`google-genai` SDK).

Takes the top-k retrieved FAQ entries from the hybrid/vector retriever and
synthesizes a grounded answer using `gemini-4-hydrogen`.
Reads `GEMINI_API_KEY` from the environment when not passed explicitly.
"""

import os
from functools import lru_cache
from typing import Any

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"


@lru_cache(maxsize=4)
def _get_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def is_gemini_configured(api_key: str | None = None) -> bool:
    """Return True if a Gemini API key is available."""
    return bool((api_key or os.environ.get("GEMINI_API_KEY") or "").strip())


def generate_rag_answer(
    question: str,
    retrieved_faqs: list[dict[str, Any]],
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """
    Generate a grounded, concise answer from *retrieved_faqs* using Gemini.
    Reuses a cached client and trims context to top-2 relevant chunks for low latency.
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is required to use Gemini RAG.")
    if not retrieved_faqs:
        raise ValueError("At least one retrieved FAQ is required for RAG generation.")

    # Keep only top-2 highest-scoring chunks and cap answer length to minimize prompt tokens
    context_blocks = []
    for idx, item in enumerate(retrieved_faqs[:2], start=1):
        ans_snippet = str(item.get("answer", "")).strip()[:360]
        context_blocks.append(
            f"[{idx}] ({item.get('category', 'General')}) Q: {item.get('question', '')}\n"
            f"A: {ans_snippet}"
        )
    context_text = "\n\n".join(context_blocks)

    prompt = (
        "You are an intelligent College Helpdesk Assistant. "
        "Reply in 1 to 2 short, crisp, direct sentences using ONLY the retrieved college FAQ context below. "
        "Pay strict attention to negations (such as 'without', 'no', 'not'): if the context says a requirement is mandatory and the student asks if they can skip it, answer 'No, ...' directly. "
        "Do not add filler, greetings, or unverified facts.\n\n"
        f"Retrieved FAQ Context:\n{context_text}\n\n"
        f"Student Question: {question}\n\n"
        "Short Answer:"
    )

    client = _get_client(key)
    interaction = client.interactions.create(
        model=model,
        input=prompt,
    )
    text = getattr(interaction, "output_text", None) or ""
    return text.strip()
