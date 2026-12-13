"""
Gemini RAG generation module (`google-genai` SDK).

Takes the top-k retrieved FAQ entries from the hybrid/vector retriever and
synthesizes a grounded answer using `gemini-4-hydrogen`.
Reads `GEMINI_API_KEY` from the environment when not passed explicitly.
"""

import os
from typing import Any

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"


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
    Generate a grounded answer from *retrieved_faqs* using Gemini.
    Raises ValueError if no API key is configured.
    """
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY is required to use Gemini RAG.")
    if not retrieved_faqs:
        raise ValueError("At least one retrieved FAQ is required for RAG generation.")

    context_blocks = []
    for idx, item in enumerate(retrieved_faqs, start=1):
        context_blocks.append(
            f"[{idx}] ({item.get('category', 'General')}) Q: {item.get('question', '')}\n"
            f"A: {item.get('answer', '')}"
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

    from google import genai

    client = genai.Client(api_key=key)
    interaction = client.interactions.create(
        model=model,
        input=prompt,
    )
    text = getattr(interaction, "output_text", None) or ""
    return text.strip()
