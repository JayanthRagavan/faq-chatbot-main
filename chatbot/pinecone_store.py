"""
Pinecone vector database integration for storing and querying FAQ embeddings.

Reads `PINECONE_API_KEY` (and optional `PINECONE_INDEX_NAME`, `PINECONE_CLOUD`,
`PINECONE_REGION`) from environment variables when not passed explicitly.
"""

import os
from typing import Any


DEFAULT_INDEX_NAME = "college-faq-chatbot"


def is_pinecone_configured(api_key: str | None = None) -> bool:
    """Return True if a Pinecone API key is available."""
    return bool((api_key or os.environ.get("PINECONE_API_KEY") or "").strip())


class PineconeFAQStore:
    """Thin wrapper around the Pinecone Serverless v5+ SDK for FAQ vectors."""

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str = "faqs",
        dimension: int = 384,
        cloud: str | None = None,
        region: str | None = None,
    ):
        self.api_key = (api_key or os.environ.get("PINECONE_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("PINECONE_API_KEY is required to use the Pinecone database.")
        self.index_name = (index_name or os.environ.get("PINECONE_INDEX_NAME") or DEFAULT_INDEX_NAME).strip()
        self.namespace = namespace
        self.dimension = dimension
        self.cloud = (cloud or os.environ.get("PINECONE_CLOUD") or "aws").strip()
        self.region = (region or os.environ.get("PINECONE_REGION") or "us-east-1").strip()

        from pinecone import Pinecone

        self._pc = Pinecone(api_key=self.api_key)
        self._index = None

    def ensure_index(self) -> Any:
        """Create the Pinecone serverless index if it does not exist, then return it."""
        if self._index is not None:
            return self._index

        existing = {idx["name"] for idx in self._pc.list_indexes()}
        if self.index_name not in existing:
            from pinecone import ServerlessSpec

            self._pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
        self._index = self._pc.Index(self.index_name)
        return self._index

    def upsert_faqs(
        self,
        ids: list[str],
        categories: list[str],
        questions: list[str],
        answers: list[str],
        vectors,
        batch_size: int = 100,
    ) -> int:
        """Upsert all FAQ vectors and metadata into Pinecone; returns count upserted."""
        index = self.ensure_index()
        total = len(ids)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = [
                {
                    "id": str(ids[i]),
                    "values": [float(x) for x in vectors[i]],
                    "metadata": {
                        "category": str(categories[i]),
                        "question": str(questions[i]),
                        "answer": str(answers[i]),
                    },
                }
                for i in range(start, end)
            ]
            index.upsert(vectors=batch, namespace=self.namespace)
        return total

    def upsert_one(self, faq_id: str, category: str, question: str, answer: str, vector) -> None:
        """Upsert a single FAQ vector into Pinecone."""
        self.upsert_faqs([faq_id], [category], [question], [answer], [vector], batch_size=1)

    def delete_one(self, faq_id: str) -> None:
        """Delete a single FAQ vector from Pinecone by ID."""
        index = self.ensure_index()
        index.delete(ids=[str(faq_id)], namespace=self.namespace)

    def query(self, vector, top_k: int = 4) -> list[dict[str, Any]]:
        """Query Pinecone for the top-k closest FAQ vectors."""
        index = self.ensure_index()
        vec_list = [float(x) for x in (vector[0] if getattr(vector, "ndim", 1) == 2 else vector)]
        res = index.query(
            vector=vec_list,
            top_k=top_k,
            include_metadata=True,
            namespace=self.namespace,
        )
        matches = []
        for m in getattr(res, "matches", []) or []:
            meta = getattr(m, "metadata", None) or {}
            matches.append(
                {
                    "id": str(getattr(m, "id", "")),
                    "score": float(getattr(m, "score", 0.0)),
                    "category": str(meta.get("category", "General")),
                    "question": str(meta.get("question", "")),
                    "answer": str(meta.get("answer", "")),
                }
            )
        return matches
