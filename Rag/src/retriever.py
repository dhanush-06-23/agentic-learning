"""Step 5 - Retrieve: find the chunks most relevant to a question."""
from typing import Any, Dict, List

from . import config
from .embedding import EmbeddingManager
from .vector_store import VectorStore


class Retriever:
    """Embeds a question with the SAME model used for the chunks, then searches the store."""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = config.TOP_K,
                 min_score: float = config.MIN_SCORE) -> List[Dict[str, Any]]:
        """Return up to top_k chunks scoring at least min_score, best first, with a rank."""
        query_embedding = self.embedding_manager.embed_query(query)
        results = self.vector_store.query(query_embedding, top_k=top_k)

        kept = [r for r in results if r["similarity_score"] >= min_score]
        for rank, r in enumerate(kept, start=1):
            r["rank"] = rank
        return kept
