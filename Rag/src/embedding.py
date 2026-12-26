"""Step 3 - Embed: turn text into vectors with a sentence-transformers model."""
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from . import config


class EmbeddingManager:
    """Loads the embedding model once and reuses it for every call."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        self.model_name = model_name
        print(f"Loading embedding model: {model_name}")
        # Downloads the model the first time, then uses the local cache
        self.model = SentenceTransformer(model_name)
        print(f"Embedding dimension: {self.model.get_embedding_dimension()}")

    def embed(self, texts: List[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dimension): one vector per text."""
        return self.model.encode(texts, show_progress_bar=False)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single question and return its vector."""
        return self.embed([query])[0]
