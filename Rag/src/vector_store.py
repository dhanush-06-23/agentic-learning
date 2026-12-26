"""Step 4 - Store: save chunks and their vectors in a persistent ChromaDB collection."""
from pathlib import Path
from typing import Any, Dict, List

import chromadb
import numpy as np
from langchain_core.documents import Document

from . import config


class VectorStore:
    """Thin wrapper around a ChromaDB collection that uses cosine similarity."""

    def __init__(self, collection_name: str = config.COLLECTION_NAME,
                 persist_directory: Path = config.VECTOR_STORE_DIR):
        self.collection_name = collection_name
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self._get_collection()

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def reset(self):
        """Delete all chunks, e.g. before re-ingesting with new chunk settings."""
        self.client.delete_collection(self.collection_name)
        self.collection = self._get_collection()

    def add(self, chunks: List[Document], embeddings: np.ndarray):
        """Store chunks with their vectors. Re-adding the same chunks updates them (no duplicates)."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        ids = [f"{c.metadata.get('source_file', 'doc')}_p{c.metadata.get('page', 0)}_{i}"
               for i, c in enumerate(chunks)]
        self.collection.upsert(
            ids=ids,
            documents=[c.page_content for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=[e.tolist() for e in embeddings],  # Chroma wants plain lists
        )
        print(f"Stored {len(chunks)} chunks. Collection now holds {self.count()} chunks")

    def query(self, query_embedding: np.ndarray, top_k: int) -> List[Dict[str, Any]]:
        """Return the top_k nearest chunks as dicts with content, metadata and similarity score."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )
        # Chroma returns one inner list per query; we sent one query, so take [0]
        return [
            {"id": doc_id, "content": text, "metadata": meta, "similarity_score": 1 - distance}
            for doc_id, text, meta, distance in zip(
                results["ids"][0], results["documents"][0],
                results["metadatas"][0], results["distances"][0],
            )
        ]
