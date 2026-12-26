"""The full RAG pipeline: ingest documents once, then ask as many questions as you like."""
from pathlib import Path
from typing import Any, Dict

from . import config
from .data_loader import load_documents
from .embedding import EmbeddingManager
from .generator import NO_ANSWER, build_context, create_llm, generate_answer
from .retriever import Retriever
from .text_splitter import split_documents
from .vector_store import VectorStore


class RAGPipeline:
    """
    Wires the steps together:
        ingest(): load -> split -> embed -> store
        ask():    retrieve -> build context -> generate -> answer + sources + confidence
    """

    def __init__(self, llm=None):
        self.embedding_manager = EmbeddingManager()
        self.vector_store = VectorStore()
        self.retriever = Retriever(self.vector_store, self.embedding_manager)
        self.llm = llm or create_llm()

    def ingest(self, data_dir: Path = config.DATA_DIR, rebuild: bool = True) -> int:
        """
        Load, split, embed and store every document in data_dir. Returns the chunk count.
        rebuild=True clears the collection first, so changed chunk settings don't leave old chunks behind.
        """
        documents = load_documents(data_dir)
        if not documents:
            print("No documents found, nothing to ingest")
            return 0

        chunks = split_documents(documents)
        embeddings = self.embedding_manager.embed([c.page_content for c in chunks])

        if rebuild:
            self.vector_store.reset()
        self.vector_store.add(chunks, embeddings)
        return len(chunks)

    def ask(self, question: str, top_k: int = config.TOP_K, min_score: float = config.MIN_SCORE,
            return_context: bool = False) -> Dict[str, Any]:
        """
        Answer a question from the stored documents. Returns:
          answer, sources, confidence (best chunk's similarity, 0 if no answer),
          and context (the text sent to the LLM) if return_context=True.
        """
        if self.vector_store.count() == 0:
            raise RuntimeError("The vector store is empty. Run ingest() first.")

        chunks = self.retriever.retrieve(question, top_k=top_k, min_score=min_score)

        if not chunks:
            result = {"answer": "I couldn't find relevant information in the documents.",
                      "sources": [], "confidence": 0.0}
            if return_context:
                result["context"] = ""
            return result

        context = build_context(chunks)
        answer = generate_answer(self.llm, question, context)

        sources = [
            {"number": i,
             "source_file": c["metadata"]["source_file"],
             "page": c["metadata"].get("page", 0) + 1,
             "score": round(c["similarity_score"], 3),
             "preview": c["content"][:120].replace("\n", " ") + "..."}
            for i, c in enumerate(chunks, start=1)
        ]

        # Confidence measures RETRIEVAL quality, not whether the answer is correct
        confidence = round(max(c["similarity_score"] for c in chunks), 3)
        if NO_ANSWER.lower().rstrip(".") in answer.lower():
            confidence = 0.0

        result = {"answer": answer, "sources": sources, "confidence": confidence}
        if return_context:
            result["context"] = context
        return result


def print_result(result: Dict[str, Any]):
    """Pretty-print the output of RAGPipeline.ask()."""
    confidence = result["confidence"]
    level = "HIGH" if confidence >= 0.5 else "MEDIUM" if confidence >= 0.3 else "LOW"

    print("\n" + "=" * 70)
    print("ANSWER:\n" + result["answer"])
    print(f"\nCONFIDENCE: {confidence} ({level})")
    if result["sources"]:
        print("\nSOURCES:")
        for s in result["sources"]:
            print(f"  [{s['number']}] {s['source_file']} (page {s['page']}), score={s['score']}")
            print(f"      {s['preview']}")
    if result.get("context"):
        print("\nFULL CONTEXT SENT TO THE LLM:\n" + result["context"])
    print("=" * 70)
