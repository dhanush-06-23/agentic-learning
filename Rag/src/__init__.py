"""Modular RAG pipeline: load -> split -> embed -> store -> retrieve -> generate."""
from .pipeline import RAGPipeline, print_result

__all__ = ["RAGPipeline", "print_result"]
