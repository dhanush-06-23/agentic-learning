"""Central settings for the RAG pipeline. Change values here, not inside the modules."""
from pathlib import Path

from dotenv import load_dotenv

# Rag/src/config.py -> parents[0]=src, [1]=Rag, [2]=repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load API keys from the repo's .env file, whatever folder you run from
load_dotenv(PROJECT_ROOT / ".env")

# --- Data ---
DATA_DIR = PROJECT_ROOT / "data"                 # PDFs and .txt files are searched here
VECTOR_STORE_DIR = DATA_DIR / "vector_store"     # where ChromaDB saves its files
COLLECTION_NAME = "rag_pipeline"                 # separate from the notebook's "pdf_documents"

# --- Chunking ---
CHUNK_SIZE = 500          # max characters per chunk
CHUNK_OVERLAP = 100       # characters shared between neighbouring chunks
MIN_CHUNK_LENGTH = 50     # drop tiny leftover chunks like "results."

# --- Embeddings ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # local sentence-transformers model, 384 dimensions

# --- Retrieval ---
TOP_K = 3                 # how many chunks to retrieve
MIN_SCORE = 0.2           # drop chunks with similarity below this

# --- LLM ---
LLM_MODEL = "qwen/qwen3.8-27b"
LLM_PROVIDER = "groq"     # e.g. "openai" with LLM_MODEL = "gpt-5.4"
LLM_TEMPERATURE = 0
