"""Step 2 - Split: cut documents into smaller, overlapping chunks."""
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config


def split_documents(
    documents: List[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    min_chunk_length: int = config.MIN_CHUNK_LENGTH,
) -> List[Document]:
    """Split documents into chunks, dropping leftovers shorter than `min_chunk_length`."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],  # paragraphs, then lines, then words
    )
    chunks = splitter.split_documents(documents)

    # Tiny chunks match everything vaguely and pollute retrieval, so drop them
    kept = [c for c in chunks if len(c.page_content.strip()) >= min_chunk_length]
    print(f"Split {len(documents)} documents into {len(chunks)} chunks "
          f"({len(chunks) - len(kept)} tiny chunks dropped, {len(kept)} kept)")
    return kept
