"""Step 1 - Load: read PDF and text files from a folder into LangChain Documents."""
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


def load_pdfs(directory: Path) -> List[Document]:
    """Load every PDF under `directory`. Each page becomes one Document."""
    documents = []
    for pdf_file in sorted(Path(directory).glob("**/*.pdf")):
        try:
            pages = PyPDFLoader(str(pdf_file)).load()
            for page in pages:
                page.metadata["source_file"] = pdf_file.name
                page.metadata["file_type"] = "pdf"
            documents.extend(pages)
            print(f"  Loaded {len(pages)} pages from {pdf_file.name}")
        except Exception as e:
            print(f"  Skipped {pdf_file.name}: {e}")
    return documents


def load_text_files(directory: Path) -> List[Document]:
    """Load every .txt file under `directory`. Each file becomes one Document."""
    documents = []
    for txt_file in sorted(Path(directory).glob("**/*.txt")):
        try:
            docs = TextLoader(str(txt_file), encoding="utf-8").load()
            for doc in docs:
                doc.metadata["source_file"] = txt_file.name
                doc.metadata["file_type"] = "txt"
                doc.metadata["page"] = 0  # text files have no pages; keeps metadata uniform
            documents.extend(docs)
            print(f"  Loaded {txt_file.name}")
        except Exception as e:
            print(f"  Skipped {txt_file.name}: {e}")
    return documents


def load_documents(directory: Path) -> List[Document]:
    """Load all supported files (PDF and .txt) from `directory`."""
    print(f"Loading documents from {directory}")
    documents = load_pdfs(directory) + load_text_files(directory)
    print(f"Total documents loaded: {len(documents)}")
    return documents
