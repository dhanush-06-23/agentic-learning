"""
Run the RAG pipeline from the command line.

Run from the repo root (on Windows use .venv\\Scripts\\python):

    .venv/Scripts/python Rag/main.py --ingest                        # build the vector store
    .venv/Scripts/python Rag/main.py "How does agentic RAG work?"    # ask a question
    .venv/Scripts/python Rag/main.py --ingest "What is a vector DB?" # both
    .venv/Scripts/python Rag/main.py                                 # interactive mode

(Avoid "uv run" while notebook kernels are open: it may re-sync the venv and hit locked files.)
"""
import argparse
import sys
from pathlib import Path

# Make "src" importable whichever folder you run this from
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import RAGPipeline, print_result  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Ask questions about your documents")
    parser.add_argument("question", nargs="?", help="question to ask (omit for interactive mode)")
    parser.add_argument("--ingest", action="store_true", help="load and index the documents first")
    parser.add_argument("--top-k", type=int, default=3, help="number of chunks to retrieve")
    parser.add_argument("--context", action="store_true", help="also print the context sent to the LLM")
    args = parser.parse_args()

    pipeline = RAGPipeline()

    if args.ingest or pipeline.vector_store.count() == 0:
        pipeline.ingest()

    if args.question:
        print_result(pipeline.ask(args.question, top_k=args.top_k, return_context=args.context))
    elif not args.ingest:
        print("\nAsk a question (or type 'exit'):")
        while (question := input("\n> ").strip()).lower() not in {"exit", "quit", ""}:
            print_result(pipeline.ask(question, top_k=args.top_k, return_context=args.context))


if __name__ == "__main__":
    main()
