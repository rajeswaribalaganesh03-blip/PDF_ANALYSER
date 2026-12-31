from pathlib import Path
import sys

from config import DOCS_DIR
from ingestion import UnsupportedFileError, build_vector_store, load_documents, split_documents
from graph import ask_rag, build_rag_graph


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else "chroma"
    files = [p for p in sorted(DOCS_DIR.iterdir()) if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".docx"}]

    try:
        docs, warnings = load_documents(files)
        for w in warnings:
            print(f"[WARNING] {w}")
        chunks = split_documents(docs)
        vector_store = build_vector_store(chunks, backend=backend)
    except UnsupportedFileError as exc:
        print(f"[ERROR] Ingestion failed: {exc}")
        return

    app = build_rag_graph(vector_store)
    thread_id = "eval-session-1"
    print(f"Ready ({backend.upper()}, {len(chunks)} chunks). Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        result = ask_rag(app, query, thread_id=thread_id)
        print(f"Rewritten Query: {result['rewritten_query']}")
        print(f"Assistant:\n{result['answer']}")
        if result["sources"]:
            print("Sources:\n  " + "\n  ".join(result["sources"]))
        print("-" * 60)


if __name__ == "__main__":
    main()
