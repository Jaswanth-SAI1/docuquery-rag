import json
import sys
from pathlib import Path
import numpy as np

from src.ingest import extract_pages, chunk_pages
from src.retrieve import get_embeddings, search_chunks
from src.generate import generate_answer

PDF_PATH = Path("data/sample.pdf")
CACHE_DIR = Path("cache")
CHUNKS_FILE = CACHE_DIR / "chunks.json"
VECTORS_FILE = CACHE_DIR / "embeddings.npy"


def load_or_build_index(pdf_path: Path, rebuild: bool = False) -> tuple[list[dict], np.ndarray]:
    """Load cached chunks and embeddings if available; otherwise build and save them."""
    if not rebuild and CHUNKS_FILE.exists() and VECTORS_FILE.exists():
        print("Loading cached index from disk...")
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        vectors = np.load(VECTORS_FILE)
        return chunks, vectors

    print(f"Building index for {pdf_path}...")
    pages = extract_pages(str(pdf_path))
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)
    vectors = get_embeddings([c["text"] for c in chunks])

    CACHE_DIR.mkdir(exist_ok=True)
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(VECTORS_FILE, vectors)
    print(f"Cached {len(chunks)} chunks to {CACHE_DIR}/")
    return chunks, vectors


def main() -> None:
    rebuild = "--rebuild" in sys.argv
    chunks, vectors = load_or_build_index(PDF_PATH, rebuild=rebuild)
    print(f"\nReady! Loaded {len(chunks)} chunks. Type 'exit' to quit.\n")

    while True:
        query = input("Ask a question: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        top_chunks = search_chunks(query, chunks, vectors, top_k=3)
        answer = generate_answer(query, top_chunks)

        print("\nAnswer:")
        print(answer)
        pages_used = [f"Page {c['page']} ({c['score']:.2f})" for c in top_chunks]
        print(f"\n[Retrieved: {', '.join(pages_used)}]")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()