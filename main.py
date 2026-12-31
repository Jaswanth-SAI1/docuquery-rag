import sys

from src.ingest import ingest_directory
from src.vector_store import VectorStore
from src.hybrid_search import HybridRetriever
from src.rerank import Reranker
from src.generate import generate_answer


def main() -> None:
    rebuild = "--rebuild" in sys.argv
    store = VectorStore()

    # Build Qdrant index if it doesn't exist yet or if --rebuild is passed
    if rebuild or not store.client.collection_exists(store.collection_name):
        chunks = ingest_directory("data")
        store.index_chunks(chunks, recreate=rebuild)

    retriever = HybridRetriever(store)
    reranker = Reranker()

    print(f"\nReady! Loaded {len(retriever.chunks)} chunks from Qdrant (Hybrid + Reranker).")
    print("Type 'exit' to quit.\n")

    try:
        while True:
            query = input("Ask a question: ").strip()
            if not query:
                continue
            if query.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break

            # Stage 1: Hybrid Search (wide recall pool of 15)
            candidates = retriever.search(query, top_k=15, candidate_k=15)
            # Stage 2: Cross-Encoder Reranking (precision top 6)
            top_chunks = reranker.rerank(query, candidates, top_k=6, min_score=-6.0)
            # Stage 3: Grounded Generation
            answer = generate_answer(query, top_chunks)

            print("\nAnswer:")
            print(answer)
            sources_used = [
                f"{c['source']} p.{c['page']} ({c['rerank_score']:+.2f})"
                for c in top_chunks
            ]
            print(f"\n[Retrieved: {', '.join(sources_used) if sources_used else 'None'}]")
            print("-" * 60 + "\n")
    finally:
        store.client.close()


if __name__ == "__main__":
    main()