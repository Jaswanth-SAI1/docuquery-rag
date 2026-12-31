from sentence_transformers import CrossEncoder

from src.vector_store import VectorStore
from src.hybrid_search import HybridRetriever

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Reranker:
    def __init__(self, model_name: str = RERANK_MODEL):
        # First run downloads the ~80MB model weights from Hugging Face and caches them locally
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5,
        min_score: float = -6.0    ) -> list[dict]:
        """Score (query, chunk) pairs jointly, filter irrelevant chunks, and return top_k."""
        if not candidates:
            return []

        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)

        reranked = []
        for chunk, score in zip(candidates, scores):
            score_val = float(score)
            if score_val >= min_score:
                reranked.append({**chunk, "rerank_score": score_val})

        reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
        return reranked[:top_k]


if __name__ == "__main__":
    store = VectorStore()
    retriever = HybridRetriever(store)
    reranker = Reranker()

    test_queries = [
        "list all properties of the fourier transform covered in these slides",
        "who is laplace",
    ]

    for query in test_queries:
        print(f"=== Query: {query} ===")
        candidates = retriever.search(query, top_k=15, candidate_k=15)
        results = reranker.rerank(query, candidates, top_k=6, min_score=-6.0)

        if not results:
            print("No chunks passed the relevance threshold (short-circuit before LLM!).")
        else:
            for rank, r in enumerate(results, start=1):
                print(
                    f"#{rank} | Rerank: {r['rerank_score']:+.2f} | "
                    f"[{r['source']}, Page {r['page']}]"
                )
                print(r["text"][:140].replace("\n", " "))
        print("-" * 60 + "\n")

    store.client.close()