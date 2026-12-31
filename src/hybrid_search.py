import re
from rank_bm25 import BM25Okapi

from src.vector_store import VectorStore


def tokenize(text: str) -> list[str]:
    """Lowercase and extract alphanumeric word tokens for BM25."""
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.chunks = self._load_all_chunks()
        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _load_all_chunks(self) -> list[dict]:
        """Fetch all indexed chunks from Qdrant (without vectors) to build the BM25 index."""
        all_chunks = []
        offset = None

        while True:
            points, offset = self.vector_store.client.scroll(
                collection_name=self.vector_store.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                all_chunks.append({
                    "chunk_id": p.id,
                    "source": p.payload["source"],
                    "page": p.payload["page"],
                    "text": p.payload["text"],
                })
            if offset is None:
                break

        return all_chunks

    def bm25_search(self, query: str, top_k: int = 15) -> list[dict]:
        """Return the top_k chunks ranked by BM25 exact keyword relevance."""
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # Pair each chunk with its BM25 score and drop zero-match chunks
        scored = [
            {**chunk, "bm25_score": float(score)}
            for chunk, score in zip(self.chunks, scores)
            if score > 0
        ]
        scored.sort(key=lambda item: item["bm25_score"], reverse=True)
        return scored[:top_k]

    def search(
        self, query: str, top_k: int = 5, candidate_k: int = 15, rrf_k: int = 60
    ) -> list[dict]:
        """Run Dense + BM25 search in parallel and merge results using RRF."""
        dense_results = self.vector_store.search(query, top_k=candidate_k)
        bm25_results = self.bm25_search(query, top_k=candidate_k)

        rrf_scores: dict[int, float] = {}
        chunk_map: dict[int, dict] = {}

        for rank, item in enumerate(dense_results, start=1):
            cid = item["chunk_id"]
            chunk_map[cid] = item
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, item in enumerate(bm25_results, start=1):
            cid = item["chunk_id"]
            chunk_map.setdefault(cid, item)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        fused = []
        for cid, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
            chunk = chunk_map[cid]
            fused.append({
                "chunk_id": cid,
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
                "rrf_score": score,
            })

        return fused[:top_k]


if __name__ == "__main__":
    store = VectorStore()
    retriever = HybridRetriever(store)
    print(f"BM25 index built over {len(retriever.chunks)} chunks.\n")

    test_queries = [
        "what is the transform that has summation in its formula",
        "explain the z transform region of convergence",
    ]

    for query in test_queries:
        print(f"=== Query: {query} ===")
        results = retriever.search(query, top_k=5)
        for rank, r in enumerate(results, start=1):
            print(f"#{rank} | RRF: {r['rrf_score']:.4f} | [{r['source']}, Page {r['page']}]")
            print(r["text"][:160].replace("\n", " "))
        print("-" * 60 + "\n")

    store.client.close()