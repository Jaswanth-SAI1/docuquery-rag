from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.ingest import ingest_directory
from src.retrieve import get_embeddings

COLLECTION_NAME = "docuquery_chunks"
DB_PATH = "qdrant_db"


class VectorStore:
    def __init__(self, path: str = DB_PATH, collection_name: str = COLLECTION_NAME):
        self.client = QdrantClient(path=path)
        self.collection_name = collection_name

    def index_chunks(self, chunks: list[dict], recreate: bool = False) -> None:
        """Embed chunks and upsert them into Qdrant."""
        if recreate and self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        if self.client.collection_exists(self.collection_name):
            count = self.client.count(self.collection_name).count
            print(f"Collection '{self.collection_name}' already exists with {count} chunks.")
            return

        print(f"Embedding {len(chunks)} chunks for Qdrant...")
        vectors = get_embeddings([c["text"] for c in chunks])
        vector_size = vectors.shape[1]

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

        points = [
            PointStruct(
                id=chunk["chunk_id"],
                vector=vec.tolist(),
                payload={
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                },
            )
            for chunk, vec in zip(chunks, vectors)
        ]

        self.client.upsert(collection_name=self.collection_name, points=points)
        print(f"Indexed {len(points)} chunks into Qdrant ({DB_PATH}/).")

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Run dense vector search in Qdrant and return standardized chunk dicts."""
        query_vec = get_embeddings([query])[0].tolist()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
        )

        return [
            {
                "chunk_id": hit.id,
                "source": hit.payload["source"],
                "page": hit.payload["page"],
                "text": hit.payload["text"],
                "score": hit.score,
            }
            for hit in response.points
        ]


if __name__ == "__main__":
    chunks = ingest_directory("data")
    store = VectorStore()
    store.index_chunks(chunks, recreate=True)

    query = "What is the Duality property?"
    results = store.search(query, top_k=3)

    print(f"\nQdrant Search Results for: {query}\n")
    for rank, r in enumerate(results, start=1):
        print(f"#{rank} | Score: {r['score']:.4f} | [{r['source']}, Page {r['page']}]")
        print(r["text"][:200].replace("\n", " "))
        print("-" * 60)

    store.client.close()