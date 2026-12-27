import time
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()
client = genai.Client()

EMBED_MODEL = "gemini-embedding-001"


def get_embeddings(texts: list[str], batch_size: int = 50) -> np.ndarray:
    """Convert text strings into a 2D NumPy array of embeddings with 429 retry handling."""
    all_vectors = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, i in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[i : i + batch_size]

        for attempt in range(5):
            try:
                response = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                )
                all_vectors.extend(emb.values for emb in response.embeddings)
                break
            except errors.APIError as e:
                if e.code == 429 and attempt < 4:
                    wait_seconds = 35 * (attempt + 1)
                    print(
                        f"Rate limit (429) on batch {batch_idx}/{total_batches}. "
                        f"Waiting {wait_seconds}s before retrying..."
                    )
                    time.sleep(wait_seconds)
                else:
                    raise

    return np.array(all_vectors, dtype=np.float32)

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def search_chunks(
    query: str, chunks: list[dict], chunk_vectors: np.ndarray, top_k: int = 3
) -> list[dict]:
    """Embed the query and return the top_k most similar chunks with scores."""
    query_vec = get_embeddings([query])[0]

    scored = []
    for chunk, vec in zip(chunks, chunk_vectors):
        score = cosine_similarity(query_vec, vec)
        scored.append({**chunk, "score": score})

    # Sort descending by similarity score and keep the top_k
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    pages = extract_pages("data/sample.pdf")
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)

    print(f"Embedding {len(chunks)} chunks...")
    chunk_texts = [c["text"] for c in chunks]
    vectors = get_embeddings(chunk_texts)
    print(f"Embeddings shape: {vectors.shape}\n")

    test_query = "How are aperiodic signals represented using complex exponentials?"
    results = search_chunks(test_query, chunks, vectors, top_k=3)

    print(f"Query: {test_query}\n")
    for rank, r in enumerate(results, start=1):
        print(f"#{rank} | Score: {r['score']:.4f} | Page {r['page']} (Chunk {r['chunk_id']})")
        print(r["text"][:250].replace("\n", " "))
        print("-" * 60)