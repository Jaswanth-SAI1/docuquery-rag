from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.ingest import extract_pages, chunk_pages
from src.retrieve import get_embeddings, search_chunks

load_dotenv()
client = genai.Client()

GEN_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """You are a strict document question-answering assistant.
Rules:
1. Answer the user's question using ONLY the provided context passages.
2. Cite the page number in square brackets after each fact, e.g., [Page 3].
3. If the provided context does not contain enough information to answer the question, reply exactly: "I cannot find this in the document."
4. Do not use outside knowledge or make assumptions beyond the context."""


def format_context(retrieved_chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context block with page labels."""
    blocks = []
    for c in retrieved_chunks:
        blocks.append(f"[Page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(query: str, retrieved_chunks: list[dict]) -> str:
    """Send the query and retrieved context to Gemini and return a grounded answer."""
    context = format_context(retrieved_chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
        ),
    )
    return response.text


if __name__ == "__main__":
    pages = extract_pages("data/sample.pdf")
    chunks = chunk_pages(pages, chunk_size=500, overlap=100)
    vectors = get_embeddings([c["text"] for c in chunks])

    # Test 1: Question that IS in the PDF
    q1 = "How are aperiodic signals represented using complex exponentials?"
    top_chunks_1 = search_chunks(q1, chunks, vectors, top_k=3)
    print(f"Q1: {q1}")
    print("A1:", generate_answer(q1, top_chunks_1))
    print("=" * 60)

    # Test 2: Question NOT in the PDF (tests hallucination control)
    q2 = "What is the boiling point of liquid nitrogen?"
    top_chunks_2 = search_chunks(q2, chunks, vectors, top_k=3)
    print(f"Q2: {q2}")
    print("A2:", generate_answer(q2, top_chunks_2))