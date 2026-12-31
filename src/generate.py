from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client()

GEN_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """You are a strict document question-answering assistant.
Rules:
1. Answer the user's question using ONLY the provided context passages.
2. Cite the document name and page number in square brackets after each fact, e.g., [sample.pdf, Page 3].
3. If the provided context does not contain enough information to answer the question, reply exactly: "I cannot find this in the document."
4. Do not use outside knowledge or make assumptions beyond the context."""


def format_context(retrieved_chunks: list[dict]) -> str:
    """Format retrieved chunks with source filename and page labels."""
    blocks = []
    for c in retrieved_chunks:
        source = c.get("source", "document")
        blocks.append(f"[{source}, Page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(query: str, retrieved_chunks: list[dict]) -> str:
    """Send the query and retrieved context to Gemini and return a grounded answer."""
    if not retrieved_chunks:
        return "I cannot find this in the document."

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