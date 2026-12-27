import re
from pathlib import Path
import pymupdf


def clean_text(text: str) -> str:
    """Normalize messy slide whitespace while preserving line breaks."""
    text = re.sub(r"[ \t]+", " ", text)
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: str | Path) -> list[dict]:
    """Read a PDF and return a list of dicts with source filename, page number, and text."""
    path = Path(pdf_path)
    pages = []
    with pymupdf.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            cleaned = clean_text(page.get_text(sort=True))
            if cleaned:
                pages.append({
                    "source": path.name,
                    "page": page_num,
                    "text": cleaned,
                })
    return pages


def chunk_pages(
    pages: list[dict], chunk_size: int = 500, overlap: int = 100, start_id: int = 0
) -> list[dict]:
    """Split pages into overlapping chunks snapped to clean word boundaries."""
    chunks = []
    chunk_id = start_id

    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]
        source = page_data["source"]
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)

            if end < text_len:
                split_pos = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
                if split_pos > start:
                    end = split_pos

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "chunk_id": chunk_id,
                    "source": source,
                    "page": page_num,
                    "text": chunk_text,
                })
                chunk_id += 1

            if end >= text_len:
                break

            next_start = max(end - overlap, start + 1)
            if next_start < end:
                space_pos = text.find(" ", next_start, end)
                if space_pos != -1:
                    next_start = space_pos + 1
            start = next_start

    return chunks


def ingest_directory(
    data_dir: str | Path = "data", chunk_size: int = 500, overlap: int = 100
) -> list[dict]:
    """Extract and chunk every PDF inside data_dir with globally unique chunk IDs."""
    pdf_files = sorted(Path(data_dir).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{data_dir}/'.")

    all_chunks = []
    for pdf_path in pdf_files:
        pages = extract_pages(pdf_path)
        file_chunks = chunk_pages(
            pages, chunk_size=chunk_size, overlap=overlap, start_id=len(all_chunks)
        )
        all_chunks.extend(file_chunks)
        print(f"Ingested {pdf_path.name}: {len(pages)} pages -> {len(file_chunks)} chunks")

    return all_chunks