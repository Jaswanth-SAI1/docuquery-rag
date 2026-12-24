import re
import pymupdf


def clean_text(text: str) -> str:
    """Normalize messy slide whitespace while preserving line breaks."""
    # Replace multiple spaces or tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Remove spaces at the start/end of each line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)
    # Collapse 3 or more blank lines into at most 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(pdf_path: str) -> list[dict]:
    """Read a PDF and return a list of dicts with page number and cleaned text."""
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            raw_text = page.get_text(sort=True)
            cleaned = clean_text(raw_text)
            if cleaned:
                pages.append({"page": page_num, "text": cleaned})
    return pages


def chunk_pages(
    pages: list[dict], chunk_size: int = 500, overlap: int = 100
) -> list[dict]:
    """Split pages into overlapping chunks snapped to clean word boundaries."""
    chunks = []
    chunk_id = 0

    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)

            # Snap end backward to the nearest space or newline so words aren't split
            if end < text_len:
                split_pos = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
                if split_pos > start:
                    end = split_pos

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "page": page_num,
                        "text": chunk_text,
                    }
                )
                chunk_id += 1

            if end >= text_len:
                break

            # Step back by overlap, then snap forward to the next whole word
            next_start = max(end - overlap, start + 1)
            if next_start < end:
                space_pos = text.find(" ", next_start, end)
                if space_pos != -1:
                    next_start = space_pos + 1
            start = next_start

    return chunks


if __name__ == "__main__":
    pdf_file = "data/sample.pdf"
    extracted = extract_pages(pdf_file)
    chunks = chunk_pages(extracted, chunk_size=500, overlap=100)

    print(f"Extracted {len(extracted)} non-empty pages.")
    print(f"Created {len(chunks)} chunks.\n")

    # Find and print the first page that split into 2+ chunks so we can verify overlap
    for i in range(len(chunks) - 1):
        if chunks[i]["page"] == chunks[i + 1]["page"]:
            print(f"=== Overlap Check on Page {chunks[i]['page']} ===")
            print(f"--- Chunk {chunks[i]['chunk_id']} ---")
            print(chunks[i]["text"])
            print(f"\n--- Chunk {chunks[i + 1]['chunk_id']} ---")
            print(chunks[i + 1]["text"])
            break