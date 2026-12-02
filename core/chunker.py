from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_pages(pages: list[dict]) -> list[dict]:
    """
    Split extracted PDF pages into overlapping text chunks.

    Each chunk keeps its original page number.

    Input:
        [{"page": 1, "text": "..."}, ...]

    Output:
        [{"id": "...", "text": "...", "metadata": {"page": 1}}, ...]
    """

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")

    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = []
    chunk_number = 0

    for page in pages:
        page_number = page["page"]
        page_text = page["text"].strip()

        if not page_text:
            continue

        page_chunks = splitter.split_text(page_text)

        for text in page_chunks:
            chunks.append(
                {
                    "id": f"chunk_{chunk_number}",
                    "text": text,
                    "metadata": {
                        "page": page_number,
                    },
                }
            )

            chunk_number += 1

    return chunks
