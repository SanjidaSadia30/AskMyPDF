import os

from dotenv import load_dotenv
from google import genai

from config import EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE

load_dotenv()


def get_embedding_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from .env")

    return genai.Client(api_key=api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate one embedding vector per text using Gemini."""

    if not texts:
        return []

    client = get_embedding_client()
    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
        )

        returned_embeddings = response.embeddings or []

        batch_embeddings = [embedding.values for embedding in returned_embeddings]

        if len(batch_embeddings) != len(batch):
            raise RuntimeError(
                f"Embedding count mismatch: sent {len(batch)} texts, "
                f"received {len(batch_embeddings)} embeddings. "
                f"Model: {EMBEDDING_MODEL}"
            )

        if any(not vector for vector in batch_embeddings):
            raise RuntimeError("Gemini returned an empty embedding vector.")

        all_embeddings.extend(batch_embeddings)

    if len(all_embeddings) != len(texts):
        raise RuntimeError("Final embedding count does not match input text count.")

    return all_embeddings
