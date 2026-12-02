import hashlib
import json

import chromadb

from config import (
    CHROMA_DB_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    VECTOR_CACHE_VERSION,
)

from core.embeddings import embed_texts

_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)


def _get_cache_version() -> str:
    """Create a stable version identifier for embedding compatibility."""

    version_data = {
        "cache_version": VECTOR_CACHE_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }

    serialized = json.dumps(
        version_data,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]


def get_collection_name(file_hash: str) -> str:
    """
    Return a collection name based on PDF content
    and embedding/chunking configuration.
    """

    if not file_hash or len(file_hash) < 32:
        raise ValueError("A valid PDF file hash is required.")

    cache_version = _get_cache_version()

    return f"pdf_{file_hash[:32]}_{cache_version}"


def store_chunks(file_hash: str, chunks: list[dict]) -> dict:
    """Store PDF chunks and reuse compatible cached embeddings."""

    if not chunks:
        raise ValueError("No chunks available to store.")

    collection_name = get_collection_name(file_hash)

    collection = _client.get_or_create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "cache_version": VECTOR_CACHE_VERSION,
            "embedding_model": EMBEDDING_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        },
    )

    # Reuse embeddings only from the matching versioned collection.
    existing_count = collection.count()

    if existing_count > 0:
        return {
            "collection": collection,
            "cached": True,
            "chunk_count": existing_count,
        }

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)

    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding count does not match the number of chunks.")

    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[chunk["metadata"] for chunk in chunks],
    )

    return {
        "collection": collection,
        "cached": False,
        "chunk_count": collection.count(),
    }
