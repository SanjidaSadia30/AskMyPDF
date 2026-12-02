from core.vector_store import _client, get_collection_name
from core.embeddings import embed_texts

TOP_K = 12


def retrieve_chunks(file_hash: str, question: str) -> list[dict]:
    """Retrieve the top relevant chunks using only the user's question."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    collection_name = get_collection_name(file_hash)
    collection = _client.get_collection(name=collection_name)

    cleaned_question = question.strip()
    query_embedding = embed_texts([cleaned_question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    for chunk_id, text, metadata, distance in zip(
        ids,
        documents,
        metadatas,
        distances,
    ):
        retrieved_chunks.append(
            {
                "id": chunk_id,
                "text": text,
                "page": metadata.get("page"),
                "distance": distance,
            }
        )

    return retrieved_chunks
