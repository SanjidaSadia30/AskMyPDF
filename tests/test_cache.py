import unittest
from unittest.mock import patch

from core.vector_store import store_chunks, get_collection_name, _client


class TestEmbeddingCache(unittest.TestCase):

    def test_same_pdf_reuses_embeddings(self):
        file_hash = "a" * 64
        collection_name = get_collection_name(file_hash)

        chunks = [
            {
                "id": "chunk_0",
                "text": "First test chunk",
                "metadata": {"page": 1},
            },
            {
                "id": "chunk_1",
                "text": "Second test chunk",
                "metadata": {"page": 1},
            },
        ]

        # Remove any previous collection from this test
        try:
            _client.delete_collection(collection_name)
        except Exception:
            pass

        fake_embeddings = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]

        try:
            with patch(
                "core.vector_store.embed_texts",
                return_value=fake_embeddings,
            ) as mock_embed:

                first_result = store_chunks(file_hash, chunks)
                second_result = store_chunks(file_hash, chunks)

                self.assertFalse(first_result["cached"])
                self.assertTrue(second_result["cached"])

                # Embedding API should be called only once
                mock_embed.assert_called_once()

                self.assertEqual(first_result["chunk_count"], 2)
                self.assertEqual(second_result["chunk_count"], 2)

        finally:
            _client.delete_collection(collection_name)


if __name__ == "__main__":
    unittest.main()
