import unittest
from unittest.mock import patch, MagicMock

from core.retriever import retrieve_chunks, TOP_K


class TestRetriever(unittest.TestCase):

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            retrieve_chunks("test_hash", "")

    @patch("core.retriever.get_collection_name")
    @patch("core.retriever.embed_texts")
    @patch("core.retriever._client")
    def test_retrieves_top_chunks(
        self,
        mock_client,
        mock_embed,
        mock_collection_name,
    ):
        mock_collection_name.return_value = "test_collection"
        mock_embed.return_value = [[0.1, 0.2, 0.3]]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [[f"chunk_{i}" for i in range(TOP_K)]],
            "documents": [[f"Text {i}" for i in range(TOP_K)]],
            "metadatas": [[{"page": i + 1} for i in range(TOP_K)]],
            "distances": [[0.1 + i * 0.01 for i in range(TOP_K)]],
        }

        mock_client.get_collection.return_value = mock_collection

        result = retrieve_chunks("test_hash", "Test question")

        self.assertEqual(len(result), TOP_K)
        self.assertEqual(result[0]["id"], "chunk_0")
        self.assertEqual(result[0]["text"], "Text 0")
        self.assertEqual(result[0]["page"], 1)

        mock_collection_name.assert_called_once_with("test_hash")
        mock_embed.assert_called_once_with(["Test question"])
        mock_collection.query.assert_called_once()

        self.assertEqual(
            mock_collection.query.call_args.kwargs["n_results"],
            TOP_K,
        )

    @patch("core.retriever.get_collection_name")
    @patch("core.retriever.embed_texts")
    @patch("core.retriever._client")
    def test_retrieved_chunk_structure(
        self,
        mock_client,
        mock_embed,
        mock_collection_name,
    ):
        mock_collection_name.return_value = "test_collection"
        mock_embed.return_value = [[0.5, 0.6, 0.7]]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["chunk_5"]],
            "documents": [["Retrieved text"]],
            "metadatas": [[{"page": 4}]],
            "distances": [[0.25]],
        }

        mock_client.get_collection.return_value = mock_collection

        result = retrieve_chunks("test_hash", "Question")

        self.assertEqual(
            result[0],
            {
                "id": "chunk_5",
                "text": "Retrieved text",
                "page": 4,
                "distance": 0.25,
            },
        )

        mock_collection_name.assert_called_once_with("test_hash")
        mock_embed.assert_called_once_with(["Question"])

    @patch("core.retriever.get_collection_name")
    @patch("core.retriever.embed_texts")
    @patch("core.retriever._client")
    def test_broad_question_uses_only_one_query(
        self,
        mock_client,
        mock_embed,
        mock_collection_name,
    ):
        mock_collection_name.return_value = "test_collection"
        mock_embed.return_value = [[0.1, 0.2, 0.3]]

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["chunk_1", "chunk_2"]],
            "documents": [["Text 1", "Text 2"]],
            "metadatas": [[{"page": 1}, {"page": 2}]],
            "distances": [[0.1, 0.2]],
        }

        mock_client.get_collection.return_value = mock_collection

        result = retrieve_chunks(
            "test_hash",
            "ki ki information ase?",
        )

        self.assertEqual(len(result), 2)
        mock_collection_name.assert_called_once_with("test_hash")
        mock_embed.assert_called_once_with(["ki ki information ase?"])
        mock_collection.query.assert_called_once()


if __name__ == "__main__":
    unittest.main()
