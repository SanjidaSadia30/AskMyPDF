import unittest

from core.chunker import chunk_pages


class TestChunker(unittest.TestCase):

    def test_chunks_are_created(self):
        pages = [{"page": 1, "text": "word " * 1000}]

        result = chunk_pages(pages)

        self.assertGreater(len(result), 1)

    def test_page_metadata_is_preserved(self):
        pages = [{"page": 3, "text": "This is page three. " * 100}]

        result = chunk_pages(pages)

        self.assertTrue(result)

        for chunk in result:
            self.assertEqual(chunk["metadata"]["page"], 3)

    def test_empty_pages_are_skipped(self):
        pages = [
            {"page": 1, "text": ""},
            {"page": 2, "text": "   "},
        ]

        result = chunk_pages(pages)

        self.assertEqual(result, [])

    def test_chunk_ids_are_unique(self):
        pages = [
            {"page": 1, "text": "word " * 1000},
            {"page": 2, "text": "another word " * 1000},
        ]

        result = chunk_pages(pages)

        ids = [chunk["id"] for chunk in result]

        self.assertEqual(len(ids), len(set(ids)))

    def test_chunk_structure(self):
        pages = [{"page": 1, "text": "Test document content " * 100}]

        result = chunk_pages(pages)

        self.assertIn("id", result[0])
        self.assertIn("text", result[0])
        self.assertIn("metadata", result[0])
        self.assertIn("page", result[0]["metadata"])


if __name__ == "__main__":
    unittest.main()
