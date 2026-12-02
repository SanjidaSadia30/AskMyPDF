import unittest
from unittest.mock import patch, MagicMock

from llm.gemini import generate_response


class TestGemini(unittest.TestCase):

    @patch("llm.gemini.get_gemini_client")
    def test_generate_response_success(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value.text = (
            "This is a test response."
        )
        mock_get_client.return_value = mock_client

        result = generate_response("Test prompt")

        self.assertEqual(result, "This is a test response.")
        mock_client.models.generate_content.assert_called_once()

    def test_empty_prompt(self):
        with self.assertRaises(ValueError):
            generate_response("")

    @patch("llm.gemini.get_gemini_client")
    def test_empty_response(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value.text = ""
        mock_get_client.return_value = mock_client

        with self.assertRaises(RuntimeError):
            generate_response("Test prompt")


if __name__ == "__main__":
    unittest.main()
