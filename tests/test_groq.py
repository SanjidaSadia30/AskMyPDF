import unittest
from unittest.mock import patch, MagicMock

from llm.groq import generate_response, extract_response_content


class TestGroq(unittest.TestCase):

    @patch("llm.groq.get_groq_client")
    def test_generate_response_success(self, mock_get_client):
        mock_client = MagicMock()
        response = mock_client.chat.completions.create.return_value

        response.choices[0].message.content = "This is a test response."
        response.choices[0].finish_reason = "stop"

        mock_get_client.return_value = mock_client

        result = generate_response("Test prompt")

        self.assertEqual(result, "This is a test response.")
        mock_client.chat.completions.create.assert_called_once()

    def test_empty_prompt(self):
        with self.assertRaises(ValueError):
            generate_response("")

    def test_whitespace_prompt(self):
        with self.assertRaises(ValueError):
            generate_response("   ")

    def test_empty_choices(self):
        response = MagicMock()
        response.choices = []

        with self.assertRaises(RuntimeError):
            extract_response_content(response)

    def test_empty_content(self):
        response = MagicMock()
        response.choices[0].message.content = ""
        response.choices[0].finish_reason = "stop"

        with self.assertRaises(RuntimeError):
            extract_response_content(response)

    def test_length_finish_reason_is_rejected_even_with_content(self):
        response = MagicMock()
        response.choices[0].message.content = '{"claims": []'
        response.choices[0].finish_reason = "length"

        with self.assertRaises(RuntimeError):
            extract_response_content(response)

    @patch("llm.groq.get_groq_client")
    def test_retries_when_response_is_truncated(self, mock_get_client):
        mock_client = MagicMock()

        truncated_response = MagicMock()
        truncated_response.choices[0].message.content = '{"claims":'
        truncated_response.choices[0].finish_reason = "length"

        successful_response = MagicMock()
        successful_response.choices[0].message.content = "Complete response"
        successful_response.choices[0].finish_reason = "stop"

        mock_client.chat.completions.create.side_effect = [
            truncated_response,
            successful_response,
        ]

        mock_get_client.return_value = mock_client

        result = generate_response("Test prompt")

        self.assertEqual(result, "Complete response")
        self.assertEqual(
            mock_client.chat.completions.create.call_count,
            2,
        )


if __name__ == "__main__":
    unittest.main()
