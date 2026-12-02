import json
import unittest
from unittest.mock import patch

from core.qa import (
    generate_with_fallback,
    build_qa_prompt,
    parse_qa_response,
    normalize_quote,
    verify_quote,
    find_quote_page,
    generate_qa_response,
    verify_claims_semantically,
    build_semantic_verification_prompt,
    QAResponse,
)


class TestQAFallback(unittest.TestCase):

    @patch("core.qa.groq_generate")
    @patch("core.qa.gemini_generate")
    def test_gemini_success(self, mock_gemini, mock_groq):
        mock_gemini.return_value = "Gemini answer"

        result = generate_with_fallback("Test question")

        self.assertEqual(result["answer"], "Gemini answer")
        self.assertEqual(result["provider"], "gemini")
        mock_gemini.assert_called_once()
        mock_groq.assert_not_called()

    @patch("core.qa.groq_generate")
    @patch("core.qa.gemini_generate")
    def test_groq_fallback(self, mock_gemini, mock_groq):
        mock_gemini.side_effect = Exception("Gemini failed")
        mock_groq.return_value = "Groq answer"

        result = generate_with_fallback("Test question")

        self.assertEqual(result["answer"], "Groq answer")
        self.assertEqual(result["provider"], "groq")

    @patch("core.qa.groq_generate")
    @patch("core.qa.gemini_generate")
    def test_both_providers_fail(self, mock_gemini, mock_groq):
        mock_gemini.side_effect = Exception("Gemini failed")
        mock_groq.side_effect = Exception("Groq failed")

        with self.assertRaises(RuntimeError):
            generate_with_fallback("Test question")

    def test_empty_prompt(self):
        with self.assertRaises(ValueError):
            generate_with_fallback("")


class TestBuildQAPrompt(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "id": "chunk_0",
                "text": "Python is a programming language.",
                "page": 1,
                "distance": 0.1,
            },
            {
                "id": "chunk_1",
                "text": "Python supports multiple programming paradigms.",
                "page": 2,
                "distance": 0.2,
            },
        ]

    def test_prompt_contains_question(self):
        prompt = build_qa_prompt("What is Python?", self.chunks)
        self.assertIn("What is Python?", prompt)

    def test_prompt_contains_context(self):
        prompt = build_qa_prompt("What is Python?", self.chunks)

        self.assertIn("Python is a programming language.", prompt)
        self.assertIn(
            "Python supports multiple programming paradigms.",
            prompt,
        )

    def test_prompt_contains_page_numbers(self):
        prompt = build_qa_prompt("What is Python?", self.chunks)

        self.assertIn("[Page 1]", prompt)
        self.assertIn("[Page 2]", prompt)

    def test_prompt_requires_separate_claim_evidence(self):
        prompt = build_qa_prompt("What is Python?", self.chunks)

        self.assertIn("separate factual claims", prompt)
        self.assertIn("own exact supporting quote", prompt)
        self.assertIn("not_in_document", prompt)

    def test_conversation_context_is_included(self):
        prompt = build_qa_prompt(
            "When was it created?",
            self.chunks,
            conversation_context="Tell me about Python.",
        )

        self.assertIn("Tell me about Python.", prompt)
        self.assertIn("When was it created?", prompt)

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            build_qa_prompt("", self.chunks)

    def test_empty_chunks(self):
        with self.assertRaises(ValueError):
            build_qa_prompt("What is Python?", [])


class TestParseQAResponse(unittest.TestCase):

    def setUp(self):
        self.valid_response = {
            "claims": [
                {
                    "claim": "Python is a programming language.",
                    "quote": "Python is a programming language.",
                }
            ],
            "not_in_document": False,
        }

    def test_valid_json_parsing(self):
        result = parse_qa_response(json.dumps(self.valid_response))

        self.assertIsInstance(result, QAResponse)
        self.assertEqual(len(result.claims), 1)
        self.assertEqual(
            result.claims[0].claim,
            "Python is a programming language.",
        )

    def test_markdown_json_parsing(self):
        response = "```json\n" + json.dumps(self.valid_response) + "\n```"

        result = parse_qa_response(response)
        self.assertEqual(len(result.claims), 1)

    def test_invalid_json(self):
        with self.assertRaises(ValueError):
            parse_qa_response("This is not JSON")

    def test_empty_response(self):
        with self.assertRaises(ValueError):
            parse_qa_response("")

    def test_page_field_is_not_required(self):
        result = parse_qa_response(json.dumps(self.valid_response))

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(
            result.claims[0].quote,
            "Python is a programming language.",
        )

    def test_invalid_page_field_does_not_break_parsing(self):
        response = {
            "claims": [
                {
                    "claim": "Python is a programming language.",
                    "quote": "Python is a programming language.",
                    "page": "Page 3",
                }
            ],
            "not_in_document": False,
        }

        result = parse_qa_response(json.dumps(response))
        self.assertEqual(len(result.claims), 1)


class TestQuoteVerification(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "id": "chunk_0",
                "text": "Python is a programming language. It is widely used.",
                "page": 1,
                "distance": 0.1,
            },
            {
                "id": "chunk_1",
                "text": "Python supports multiple programming paradigms.",
                "page": 2,
                "distance": 0.2,
            },
        ]

    def test_normalize_quote(self):
        result = normalize_quote('  "Python   is a programming language."  ')
        self.assertEqual(result, "pythonisaprogramminglanguage.")

    def test_unicode_normalization(self):
        composed = "café"
        decomposed = "cafe\u0301"

        self.assertEqual(
            normalize_quote(composed),
            normalize_quote(decomposed),
        )

    def test_zero_width_characters_are_removed(self):
        normal = "বাংলাদেশ"
        with_invisible_chars = "বাংলা\u200cদে\u200dশ"

        self.assertEqual(
            normalize_quote(normal),
            normalize_quote(with_invisible_chars),
        )

    def test_verify_valid_quote(self):
        self.assertTrue(
            verify_quote(
                "Python is a programming language.",
                self.chunks,
            )
        )

    def test_verify_normalized_quote(self):
        self.assertTrue(
            verify_quote(
                "“Python   is a programming language.”",
                self.chunks,
            )
        )

    def test_verify_invalid_quote(self):
        self.assertFalse(
            verify_quote(
                "Python was created in 1990.",
                self.chunks,
            )
        )

    def test_verify_empty_quote(self):
        self.assertFalse(verify_quote("", self.chunks))

    def test_find_quote_page(self):
        page = find_quote_page(
            "Python supports multiple programming paradigms.",
            self.chunks,
        )

        self.assertEqual(page, 2)


class TestSemanticVerification(unittest.TestCase):

    def setUp(self):
        self.candidates = [
            {
                "claim": "Python is a programming language.",
                "quote": "Python is a programming language.",
                "page": 1,
                "source_context": (
                    "Python is a programming language. It is widely used."
                ),
            },
            {
                "claim": "Python was created in 1990.",
                "quote": "Python is a programming language.",
                "page": 1,
                "source_context": (
                    "Python is a programming language. It is widely used."
                ),
            },
        ]

    def test_semantic_prompt_contains_claim_and_quote(self):
        prompt = build_semantic_verification_prompt(self.candidates)

        self.assertIn(
            "Python is a programming language.",
            prompt,
        )
        self.assertIn(
            "Python was created in 1990.",
            prompt,
        )
        self.assertIn("supported", prompt)

    def test_empty_candidates(self):
        with self.assertRaises(ValueError):
            build_semantic_verification_prompt([])

    @patch("core.qa._generate_and_parse_with_fallback")
    def test_supported_claim_is_accepted(self, mock_generate):
        mock_generate.return_value = (
            {
                "results": [
                    {"index": 0, "supported": True},
                    {"index": 1, "supported": False},
                ]
            },
            "gemini",
        )

        result = verify_claims_semantically(self.candidates)

        self.assertEqual(result, {0})

    @patch("core.qa._generate_and_parse_with_fallback")
    def test_missing_verification_index_keeps_supported_claim(
        self,
        mock_generate,
    ):
        mock_generate.return_value = (
            {
                "results": [
                    {"index": 0, "supported": True},
                ]
            },
            "gemini",
        )

        result = verify_claims_semantically(self.candidates)

        self.assertEqual(result, {0})

    @patch("core.qa._generate_and_parse_with_fallback")
    def test_all_unsupported_claims_are_rejected(self, mock_generate):
        mock_generate.return_value = (
            {
                "results": [
                    {"index": 0, "supported": False},
                    {"index": 1, "supported": False},
                ]
            },
            "gemini",
        )

        result = verify_claims_semantically(self.candidates)

        self.assertEqual(result, set())

    @patch("core.qa._generate_and_parse_with_fallback")
    def test_invalid_index_does_not_accept_claims(self, mock_generate):
        mock_generate.return_value = (
            {
                "results": [
                    {"index": 0, "supported": True},
                    {"index": 5, "supported": True},
                ]
            },
            "gemini",
        )

        result = verify_claims_semantically(self.candidates)

        self.assertEqual(result, set())

    @patch("core.qa._generate_and_parse_with_fallback")
    def test_duplicate_index_does_not_accept_claims(self, mock_generate):
        mock_generate.return_value = (
            {
                "results": [
                    {"index": 0, "supported": True},
                    {"index": 0, "supported": False},
                ]
            },
            "gemini",
        )

        result = verify_claims_semantically(self.candidates)

        self.assertEqual(result, set())


class TestGenerateQAResponse(unittest.TestCase):

    def setUp(self):
        self.chunks = [
            {
                "id": "chunk_0",
                "text": "Python is a programming language. It is widely used.",
                "page": 1,
                "distance": 0.1,
            },
            {
                "id": "chunk_1",
                "text": "Python supports multiple programming paradigms.",
                "page": 2,
                "distance": 0.2,
            },
        ]

        # generate_qa_response expects a QAResponse object,
        # not a plain dictionary.
        self.valid_response = QAResponse.model_validate(
            {
                "claims": [
                    {
                        "claim": "Python is a programming language.",
                        "quote": "Python is a programming language.",
                    },
                    {
                        "claim": "Python supports multiple programming paradigms.",
                        "quote": "Python supports multiple programming paradigms.",
                    },
                ],
                "not_in_document": False,
            }
        )

    @patch("core.qa.verify_claims_semantically")
    @patch("core.qa._generate_and_parse_with_fallback")
    def test_all_valid_claims_are_returned(
        self,
        mock_generate,
        mock_semantic,
    ):
        mock_generate.return_value = (
            self.valid_response,
            "gemini",
        )
        mock_semantic.return_value = {0, 1}

        result = generate_qa_response(
            "What is Python?",
            self.chunks,
        )

        self.assertEqual(len(result["evidence"]), 2)
        self.assertTrue(all(item["verified"] for item in result["evidence"]))
        self.assertIn(
            "Python is a programming language.",
            result["answer"],
        )
        self.assertEqual(result["provider"], "gemini")

    @patch("core.qa.verify_claims_semantically")
    @patch("core.qa._generate_and_parse_with_fallback")
    def test_unsupported_claim_is_removed(
        self,
        mock_generate,
        mock_semantic,
    ):
        mock_generate.return_value = (
            self.valid_response,
            "gemini",
        )
        mock_semantic.return_value = {0}

        result = generate_qa_response(
            "What is Python?",
            self.chunks,
        )

        self.assertEqual(len(result["evidence"]), 1)
        self.assertIn(
            "Python is a programming language.",
            result["answer"],
        )
        self.assertNotIn(
            "Python supports multiple programming paradigms.",
            result["answer"],
        )

    @patch("core.qa.verify_claims_semantically")
    @patch("core.qa._generate_and_parse_with_fallback")
    def test_semantic_verification_failure_returns_no_claims(
        self,
        mock_generate,
        mock_semantic,
    ):
        mock_generate.return_value = (
            self.valid_response,
            "gemini",
        )
        mock_semantic.side_effect = RuntimeError("Semantic verification failed")

        result = generate_qa_response(
            "What is Python?",
            self.chunks,
        )

        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["claims"], [])
        self.assertIn("couldn't verify", result["answer"])

    @patch("core.qa.verify_claims_semantically")
    @patch("core.qa._generate_and_parse_with_fallback")
    def test_not_in_document_response(
        self,
        mock_generate,
        mock_semantic,
    ):
        mock_generate.return_value = (
            QAResponse.model_validate(
                {
                    "claims": [],
                    "not_in_document": True,
                }
            ),
            "gemini",
        )

        result = generate_qa_response(
            "Question not covered?",
            self.chunks,
        )

        self.assertTrue(result["not_in_document"])
        self.assertEqual(
            result["answer"],
            "This is not in the document.",
        )
        self.assertEqual(result["evidence"], [])
        mock_semantic.assert_not_called()

    @patch("core.qa.verify_claims_semantically")
    @patch("core.qa._generate_and_parse_with_fallback")
    def test_conversation_context_is_supported(
        self,
        mock_generate,
        mock_semantic,
    ):
        mock_generate.return_value = (
            QAResponse.model_validate(
                {
                    "claims": [],
                    "not_in_document": True,
                }
            ),
            "gemini",
        )

        generate_qa_response(
            "When was it created?",
            self.chunks,
            conversation_context="Tell me about Python.",
        )

        prompt = mock_generate.call_args.args[0]
        self.assertIn("Tell me about Python.", prompt)
        self.assertIn("When was it created?", prompt)


if __name__ == "__main__":
    unittest.main()
