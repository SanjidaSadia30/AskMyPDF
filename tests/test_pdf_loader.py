import fitz
import unittest

from core.pdf_loader import load_pdf, PDFLoadError


class TestPDFLoader(unittest.TestCase):

    def create_pdf(self, texts):
        doc = fitz.open()

        for text in texts:
            page = doc.new_page()
            page.insert_text((50, 50), text)

        pdf_bytes = doc.tobytes()
        doc.close()
        return pdf_bytes

    def test_valid_pdf(self):
        pdf = self.create_pdf(["Hello page one", "Hello page two"])

        result = load_pdf(pdf)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["page"], 1)
        self.assertIn("Hello page one", result[0]["text"])

    def test_empty_pdf(self):
        with self.assertRaises(PDFLoadError):
            load_pdf(b"")

    def test_scanned_or_empty_text_pdf(self):
        pdf = self.create_pdf(["", ""])

        with self.assertRaises(PDFLoadError):
            load_pdf(pdf)

    def test_page_limit(self):
        pdf = self.create_pdf(["Test"] * 51)

        with self.assertRaises(PDFLoadError):
            load_pdf(pdf)


if __name__ == "__main__":
    unittest.main()
