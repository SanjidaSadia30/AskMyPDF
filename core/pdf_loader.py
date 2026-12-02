import pymupdf

from config import MAX_PDF_SIZE_BYTES, MAX_PDF_PAGES


class PDFLoadError(Exception):
    """Raised when a PDF cannot be loaded or processed."""


def load_pdf(pdf_bytes: bytes) -> list[dict]:

    if not pdf_bytes:
        raise PDFLoadError("The uploaded file is empty.")

    if len(pdf_bytes) > MAX_PDF_SIZE_BYTES:
        raise PDFLoadError("PDF exceeds the 10 MB size limit.")

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    except Exception as exc:
        raise PDFLoadError("Invalid PDF file.") from exc

    try:
        if document.needs_pass:
            raise PDFLoadError("Password-protected PDFs are not supported.")

        if document.page_count > MAX_PDF_PAGES:
            raise PDFLoadError("PDF exceeds the 50-page limit.")

        pages = []

        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()

            pages.append(
                {
                    "page": page_number,
                    "text": text,
                }
            )

        if not any(page["text"] for page in pages):
            raise PDFLoadError(
                "No selectable text found. " "Please upload a text-based PDF."
            )

        return pages

    finally:
        document.close()
