import streamlit as st
from pathlib import Path

from core.pdf_loader import load_pdf, PDFLoadError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

SAMPLE_PDFS = {
    "Attention": "1. Attention.pdf",
    "RAG": "2. RAG.pdf",
    "Culture of Bangladesh": "3. Culture-of-Bangladesh.pdf",
}


def render_sidebar():
    """Render PDF source selection and loading controls."""

    st.sidebar.title("Document Assistant")

    source = st.sidebar.radio(
        "Choose PDF source",
        ["Upload a PDF", "Built-in sample"],
    )

    pdf_bytes = None
    filename = None

    if source == "Upload a PDF":
        uploaded_file = st.sidebar.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Maximum size: 10 MB | Maximum pages: 50",
        )

        if uploaded_file is None:
            return None

        pdf_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name

    else:
        selected_sample = st.sidebar.selectbox(
            "Select a sample PDF",
            list(SAMPLE_PDFS.keys()),
        )

        filename = SAMPLE_PDFS[selected_sample]
        sample_path = SAMPLES_DIR / filename

        if not sample_path.exists():
            st.sidebar.error(f"Sample PDF not found: {filename}")
            return None

        pdf_bytes = sample_path.read_bytes()

    try:
        pages = load_pdf(pdf_bytes)

        return {
            "filename": filename,
            "pdf_bytes": pdf_bytes,
            "pages": pages,
        }

    except PDFLoadError as exc:
        st.sidebar.error(str(exc))
        return None


def render_sidebar_navigation(file_hash: str, current_page: str):
    """Render all three navigation buttons together."""

    page_key = f"app_page_{file_hash}"

    st.sidebar.divider()

    if st.sidebar.button(
        "Preview PDF",
        type="primary" if current_page == "preview" else "secondary",
        use_container_width=True,
        key=f"preview_{file_hash}",
    ):
        st.session_state[page_key] = "preview"
        st.rerun()

    if st.sidebar.button(
        "Generate Summary",
        type="primary" if current_page == "summary" else "secondary",
        use_container_width=True,
        key=f"summary_{file_hash}",
    ):
        st.session_state[page_key] = "summary"
        st.rerun()

    if st.sidebar.button(
        "Chat with PDF",
        type="primary" if current_page == "chat" else "secondary",
        use_container_width=True,
        key=f"chat_{file_hash}",
    ):
        st.session_state[page_key] = "chat"
        st.rerun()
