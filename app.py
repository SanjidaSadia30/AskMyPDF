import streamlit as st
import fitz

from ui.chat import render_chat
from ui.sidebar import render_sidebar, render_sidebar_navigation
from ui.summary import render_summary
from ui.suggested_questions import render_suggested_questions

from core.chunker import chunk_pages
from core.vector_store import store_chunks
from utils.cache import get_file_hash

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AskMyPDF",
    page_icon="📄",
    layout="wide",
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

with open("assets/style.css", encoding="utf-8") as css_file:
    st.markdown(
        f"<style>{css_file.read()}</style>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# APP HEADER
# --------------------------------------------------

st.markdown(
    '<div class="app-title">AskMyPDF</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# PDF SOURCE SELECTION
# --------------------------------------------------

pdf_data = render_sidebar()


if pdf_data is None:
    st.markdown(
        """
        <div class="empty-state">
            Select or upload a PDF from the sidebar to get started.
        </div>
        """,
        unsafe_allow_html=True,
    )

else:
    pdf_bytes = pdf_data["pdf_bytes"]
    pages = pdf_data["pages"]
    filename = pdf_data["filename"]

    file_hash = get_file_hash(pdf_bytes)
    page_key = f"app_page_{file_hash}"

    # --------------------------------------------------
    # INITIALIZE NAVIGATION STATE
    # --------------------------------------------------

    if page_key not in st.session_state:
        st.session_state[page_key] = "home"

    # --------------------------------------------------
    # PROCESS PDF
    # --------------------------------------------------

    with st.spinner("Processing PDF..."):
        chunks = chunk_pages(pages)

        result = store_chunks(
            file_hash=file_hash,
            chunks=chunks,
        )

    # --------------------------------------------------
    # SIDEBAR NAVIGATION
    # --------------------------------------------------

    current_page = st.session_state[page_key]

    render_sidebar_navigation(
        file_hash,
        current_page,
    )

    # --------------------------------------------------
    # DOCUMENT INFORMATION
    # --------------------------------------------------

    st.markdown(
        f"""
        <div class="document-info">
            File: {filename} |
            Pages: {len(pages)} |
            Chunks: {result['chunk_count']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------
    # HOME
    # --------------------------------------------------

    if current_page == "home":
        st.markdown(
            """
            <div class="empty-state">
                Choose an action from the Document Assistant sidebar.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------
    # PDF PREVIEW
    # --------------------------------------------------

    elif current_page == "preview":
        st.subheader("PDF Preview")

        try:
            pdf_document = fitz.open(
                stream=pdf_bytes,
                filetype="pdf",
            )

            try:
                for page_index in range(len(pdf_document)):
                    pdf_page = pdf_document.load_page(page_index)

                    st.markdown(
                        f"""
                        <div class="pdf-page-label">
                            Page {page_index + 1} of {len(pdf_document)}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    pixmap = pdf_page.get_pixmap(
                        matrix=fitz.Matrix(1.2, 1.2),
                        alpha=False,
                    )

                    page_image = pixmap.tobytes("png")

                    left, center, right = st.columns([1, 2, 1])

                    with center:
                        st.image(
                            page_image,
                            width=380,
                        )

                    if page_index < len(pdf_document) - 1:
                        st.divider()

            finally:
                pdf_document.close()

        except Exception as error:
            st.error(f"PDF preview failed: {error}")

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    elif current_page == "summary":
        render_summary(
            pages,
            file_hash,
        )

    # --------------------------------------------------
    # CHAT
    # --------------------------------------------------

    elif current_page == "chat":
        suggested_questions = render_suggested_questions(
            pages,
            file_hash,
        )

        render_chat(
            file_hash,
            suggested_questions,
        )
