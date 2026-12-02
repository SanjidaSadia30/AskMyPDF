# AskMyPDF

AskMyPDF is a document question-answering app. Upload a PDF, read an automatic summary, and ask questions about it. Every answer is broken into factual claims, and each claim is shown with the exact quote and page number from the PDF that supports it. If the answer is not in the document, the app says so instead of guessing.

## Interface

### Home

![Home](screenshots/home.png)

Choose a PDF source from the sidebar: upload your own file or pick one of the built-in samples.

### PDF Preview

![PDF Preview](screenshots/preview.png)

Browse the document page by page before asking anything.

### Summary

![Summary](screenshots/summary.png)

A structured summary of the complete PDF, organized under headings. It is generated on demand, kept for the current session, and can be regenerated at any time.

### Chat

![Chat](screenshots/chat.png)

Three suggested questions are generated from the document. Click one or type your own question below.

## Key Features

- **Evidence-based answers.** Each claim comes with a verbatim quote and its page number, under a "Source evidence" section.
- **Two-stage verification.** The code first checks that every quote exists in the retrieved text, then a second LLM pass checks that the quote actually supports the claim. Unverified claims are dropped.
- **"Not in the document" handling.** When the PDF has no relevant information, the app says so.
- **Full-document summary.** Long PDFs are summarized section by section, then combined into one coherent summary.
- **Suggested questions.** Three short, diverse questions are generated from evenly spaced parts of the document.
- **Follow-up questions.** Short follow-ups such as "tell me more" use the previous question as context.
- **Bangla and English questions.** Questions can be asked in either language; answers are written in English.
- **Embedding cache.** Each PDF is embedded once and reused, keyed by the file's SHA-256 hash and the chunking and embedding settings.
- **Provider fallback.** Gemini is used first. If a call or its output validation fails, the request is retried with Groq.
- **Limits.** Text-based PDFs only, up to 10 MB and 50 pages, 10 questions per PDF, 500 characters per question.

## How It Works

1. **Load.** PyMuPDF extracts text page by page. Scanned, encrypted, empty and oversized files are rejected with a clear message.
2. **Chunk.** Text is split into overlapping chunks (2000 characters, 300 overlap), and each chunk keeps its page number.
3. **Embed and store.** Chunks are embedded with `gemini-embedding-001` and stored in ChromaDB using cosine similarity.
4. **Retrieve.** The question is embedded and the 12 most similar chunks are retrieved.
5. **Generate.** The LLM returns structured JSON: a list of claims, each with an exact supporting quote.
6. **Verify.** Exact quote matching against the retrieved chunks, followed by semantic verification. Only verified claims are shown, with the page taken from the source chunk.

## Tech Stack

| Area | Tools |
|---|---|
| Interface | Streamlit, custom CSS |
| PDF processing | PyMuPDF |
| Text splitting | LangChain Text Splitters |
| Embeddings | Gemini Embedding API (`gemini-embedding-001`) |
| Vector database | ChromaDB |
| LLMs | Gemini 3.8 Flash, Groq (`openai/gpt-oss-20b`) as fallback |
| Validation | Pydantic |
| Configuration | python-dotenv |
| Testing | unittest (61 tests) |

## Project Structure

```
app.py              Streamlit entry point
config.py           Limits and model settings
core/               PDF loading, chunking, embeddings, vector store, retrieval, QA
llm/                Gemini and Groq clients
ui/                 Sidebar, summary, suggested questions, chat
utils/              File hashing
assets/             Custom CSS
data/samples/       Built-in sample PDFs
tests/              Unit tests
screenshots/        Images used in this README
```

## Setup

The project was developed with **Python 3.13**. Both API keys below are available on free tiers, which is enough to run the app.

1. Clone the repository and create a virtual environment.

   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```

2. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

3. Get your API keys.

   - Gemini: https://aistudio.google.com/apikey
   - Groq: https://console.groq.com/keys

4. Create a `.env` file in the project root.

   ```
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

5. Run the app from the project root.

   ```bash
   streamlit run app.py
   ```

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Limitations

- **Text-based PDFs only.** There is no OCR, so scanned documents are rejected, and image-heavy PDFs give limited answers because little text can be extracted.
- **Free-tier rate limits.** Embedding a long PDF or generating a summary makes several API calls, which can be slow or fail temporarily when a provider's free quota is reached.
- **English answers.** Questions can be in Bangla or English, but answers are always written in English.
- **Per-session limits.** Chat history, summaries and suggested questions live in the browser session and reset on refresh. Each PDF allows 10 questions.
- **Local vector cache.** Embeddings are stored on local disk. On hosts with temporary storage, the cache is cleared on restart and documents are embedded again.
