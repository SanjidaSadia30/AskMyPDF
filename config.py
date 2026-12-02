MAX_PDF_SIZE_MB = 10
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024
MAX_PDF_PAGES = 50

CHROMA_DB_DIR = "data/chroma_db"

# Embedding configuration
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_BATCH_SIZE = 16

# Chunking configuration
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 300

# Increment this when the stored vector format or processing
# logic changes in a way that makes existing cached vectors incompatible.
VECTOR_CACHE_VERSION = 1

# LLM configuration
GEMINI_LLM_MODEL = "gemini-3.8-flash"
GROQ_LLM_MODEL = "openai/gpt-oss-20b"
