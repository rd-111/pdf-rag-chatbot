"""Shared configuration for the PDF RAG chatbot."""

import os

from dotenv import load_dotenv

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR = "faiss_index"
MAX_PAGES = 100
LLM_MODEL = "gemini-3.8-flash"


def get_api_key() -> str:
    """Load and return GOOGLE_API_KEY from the environment or .env file."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")
    return api_key
