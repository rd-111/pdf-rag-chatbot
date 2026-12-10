"""Shared configuration for the PDF RAG chatbot."""

import os

from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR = "faiss_index"
MAX_PAGES = 100
LLM_MODEL = "gemini-3.8-flash"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
if LLM_PROVIDER not in {"gemini", "sarvam"}:
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Choose 'gemini' or 'sarvam'."
    )

SARVAM_MODEL = os.getenv("SARVAM_MODEL", "sarvam-105b-conversations")
SARVAM_API_BASE = "https://api.sarvam.ai/v2"


def get_api_key() -> str:
    """Load and return GOOGLE_API_KEY from the environment or .env file."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")
    return api_key


def get_sarvam_api_key() -> str:
    """Load and return SARVAM_API_KEY from the environment or .env file."""
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is missing. Add it to your .env file.")
    return api_key
