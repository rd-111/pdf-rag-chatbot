"""FAISS vector index interfaces."""

from langchain_community.vectorstores import FAISS


def build_index(chunks) -> FAISS:
    """Build a FAISS index from document chunks."""
    raise NotImplementedError


def save_index(index) -> None:
    """Save a FAISS index to the configured index directory."""
    raise NotImplementedError


def load_index() -> FAISS | None:
    """Load the saved FAISS index, if one exists."""
    raise NotImplementedError
