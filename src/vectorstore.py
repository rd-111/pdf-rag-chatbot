"""Embedding model and FAISS vector index helpers."""

from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import EMBED_MODEL, INDEX_DIR


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the cached Hugging Face embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_index(chunks) -> FAISS:
    """Build a FAISS index from document chunks."""
    return FAISS.from_documents(chunks, get_embeddings())


def save_index(index) -> None:
    """Save a FAISS index to the configured index directory."""
    index.save_local(INDEX_DIR)


def load_index() -> FAISS | None:
    """Load the saved FAISS index, if one exists."""
    if not Path(INDEX_DIR).exists():
        return None
    # Safe because this index file was created locally by this application.
    return FAISS.load_local(
        INDEX_DIR,
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def get_indexed_files(index: FAISS) -> list[str]:
    """Return the unique source filenames stored in a FAISS index."""
    documents = getattr(getattr(index, "docstore", None), "_dict", {}).values()
    return sorted(
        {
            document.metadata["source"]
            for document in documents
            if document.metadata.get("source")
        }
    )
