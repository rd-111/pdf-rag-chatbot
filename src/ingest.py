"""PDF loading and text splitting interfaces."""

from langchain_core.documents import Document


def load_pdf(path: str) -> list[Document]:
    """Load a PDF and return its pages as LangChain documents."""
    raise NotImplementedError


def split_docs(docs: list[Document]) -> list[Document]:
    """Split documents into retrieval sized chunks."""
    raise NotImplementedError
