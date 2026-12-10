"""PDF loading and text splitting."""

import logging
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_PAGES

logger = logging.getLogger(__name__)


def load_pdf(path: str) -> list[Document]:
    """Load non-empty PDF pages with filename and 1-based page metadata."""
    pages = PyPDFLoader(path).load()
    if len(pages) > MAX_PAGES:
        logger.warning(
            "PDF %s has %d pages; processing only the first %d pages.",
            path,
            len(pages),
            MAX_PAGES,
        )
        pages = pages[:MAX_PAGES]

    filename = Path(path).name
    documents = []
    for document in pages:
        if not document.page_content.strip():
            continue
        page_number = document.metadata.get("page", 0) + 1
        document.metadata = {"source": filename, "page": page_number}
        documents.append(document)

    if not documents:
        raise ValueError("No extractable text found. The PDF may be scanned.")
    return documents


def split_docs(docs: list[Document]) -> list[Document]:
    """Split documents and assign each chunk a running integer ID."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    for chunk_id, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk_id
        filename = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "unknown")
        chunk.page_content = f"Source: {filename}, page {page}\n{chunk.page_content}"
    return chunks
