"""Check PDF loading and chunking against the sample document."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest import load_pdf, split_docs


def main() -> None:
    """Load and split the sample PDF, then print a short summary."""
    logging.basicConfig(level=logging.WARNING)
    documents = load_pdf("data/sample.pdf")
    chunks = split_docs(documents)

    print(f"Number of pages: {len(documents)}")
    print(f"Number of chunks: {len(chunks)}")
    for chunk in chunks[:3]:
        print(f"Metadata: {chunk.metadata}")
        print(f"Text: {chunk.page_content[:200]}")


if __name__ == "__main__":
    main()
