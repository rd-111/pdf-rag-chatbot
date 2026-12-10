"""Build a sample FAISS index and print its top retrievals."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingest import load_pdf, split_docs
from src.vectorstore import build_index

# Edit these questions to try different retrieval queries.
QUESTIONS = [
    "What are the program educational objectives?",
    "What topics are covered in the machine learning lab?",
    "What is included in the curriculum structure for semester five?",
]


def main() -> None:
    """Build a FAISS index and display three matches for each question."""
    documents = load_pdf("data/sample.pdf")
    chunks = split_docs(documents)
    index = build_index(chunks)

    for question in QUESTIONS:
        print(f"\nQuestion: {question}")
        for document, score in index.similarity_search_with_score(question, k=3):
            print(
                f"source={document.metadata.get('source')}, "
                f"page={document.metadata.get('page')}, score={score:.4f}"
            )
            print(document.page_content[:150])


if __name__ == "__main__":
    main()
