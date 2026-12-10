"""Run a small end-to-end PDF question answering check."""

from src.chain import answer
from src.ingest import load_pdf, split_docs
from src.vectorstore import build_index


def main() -> None:
    """Build a sample index and answer a question, follow-up, and unrelated query."""
    chunks = split_docs(load_pdf("data/sample.pdf"))
    index = build_index(chunks)
    history: list[dict] = []
    questions = [
        "What are the Program Educational Objectives (PEOs)?",
        "What do they say about career and professional accomplishments?",
        "Who won the 2018 World Cup?",
    ]

    for number, question in enumerate(questions, start=1):
        result = answer(question, history, index)
        print(f"\nQuestion {number}: {question}")
        print(f"Answer: {result['answer']}")
        print("Sources:")
        for source in result["sources"]:
            print(
                f"- {source['source']}, page {source['page']}: "
                f"{source['text'][:150]}"
            )
        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": result["answer"]},
            ]
        )


if __name__ == "__main__":
    main()
