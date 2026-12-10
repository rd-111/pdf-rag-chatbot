"""Question condensation and answering interfaces."""


def condense_question(question: str, history: list[dict]) -> str:
    """Rewrite a question using the conversation history."""
    raise NotImplementedError


def answer(question: str, history: list[dict], index, top_k: int = 4) -> dict:
    """Answer a question and return the answer with its source documents."""
    raise NotImplementedError
