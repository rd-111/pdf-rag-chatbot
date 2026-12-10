"""Question condensation and grounded answer generation."""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from src.config import (
    LLM_MODEL,
    LLM_PROVIDER,
    SARVAM_API_BASE,
    SARVAM_MODEL,
    get_api_key,
    get_sarvam_api_key,
)
from src.prompts import ANSWER_PROMPT, CONDENSE_PROMPT


def _response_text(response) -> str:
    """Extract plain text from a Gemini response in either supported format."""
    content = response.content
    if isinstance(content, str):
        return content.strip()
    parts = [
        part if isinstance(part, str) else part.get("text", "")
        for part in content
        if isinstance(part, (str, dict))
    ]
    return "".join(parts).strip()


def _get_llm() -> ChatGoogleGenerativeAI | ChatOpenAI:
    """Create the configured Gemini or Sarvam chat model."""
    if LLM_PROVIDER == "gemini":
        return ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            temperature=0,
            google_api_key=get_api_key(),
        )
    return ChatOpenAI(
        model=SARVAM_MODEL,
        temperature=0,
        api_key=get_sarvam_api_key(),
        base_url=SARVAM_API_BASE,
    )


def condense_question(question: str, history: list[dict]) -> str:
    """Rewrite a follow-up question using the latest conversation messages."""
    if not history:
        return question

    recent_history = history[-6:]
    history_text = "\n".join(
        f"{message.get('role', 'unknown')}: {message.get('content', '')}"
        for message in recent_history
    )
    prompt = CONDENSE_PROMPT.format(history=history_text, question=question)
    try:
        response = _get_llm().invoke(prompt)
    except Exception:
        raise RuntimeError(
            "LLM request failed. Check the selected provider's API key, rate limit, and network connection."
        ) from None
    return _response_text(response)


def answer(question: str, history: list[dict], index, top_k: int = 4) -> dict:
    """Answer a question from retrieved documents and return source details."""
    standalone = condense_question(question, history)
    docs = index.similarity_search(standalone, k=top_k)
    context = "\n\n".join(
        f"[{document.metadata.get('source', 'unknown')}, "
        f"p.{document.metadata.get('page', 'unknown')}]\n{document.page_content}"
        for document in docs
    )
    prompt = ANSWER_PROMPT.format(context=context, question=standalone)
    try:
        response = _get_llm().invoke(prompt)
    except Exception:
        raise RuntimeError(
            "LLM request failed. Check the selected provider's API key, rate limit, and network connection."
        ) from None

    sources = [
        {
            "source": document.metadata.get("source", "unknown"),
            "page": document.metadata.get("page", 0),
            "text": document.page_content,
        }
        for document in docs
    ]
    return {"answer": _response_text(response), "sources": sources}
