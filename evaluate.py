"""Evaluate PDF answers against the configured sample questions."""

import json
import re
import time
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI

from src.chain import answer
from src.config import LLM_MODEL, get_api_key
from src.ingest import load_pdf, split_docs
from src.vectorstore import build_index

RETRY_DELAYS = (15, 30, 60)


def _exception_details(error: Exception, api_key: str) -> tuple[str, str]:
    """Return safe type and message details from an exception chain."""
    underlying = error
    while underlying.__cause__ or underlying.__context__:
        nested = underlying.__cause__ or underlying.__context__
        if nested is underlying:
            break
        underlying = nested

    message = str(underlying)
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(
        r"(?i)(api[_-]?key|key)(\s*[=:]\s*)[^\s&,]+",
        r"\1\2[REDACTED]",
        message,
    )
    message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED]", message)
    return type(underlying).__name__, message[:200]


def _retryable(error: Exception) -> bool:
    """Check whether an exception chain indicates a quota or rate limit."""
    current = error
    while current:
        message = f"{type(current).__name__} {current}".casefold()
        if "429" in message or "quota" in message or "resource_exhausted" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def _query_with_retries(question: str, index, api_key: str) -> dict | None:
    """Answer a question, retrying rate-limit and quota errors up to three times."""
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return answer(question, [], index)
        except Exception as error:
            error_type, message = _exception_details(error, api_key)
            print(f"Request failed: {error_type}: {message}", flush=True)
            if attempt == len(RETRY_DELAYS) or not _retryable(error):
                return None
            delay = RETRY_DELAYS[attempt]
            print(f"Retrying in {delay} seconds.", flush=True)
            time.sleep(delay)
    return None


def _rate(hits: int, total: int, answered: int, expected: int) -> str:
    """Format a success rate with its successful and expected question counts."""
    percentage = hits / total * 100 if total else 0.0
    return f"{hits}/{total} ({percentage:.1f}%; answered {answered}/{expected})"


def main() -> None:
    """Check API availability, evaluate questions, and save successful results."""
    api_key = get_api_key()
    try:
        probe = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            temperature=0,
            google_api_key=api_key,
            timeout=15,
            max_retries=0,
        )
        probe.invoke("Reply with OK.")
    except Exception as error:
        error_type, message = _exception_details(error, api_key)
        print(f"Gemini API unavailable; evaluation skipped: {error_type}: {message}")
        return

    questions_path = Path("eval/questions.json")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    chunks = split_docs(load_pdf("data/sample.pdf"))
    index = build_index(chunks)

    rows = []
    keyword_hits = 0
    page_hits = 0
    refusal_hits = 0
    answerable_total = sum(item.get("answerable", True) for item in questions)
    unanswerable_total = len(questions) - answerable_total
    answerable_answered = 0
    unanswerable_answered = 0
    successful_questions = 0

    for number, item in enumerate(questions, start=1):
        result = _query_with_retries(item["question"], index, api_key)
        if result is None:
            rows.append(
                [
                    str(number),
                    item["question"],
                    "error" if item.get("answerable", True) else "—",
                    "error" if item.get("answerable", True) else "—",
                    "error" if not item.get("answerable", True) else "—",
                ]
            )
        else:
            successful_questions += 1
            answer_text = result["answer"]
            source_pages = {source["page"] for source in result["sources"]}
            if item.get("answerable", True):
                answerable_answered += 1
                keyword_hit = any(
                    keyword.casefold() in answer_text.casefold()
                    for keyword in item.get("expected_keywords", [])
                )
                expected_page = item.get("expected_page")
                page_hit = expected_page in source_pages
                keyword_hits += keyword_hit
                page_hits += page_hit
                rows.append(
                    [
                        str(number),
                        item["question"],
                        "Yes" if keyword_hit else "No",
                        f"{expected_page}: {'Yes' if page_hit else 'No'}",
                        "—",
                    ]
                )
            else:
                unanswerable_answered += 1
                refusal_hit = "couldn't find this in the document" in answer_text.casefold()
                refusal_hits += refusal_hit
                rows.append(
                    [
                        str(number),
                        item["question"],
                        "—",
                        "—",
                        "Yes" if refusal_hit else "No",
                    ]
                )

        print(f"Evaluated {number}/{len(questions)} questions.", flush=True)
        if number < len(questions):
            time.sleep(12)

    headers = ["#", "Question", "Keyword hit", "Expected page retrieved", "Refusal"]
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    table_lines.extend(
        "| " + " | ".join(value.replace("|", "\\|") for value in row) + " |"
        for row in rows
    )
    table = "\n".join(table_lines)
    summary = [
        "- Keyword hit rate: "
        + _rate(keyword_hits, answerable_answered, answerable_answered, answerable_total),
        "- Source page hit rate: "
        + _rate(page_hits, answerable_answered, answerable_answered, answerable_total),
        "- Correct refusal rate: "
        + _rate(refusal_hits, unanswerable_answered, unanswerable_answered, unanswerable_total),
        f"- Successfully answered: {successful_questions}/{len(questions)}",
    ]

    print(table)
    print("\nSummary")
    print("\n".join(summary))
    if successful_questions == 0:
        print("No successful answers; eval/results.md was not written.")
        return

    report = (
        "# Evaluation Results\n\n"
        + table
        + "\n\n## Summary\n\n"
        + "\n".join(summary)
        + "\n"
    )
    Path("eval/results.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
