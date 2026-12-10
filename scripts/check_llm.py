
"""Check whether the configured Gemini API is working."""

from src.chain import _get_llm


def main() -> None:
    """Send one small test request to Gemini."""
    try:
        llm = _get_llm()
        response = llm.invoke("Reply with exactly: Gemini connection successful.")
        print("SUCCESS")
        print("Response:", response.content)

    except Exception as exc:
        print("FAILED")
        print("Exception type:", type(exc).__name__)
        print("Error message:", str(exc)[:500])


if __name__ == "__main__":
    main()
