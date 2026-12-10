import json
from src.ingest import load_pdf, split_docs
from src.vectorstore import build_index

questions = json.load(open("eval/questions.json"))
docs = load_pdf("data/sample.pdf")
index = build_index(split_docs(docs))

for i in (6, 7):  # Q7 and Q8 (0-based)
    q = questions[i]
    print("\n=== Q:", q["question"])
    page = q.get("expected_page")
    kws = [k.lower() for k in q.get("expected_keywords", [])]

    # 1. Does the expected page really contain the keywords?
    text = " ".join(d.page_content.lower() for d in docs if d.metadata["page"] == page)
    print("Expected page", page, "| keywords found on that page:",
          {k: (k in text) for k in kws})

    # 2. What does retrieval return? (k=8, no LLM)
    for d in index.similarity_search(q["question"], k=8):
        print(" ->", d.metadata["source"], "p.", d.metadata["page"],
              "|", d.page_content[:100].replace("\n", " "))