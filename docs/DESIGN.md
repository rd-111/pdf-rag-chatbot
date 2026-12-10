# Project rules
- Read docs/DESIGN.md before coding. Implement only [MVP] features unless told otherwise.
- Keep UI code in app.py and all logic in src/.
- Never hardcode API keys. Load from .env with python-dotenv.
- Add type hints and short docstrings to every function.
- After writing code, run it and fix errors before finishing.
- Keep the code simple and readable. No over-engineering.



# PDF RAG Chatbot — System Design

## 1. Project Overview

Build a PDF Question Answering chatbot using Retrieval-Augmented Generation (RAG).

Users can upload one or more PDF documents, ask questions about their contents, and receive concise answers grounded only in the uploaded documents.

### Functional Requirements

- Upload one or more PDFs.
- Extract and index PDF text.
- Split extracted text into chunks.
- Generate embeddings and store them in FAISS.
- Answer questions using retrieved document context.
- Display sources including filename, page number, and retrieved text.
- Refuse to answer when the information is not available in the documents.
- Support follow-up questions using conversation history.

### Non-Functional Requirements

- Run locally on a laptop.
- Use free and locally runnable embedding models.
- Keep API keys outside source code.
- Keep the implementation simple and reproducible.
- Provide friendly error messages.
- Avoid unnecessary dependencies and over-engineering.

---

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10+ |
| Frontend | Streamlit |
| LLM | Google Gemini Flash |
| LLM integration | langchain-google-genai |
| PDF extraction | PyPDFLoader / pypdf |
| Text splitting | RecursiveCharacterTextSplitter |
| Embeddings | Hugging Face sentence-transformers |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector database | FAISS |
| Framework | LangChain |
| Configuration | python-dotenv |

All dependencies must be listed in requirements.txt.

---

## 3. System Architecture

The application follows a modular architecture with separate UI, ingestion, embedding, vector storage, retrieval, and generation responsibilities.

### Architecture Diagram

```text
┌──────────────────────────────────────────────────────────────┐
│                    STREAMLIT UI (app.py)                     │
│                                                              │
│  PDF Upload | Process Documents | Top-K Slider | Chat History│
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                        │
│                    src/ingest.py                              │
│                                                              │
│        PDF Loading → Text Extraction → Cleaning              │
│                   → Text Chunking                             │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    EMBEDDING MODEL                            │
│              HuggingFace MiniLM (Local)                       │
│                                                              │
│              Text Chunks → Vector Embeddings                 │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    FAISS VECTOR STORE                         │
│                  src/vectorstore.py                            │
│                                                              │
│              Build → Save → Load Index                        │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    RETRIEVAL + RAG CHAIN                      │
│                    src/chain.py                               │
│                                                              │
│  Follow-up Condensing → Similarity Search → Context Creation │
│                       → Gemini Generation                     │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────┐
│                    RESPONSE                                    │
│                                                              │
│              Answer + Filename + Page + Snippet              │
└──────────────────────────────────────────────────────────────┘
```

---

## 4. Data Flow

### A. Document Indexing

1. The user uploads one or more PDF documents.
2. PyPDFLoader extracts text page by page.
3. Empty or whitespace-only pages are discarded.
4. Documents exceeding MAX_PAGES are limited to the first MAX_PAGES pages, with a warning.
5. RecursiveCharacterTextSplitter divides documents into chunks.
6. Each chunk receives metadata:
   - source: PDF filename.
   - page: 1-based page number.
   - chunk_id: running integer.
7. Hugging Face MiniLM generates local vector embeddings.
8. FAISS stores the document embeddings.
9. The index can be saved locally.

### B. Question Answering

1. The user submits a question.
2. The last three conversation turns are considered for follow-up questions.
3. condense_question() rewrites follow-ups into standalone questions.
4. The standalone question is embedded.
5. FAISS retrieves the top-k most relevant chunks.
6. Retrieved chunks are assembled into context.
7. The answer prompt is populated with context and the question.
8. Gemini generates an answer using temperature 0.
9. The application returns the answer and source metadata.
10. Streamlit displays the answer and a Sources expander.

---

## 5. Project Structure

```text
pdf-rag-chatbot/
│
├── app.py
├── test_cli.py
├── evaluate.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingest.py
│   ├── vectorstore.py
│   ├── chain.py
│   └── prompts.py
│
├── data/
│   └── sample.pdf
│
├── docs/
│   └── DESIGN.md
│
├── eval/
│   ├── questions.json
│   └── results.md
│
├── scripts/
│   └── check_ingest.py
│
├── requirements.txt
├── .env.example
├── .gitignore
├── AGENTS.md
└── README.md
```

---

## 6. Module Responsibilities

### src/config.py

Central configuration and environment variable management.

Constants:

- CHUNK_SIZE = 1000
- CHUNK_OVERLAP = 150
- TOP_K = 4
- EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
- INDEX_DIR = "faiss_index"
- MAX_PAGES = 100
- LLM_MODEL = Current valid Gemini Flash model.

Provide get_api_key() to load GOOGLE_API_KEY from .env and raise a clear error when missing.

### src/ingest.py

Responsible for PDF extraction and text chunking.

Functions:

- load_pdf(path: str) -> list[Document]
- split_docs(docs: list[Document]) -> list[Document]

Requirements:

- Load PDF pages individually.
- Remove empty pages.
- Preserve filename and 1-based page number.
- Limit processing to MAX_PAGES.
- Split text using configured chunk size and overlap.
- Add chunk_id to chunk metadata.

### src/vectorstore.py

Responsible for embedding and FAISS operations.

Functions:

- build_index(chunks) -> FAISS
- save_index(index) -> None
- load_index() -> FAISS | None

Requirements:

- Use HuggingFaceEmbeddings.
- Use EMBED_MODEL from configuration.
- Set normalize_embeddings=True.
- Build index using FAISS.from_documents().
- Save using save_local().
- Load using load_local().
- Return None when the index directory does not exist.

### src/chain.py

Responsible for question processing and answer generation.

Functions:

- condense_question(question: str, history: list[dict]) -> str
- answer(question: str, history: list[dict], index, top_k: int = 4) -> dict

Requirements:

- Use ChatGoogleGenerativeAI.
- Set temperature=0.
- Use the configured Gemini model.
- Condense follow-up questions using the last three turns.
- Retrieve relevant documents using similarity_search().
- Build context with source and page metadata.
- Return answer and source information.
- Handle API errors with friendly RuntimeError messages.
- Never expose API keys.

Return structure:

```python
{
    "answer": str,
    "sources": [
        {
            "source": str,
            "page": int,
            "text": str
        }
    ]
}
```

### src/prompts.py

Store both prompts as constants:

- CONDENSE_PROMPT
- ANSWER_PROMPT

All prompt text must be maintained in this module.

### app.py

Responsible only for Streamlit UI.

Requirements:

- Multiple PDF uploads.
- Process documents button.
- Top-k slider (1–8).
- Chat history.
- Sources expander.
- Spinner during answer generation.
- Friendly error messages.
- Disable chat input until documents are processed.
- De-duplicate uploaded files by filename.

### test_cli.py

Verify the complete RAG pipeline through a command-line test.

Test:

1. A question answerable from the PDF.
2. A follow-up question.
3. An unanswerable question.

Display answers and retrieved sources.

### evaluate.py

Evaluate the chatbot using eval/questions.json.

Report:

- Expected keyword matches.
- Relevant source page retrieval.
- Correct refusal for unanswerable questions.

Save evaluation results to eval/results.md.

---

## 7. Prompt Design

### A. Answer Prompt

```text
You are a document assistant. Answer the question using ONLY the context below.
Rules:
- If the answer is not in the context, reply exactly:
  "I couldn't find this in the document."
- Be concise (max 5 sentences). Use bullet points for lists.
- Do not use outside knowledge.

Context:
{context}

Question: {question}
Answer:
```

### B. Condense Prompt

```text
Given the chat history and a follow-up question, rewrite the follow-up as a
standalone question. Do not answer it. If it is already standalone, return it unchanged.

History: {history}
Follow-up: {question}
Standalone question:
```

---

## 8. Streamlit Session State

Maintain the following state:

```python
st.session_state = {
    "vectorstore": None,
    "messages": [],
    "indexed_files": []
}
```

Each message contains:

```python
{
    "role": "user" or "assistant",
    "content": str,
    "sources": []
}
```

---

## 9. MVP Scope

The following features are included in the implementation:

1. Multiple PDF uploads.
2. PDF text extraction and cleaning.
3. Text chunking with metadata.
4. Local MiniLM embeddings.
5. FAISS vector indexing.
6. Gemini-based question answering.
7. Context-grounded responses.
8. Follow-up question handling.
9. Source citations.
10. Exact refusal response for missing information.
11. Top-k retrieval configuration.
12. Streamlit chat interface.
13. Friendly API and PDF error handling.
14. Evaluation script and results.

### Out of Scope

Do not implement:

- OCR.
- Image or table extraction.
- User authentication.
- Database integration.
- Cloud deployment.
- Streaming responses.
- Additional retrieval strategies.
- Unrequested UI features.

---

## 10. Edge Cases

| Situation | Expected handling |
|---|---|
| Empty PDF | Raise a clear ValueError |
| Scanned PDF | Explain that no extractable text was found |
| More than MAX_PAGES | Process only the first MAX_PAGES |
| Question before indexing | Disable chat input |
| Duplicate filenames | De-duplicate by filename |
| Missing API key | Display a clear configuration error |
| API rate limit | Display a friendly error |
| Network failure | Display a friendly error |
| Irrelevant question | Return the exact refusal response |

---

## 11. Evaluation Design

Create eval/questions.json with ten questions:

- Eight answerable questions based on the sample PDF.
- Two unanswerable questions.

Each answerable question should contain:

- question
- expected_keywords

Unanswerable questions should contain:

- question
- answerable: false

Evaluation metrics:

1. Keyword hit rate.
2. Relevant source page retrieval.
3. Correct refusal rate.

Save the evaluation report in eval/results.md.

---

## 12. Development Milestones

### Milestone 1: Skeleton, Dependencies and Configuration

- Create the project structure.
- Install specified dependencies.
- Configure environment variables.
- Define module function signatures.
- Verify imports.

### Milestone 2: PDF Ingestion

- Implement load_pdf().
- Implement split_docs().
- Preserve page and filename metadata.
- Test ingestion using scripts/check_ingest.py.

### Milestone 3: FAISS Vector Store

- Implement local embeddings.
- Build the FAISS index.
- Save and load the index.
- Verify similarity retrieval.

### Milestone 4: RAG Chain

- Implement Gemini integration.
- Implement question condensing.
- Implement context retrieval.
- Implement grounded answer generation.
- Test answerable, follow-up and unanswerable questions.

### Milestone 5: Streamlit Interface

- Implement PDF upload.
- Implement document processing.
- Implement chat history.
- Display answer sources.
- Handle errors.

### Milestone 6: Evaluation

- Create ten evaluation questions.
- Run evaluation.
- Generate results.md.
- Add evaluation results to README.

---

## 13. Development Rules

- Follow the milestone order.
- Read AGENTS.md before coding.
- Implement only the specified scope.
- Do not introduce unrequested features.
- Keep UI code in app.py.
- Keep application logic in src/.
- Use type hints and short docstrings.
- Never hardcode API keys.
- Keep dependencies limited to requirements.txt.
- Test each milestone before proceeding.
- Fix errors before completing a milestone.
- Commit working milestones separately.

**Final objective:** Build a simple, reproducible, locally runnable PDF RAG chatbot with accurate document-grounded answers and source citations.
