# PDF RAG Chatbot

A Streamlit app for asking questions about one or more PDFs. It retrieves relevant document passages with FAISS and generates grounded answers using Gemini or Sarvam.

## Demo

![PDF RAG Chatbot demo](screenshots/demo.png)

## Problem statement

Finding specific information in long PDFs can be slow. This project lets users upload documents, ask questions in natural language, and inspect the source passages used to answer them.

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> Extract[Text extraction]
    Extract --> Chunk[Chunking]
    Chunk --> Embed[Hugging Face embeddings]
    Embed --> FAISS[FAISS vector store]
    FAISS --> Retrieve[Similarity retrieval]
    Question[User question] --> Retrieve
    Retrieve --> Context[Retrieved context]
    Context --> LLM[Gemini or Sarvam LLM]
    Question --> LLM
    LLM --> Answer[Answer with sources]
```

## Tech stack

- Python and Streamlit
- LangChain
- FAISS (`faiss-cpu`)
- Hugging Face Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)
- Gemini or Sarvam, selected with `LLM_PROVIDER`

## Features

- Upload and process multiple PDFs.
- Extract PDF text, split it into overlapping chunks, and embed the chunks.
- Store embeddings in a local FAISS index and retrieve similar passages.
- Switch between Gemini and Sarvam with `LLM_PROVIDER`.
- View source citations with filename, page number, and retrieved text.
- Ask follow-up questions using recent conversation history.
- Refuse questions when the answer is not found in retrieved document context.
- Adjust the number of retrieved sources (top-k) in the interface.
- Process up to the first 100 pages of each PDF.

## Installation and setup

Clone the repository and enter its directory:

```bash
git clone https://github.com/rd-111/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and create the local environment file:

```bash
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set the key for your selected provider. For Gemini, set `GOOGLE_API_KEY` to your Google AI API key. For Sarvam, set `SARVAM_API_KEY` to your Sarvam API key. Keep the key private and do not commit `.env`.

Choose a provider by setting `LLM_PROVIDER` in `.env`:

```dotenv
LLM_PROVIDER=gemini
```

Use `LLM_PROVIDER=gemini` for Gemini or `LLM_PROVIDER=sarvam` for Sarvam. The default is Gemini. The `.env.example` also includes an optional `SARVAM_MODEL` setting.

## Usage

Start the app from the repository root:

```bash
streamlit run app.py
```

In the app, upload one or more PDFs, select **Process documents**, and ask a question. Use the **Top-k sources** slider to change how many passages are retrieved. Expand **Sources** below an answer to inspect filenames, page numbers, and retrieved text. Use **Reset index** to clear indexed documents.

## Evaluation

The evaluation script (`evaluate.py`) uses the questions in `eval/questions.json`: 10 questions total, with 8 answerable and 2 unanswerable. It checks keyword hits, expected source-page retrieval, and refusal behavior. The script evaluates against `data/sample.pdf` and the currently selected LLM provider.

The recorded results in `eval/results.md` show a 75% keyword hit rate (6/8), 25% expected source page retrieval (2/8), and a 100% correct refusal rate (2/2). Responses were produced for all 10 questions. These figures describe the recorded run; they do not establish that the evaluation is complete or reproducible for the current provider and setup. Earlier Gemini evaluation attempts encountered the free-tier daily quota limit. Sarvam has since passed a direct API connectivity check, but the full evaluation has not been confirmed.

## Limitations

- Scanned PDFs without extractable text require OCR and may not process successfully.
- Dense syllabus tables can be difficult to retrieve accurately.
- Only the first 100 pages of each PDF are processed.
- Gemini and Sarvam API usage may be subject to provider limits or quotas.
- Retrieval quality depends on chunking and the structure of the source document.

## Future improvements

- Add OCR support for scanned PDFs.
- Combine BM25 keyword search with vector search (hybrid search).
- Add reranking to improve passage selection.
- Improve retrieval from tables.
- Expand and strengthen the evaluation set and evaluation process.
- Deploy the app for hosted access.
