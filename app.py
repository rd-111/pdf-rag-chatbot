"""Streamlit user interface for the PDF RAG chatbot."""

import shutil
import tempfile
from pathlib import Path

import streamlit as st

from src.chain import answer
from src.config import INDEX_DIR, TOP_K
from src.ingest import load_pdf, split_docs
from src.vectorstore import build_index, get_indexed_files, load_index, save_index


st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄", layout="wide")


if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.messages = []
    st.session_state.indexed_files = []
    try:
        st.session_state.index = load_index()
        if st.session_state.index is not None:
            st.session_state.indexed_files = get_indexed_files(st.session_state.index)
    except Exception:
        st.error("The saved index could not be loaded. Reset the index and process the PDFs again.")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("indexed_files", [])

with st.sidebar:
    st.title("📄 PDF RAG Chatbot")
    st.caption("Upload PDFs, process them, and ask questions about their contents.")

    uploads = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Process documents", disabled=not uploads, use_container_width=True):
        known_files = set(st.session_state.indexed_files)
        selected_files = []
        for upload in uploads:
            filename = Path(upload.name.replace("\\", "/")).name
            if filename not in known_files:
                selected_files.append((filename, upload))
                known_files.add(filename)

        if not selected_files:
            st.info("All selected files are already indexed.")
        else:
            try:
                chunks = []
                page_count = 0
                with st.spinner("Processing documents..."):
                    with tempfile.TemporaryDirectory() as temp_dir:
                        for filename, upload in selected_files:
                            pdf_path = Path(temp_dir) / filename
                            pdf_path.write_bytes(upload.getvalue())
                            pages = load_pdf(str(pdf_path))
                            page_count += len(pages)
                            chunks.extend(split_docs(pages))

                    new_index = build_index(chunks)
                    if st.session_state.index is not None:
                        st.session_state.index.merge_from(new_index)
                    else:
                        st.session_state.index = new_index
                    save_index(st.session_state.index)

                st.session_state.indexed_files.extend(
                    filename for filename, _ in selected_files
                )
                st.success(
                    f"Processed {len(selected_files)} file(s), {page_count} pages, "
                    f"and {len(chunks)} chunks."
                )
            except ValueError as exc:
                st.warning(str(exc))
            except Exception:
                st.error("Could not process the selected PDFs. Check that they are valid PDF files.")

    st.subheader("Indexed files")
    if st.session_state.indexed_files:
        for filename in st.session_state.indexed_files:
            st.write(f"• {filename}")
    else:
        st.caption("No files indexed yet.")

    top_k = st.slider("Top-k sources", min_value=1, max_value=8, value=TOP_K)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("Reset index", use_container_width=True):
        st.session_state.index = None
        st.session_state.indexed_files = []
        st.session_state.messages = []
        shutil.rmtree(INDEX_DIR, ignore_errors=True)
        st.rerun()

st.title("Ask questions about your PDFs")
st.caption("Answers are grounded in the documents you have processed.")

if st.session_state.index is None:
    st.info("Upload and process a PDF to start")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                with st.expander("Sources"):
                    for source in message.get("sources", []):
                        st.markdown(f"**{source['source']} · page {source['page']}**")
                        st.write(source["text"])

    question = st.chat_input("Ask a question about your PDFs")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        history = st.session_state.messages[:-1]
        try:
            with st.spinner("Thinking..."):
                result = answer(question, history, st.session_state.index, top_k=top_k)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )
            st.rerun()
        except RuntimeError as exc:
            st.error(str(exc))
