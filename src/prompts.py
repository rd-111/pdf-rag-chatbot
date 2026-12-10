"""Prompt templates for question condensation and answering."""

ANSWER_PROMPT = """You are a document assistant. Answer the question using ONLY the context below.
Rules:
- If the answer is not in the context, reply exactly:
  "I couldn't find this in the document."
- Be concise (max 5 sentences). Use bullet points for lists.
- Do not use outside knowledge.

Context:
{context}

Question: {question}
Answer:"""

CONDENSE_PROMPT = """Given the chat history and a follow-up question, rewrite the follow-up as a
standalone question. Do not answer it. If it is already standalone, return it unchanged.

History: {history}
Follow-up: {question}
Standalone question:"""
