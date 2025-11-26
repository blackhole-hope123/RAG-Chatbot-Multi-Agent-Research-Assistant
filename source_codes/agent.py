import os
from openai import OpenAI
from typing import List
import streamlit as st

client = OpenAI()
openai_api_key = st.secrets["OPENAI_API_KEY"]

PROMPT_TMPL = """
You are an academic research assistant. Use ONLY the provided context to answer the question.
Cite any statement that relies on a context chunk using [chunk_id].

Context:
{context}

Question:
{question}

Deliver:
1) A concise answer (2-6 sentences)
2) A bullet list of direct citations as [chunk_id]: first 100 characters of that chunk
3) If the answer is not supported by the context, say "I don't know — request more documents" and do NOT hallucinate.
"""

def build_context(hits: List[dict]):
    parts = []
    for h in hits:
        parts.append(f"[{h['chunk_id']}]\n{h['text']}")
    return "\n\n".join(parts)

def call_llm(prompt, model="gpt-3.5-turbo", temperature=0.2):
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature
    )
    return response.choices[0].message.content

def answer_question(question: str, retriever, topk=6):
    hits = retriever.retrieve(question, topk=topk)
    context = build_context(hits)
    prompt = PROMPT_TMPL.format(context=context, question=question)
    answer = call_llm(prompt)
    # bundle hits for provenance UI
    return {"answer": answer, "hits": hits}
