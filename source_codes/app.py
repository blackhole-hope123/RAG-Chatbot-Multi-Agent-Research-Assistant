import streamlit as st
from retriever import load_retriever
from agent import answer_question
from utils import load_json
import os

st.set_page_config(page_title="RAG Research Assistant", layout="wide")
st.title("RAG Research Assistant")

# Load retriever once
@st.cache_resource
def get_retriever():
    return load_retriever()

retriever = get_retriever()


with st.sidebar:
    st.header("Settings")
    topk = st.slider("Top-k results", 1, 12, 6)
    alpha = st.slider("Vector weight (alpha)", 0.0, 1.0, 0.5, step=0.05)
    st.markdown("**Quick actions**")
    if st.button("Rebuild indices (local)"):
        st.warning("Rebuilds must be run from CLI: `python src/chunking.py && python src/embed_index.py`")

q = st.text_input("Ask a question about your documents:")
if st.button("Ask") and q.strip():
    with st.spinner("Retrieving and generating..."):
        # adjust retriever alpha via tempo: naive approach -> create a new retriever with alpha if needed
        # current retriever uses internal alpha param at call time
        hits = retriever.retrieve(q, topk=topk, alpha=alpha)
        res = answer_question(q, retriever, topk=topk)
    st.subheader("Answer")
    st.write(res["answer"])
    st.subheader("Top evidence")
    for h in res["hits"]:
        meta = h.get("meta", {})
        st.markdown(f"**[chunk {h['chunk_id']}]** — score: {h['score']:.4f} — source: {meta.get('source','-')}")
        st.write(h["text"][:800] + ("..." if len(h["text"]) > 800 else ""))
        if st.button(f"Show full chunk {h['chunk_id']}", key=f"full_{h['chunk_id']}"):
            st.text_area(f"chunk {h['chunk_id']}", h["text"], height=300)

st.sidebar.markdown("---")
st.sidebar.markdown("Put your PDFs in `data/` and run:\n`python src/ingest.py && python src/chunking.py && python src/embed_index.py`")