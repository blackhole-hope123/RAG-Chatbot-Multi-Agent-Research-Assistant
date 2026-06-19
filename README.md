# RAG Research Assistant
An Retrieval-Augmented Generation (RAG) + multi-agent research assistant that lets users upload PDF papers, retrieve relevant sections, and receive accurate, citation-backed answers using an agent-based LLM workflow.

## Quickstart
1. `python -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. Put PDFs into `data/`
4. `python src/ingest.py`
5. `python src/embed_index.py`
6. `streamlit run src/app.py`

## Design
- Ingest -> Chunk -> Embed -> Index -> Hybrid Retriever -> LLM Agent -> UI
