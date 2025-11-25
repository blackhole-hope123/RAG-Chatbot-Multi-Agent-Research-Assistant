# src/retriever.py
import numpy as np
import pickle
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from pathlib import Path
from utils import load_json

class HybridRetriever:
    def __init__(self, texts_path="indices/texts.pkl", faiss_path="indices/index.faiss", meta_path="indices/metadata.json"):
        # load texts
        with open(texts_path, "rb") as f:
            self.texts = pickle.load(f)
        # load faiss
        if not Path(faiss_path).exists():
            raise RuntimeError("FAISS index not found. Run src/embed_index.py to create index.")
        self.index = faiss.read_index(faiss_path)
        # BM25
        tokenized = [t.split() for t in self.texts]
        self.bm25 = BM25Okapi(tokenized)
        # embed model (same as index was built with)
        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        # metadata
        self.meta = load_json(meta_path).get("metadata", [])
        self.dim = self.embed_model.get_sentence_embedding_dimension()

    def retrieve(self, query, topk=6, alpha=0.5):
        """
        alpha: weight for vector score vs bm25 (0..1). Higher alpha -> vector-weighted.
        Returns list of dicts: {chunk_id, text, score, meta}
        """
        q_emb = self.embed_model.encode([query], convert_to_numpy=True).astype("float32")
        k = min(self.index.ntotal, max(topk*2, 5))
        D, I = self.index.search(q_emb, k)
        vector_candidates = []
        for dist, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            # convert dist -> similarity score (smaller dist -> bigger score)
            vec_score = 1.0 / (1.0 + float(dist))
            vector_candidates.append((idx, vec_score))

        # BM25 scores
        bm25_scores = self.bm25.get_scores(query.split())

        combined = {}
        for idx, vs in vector_candidates:
            combined[idx] = combined.get(idx, 0.0) + alpha * vs
        for idx, bm in enumerate(bm25_scores):
            combined[idx] = combined.get(idx, 0.0) + (1 - alpha) * float(bm)

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:topk]
        results = []
        for idx, score in ranked:
            meta = self.meta[idx] if idx < len(self.meta) else {}
            results.append({
                "chunk_id": idx,
                "text": self.texts[idx],
                "score": score,
                "meta": meta
            })
        return results

def load_retriever():
    return HybridRetriever()
