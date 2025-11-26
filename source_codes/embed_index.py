from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle
from pathlib import Path
from utils import ensure_dir

MODEL_NAME = "all-MiniLM-L6-v2"  # fast & good
DIM = 384  # dimension for the above model

def build_embeddings(texts, model_name=MODEL_NAME):
    model = SentenceTransformer(model_name)
    embs = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embs.astype("float32")

def build_faiss_index(embeddings, path="indices/index.faiss"):
    ensure_dir("indices")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, path)
    print(f"FAISS index written to {path}")

def save_embeddings_mapping(texts, out_path="indices/texts.pkl"):
    ensure_dir("indices")
    with open(out_path, "wb") as f:
        pickle.dump(texts, f)
    print(f"Saved texts mapping to {out_path}")

def load_embeddings_mapping(path="indices/texts.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

if __name__ == "__main__":
    # small CLI: reads indices/chunk_texts.txt and builds embeddings/index
    txts = []
    p = Path("indices/chunk_texts.txt") 
    if not p.exists():
        raise RuntimeError("Run src/chunking.py first to produce indices/chunk_texts.txt")
    raw = p.read_text(encoding="utf-8").split("<<CHUNK_DELIM>>")
    txts = [r.strip() for r in raw if r.strip()]
    embs = build_embeddings(txts)
    build_faiss_index(embs)
    save_embeddings_mapping(txts)
