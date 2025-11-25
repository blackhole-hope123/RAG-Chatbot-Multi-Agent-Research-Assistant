import nltk
from nltk.tokenize import sent_tokenize
from pathlib import Path
from utils import save_json, ensure_dir

nltk.download("punkt", quiet=True)

def chunk_text(text, chunk_size=400, overlap=50):
    """
    chunk_size & overlap are measured in approximate words
    """
    sentences = sent_tokenize(text)
    chunks = []
    cur = []
    cur_len = 0
    for s in sentences:
        l = len(s.split())
        if cur_len + l > chunk_size and cur:
            chunks.append(" ".join(cur))
            # carry some sentences for overlap
            if overlap:
                keep_words = overlap
                # approximate keep by tokens at end of cur
                cur_words = " ".join(cur).split()
                carry = cur_words[-keep_words:] if len(cur_words) > keep_words else cur_words
                cur = [" ".join(carry)]
                cur_len = len(cur[0].split())
            else:
                cur = []
                cur_len = 0
        cur.append(s)
        cur_len += l
    if cur:
        chunks.append(" ".join(cur))
    return chunks

def chunk_files(txt_dir="data/txt", out_meta="indices/metadata.json", chunk_size=400, overlap=50):
    ensure_dir("indices")
    metadata = []
    chunk_texts = []
    chunk_id = 0
    for txtfile in Path(txt_dir).glob("*.txt"):
        text = txtfile.read_text(encoding="utf-8")
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        for i, c in enumerate(chunks):
            meta = {
                "chunk_id": chunk_id,
                "source": txtfile.name,
                "chunk_index": i,
                "text_preview": c[:200]
            }
            metadata.append(meta)
            chunk_texts.append(c)
            chunk_id += 1
    save_json({"metadata": metadata}, out_meta)
    # also save texts
    with open("indices/chunk_texts.txt", "w", encoding="utf-8") as f:
        for ct in chunk_texts:
            f.write(ct.replace("\n"," ") + "\n<<CHUNK_DELIM>>\n")
    print(f"Saved {len(chunk_texts)} chunks, metadata -> {out_meta}")
    return chunk_texts, metadata
