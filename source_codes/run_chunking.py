from pathlib import Path
from chunking import chunk_files
from utils import ensure_dir

CHUNK_OUT = Path("indices/chunk_texts.txt")
DELIM = "<<CHUNK_DELIM>>\n"

def main(txt_dir="data/txt", chunk_size=400, overlap=50):
    """
    1) Calls chunk_files() from chunking.py which returns (chunk_texts, metadata)
    2) Writes indices/chunk_texts.txt in the format expected by embed_index.py
    """
    ensure_dir("indices")
    print("Running chunking...")
    chunk_texts, metadata = chunk_files(txt_dir=txt_dir, out_meta="indices/metadata.json",
                                        chunk_size=chunk_size, overlap=overlap)
    print(f"Got {len(chunk_texts)} chunks from chunk_files(). Writing {CHUNK_OUT} ...")
    with open(CHUNK_OUT, "w", encoding="utf-8") as f:
        for ct in chunk_texts:
            # replace newlines to keep chunk single-line (embed_index expects split by DELIM)
            f.write(ct.replace("\n", " ").strip() + "\n" + DELIM)
    print("Done. You can now run: python src/embed_index.py")

if __name__ == "__main__":
    main()
