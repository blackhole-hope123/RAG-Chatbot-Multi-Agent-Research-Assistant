import pdfplumber
from pathlib import Path
from utils import ensure_dir

def extract_text_from_pdf(path):
    text = []
    with pdfplumber
    open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                text.append(f"[PAGE {i}]\n{page_text}")
    return "\n\n".join(text)

def ingest_pdfs(data_dir="data", out_dir="data/txt"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for pdf_path in Path(data_dir).glob("*.pdf"):
        txt = extract_text_from_pdf(pdf_path)
        out_file = Path(out_dir) / pdf_path.with_suffix(".txt").name
        out_file.write_text(txt, encoding="utf-8")
        print(f"Wrote: {out_file}")

if __name__ == "__main__":
    ingest_pdfs()