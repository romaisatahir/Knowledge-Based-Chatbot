# file reading and Chunking 

# utils.py
import os
from typing import List
from pypdf import PdfReader


def read_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def read_pdf(file_path: str) -> str:
    text = []
    reader = PdfReader(file_path)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)
    return "\n".join(text)


def load_file(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in [".pdf"]:
        return read_pdf(file_path)
    elif ext in [".txt", ".md"]:
        return read_txt(file_path)
    else:
        # fallback to reading as text
        return read_txt(file_path)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Simple token/character chunker. Use smarter token-splitting if needed."""
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks
