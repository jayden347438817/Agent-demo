import os
import re
from typing import List, Iterable
from dataclasses import dataclass

from pypdf import PdfReader

@dataclass
class Chunk:
    doc_id: str
    page: int
    index: int
    text: str

CLEAN_RE = re.compile(r"\s+")

def read_pdf(path: str) -> List[str]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        txt = CLEAN_RE.sub(" ", txt).strip()
        pages.append(txt)
    return pages

def chunk_text(text: str, chunk_size: int, overlap: int) -> Iterable[str]:
    if not text:
        return []
    tokens = text
    start = 0
    n = len(tokens)
    while start < n:
        end = min(n, start + chunk_size)
        yield tokens[start:end]
        if end == n:
            break
        start = end - overlap if overlap > 0 else end

def build_chunks(pdf_path: str, chunk_size: int, overlap: int) -> List[Chunk]:
    pages = read_pdf(pdf_path)
    chunks: List[Chunk] = []
    base = os.path.basename(pdf_path)
    for pno, page_text in enumerate(pages):
        ci = 0
        for ci, ch in enumerate(chunk_text(page_text, chunk_size, overlap)):
            chunks.append(Chunk(doc_id=base, page=pno+1, index=ci, text=ch))
    return chunks
