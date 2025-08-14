import os
import glob
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from rich import print
from rag_utils import build_chunks
import json

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "vector_store.index")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
DOC_DIR = "documents"
META_PATH = VECTOR_STORE_PATH + ".meta.json"


def main():
    model = SentenceTransformer(EMBEDDING_MODEL)
    pdf_files = glob.glob(os.path.join(DOC_DIR, "*.pdf"))
    all_texts = []
    metadata = []
    for path in pdf_files:
        chunks = build_chunks(path, CHUNK_SIZE, CHUNK_OVERLAP)
        for ch in chunks:
            all_texts.append(ch.text)
            metadata.append({
                "doc_id": ch.doc_id,
                "page": ch.page,
                "index": ch.index
            })
    if not all_texts:
        print("[yellow]No PDF chunks found; abort.[/yellow]\n")
        return
    embeddings = model.encode(all_texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    faiss.write_index(index, VECTOR_STORE_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({"metadata": metadata, "texts": all_texts}, f, ensure_ascii=False)
    print(f"[green]Ingested {len(all_texts)} chunks from {len(pdf_files)} PDFs. Index saved to {VECTOR_STORE_PATH}[/green]")

if __name__ == "__main__":
    main()
