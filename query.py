import os
import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from rich import print

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "vector_store.index")
META_PATH = VECTOR_STORE_PATH + ".meta.json"
TOP_K = int(os.getenv("TOP_K", "5"))


def load_index():
    if not os.path.exists(VECTOR_STORE_PATH):
        raise FileNotFoundError("Vector store not found. Run ingest.py first.")
    index = faiss.read_index(VECTOR_STORE_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta["metadata"], meta["texts"]


def search(query: str, k: int = TOP_K):
    model = SentenceTransformer(EMBEDDING_MODEL)
    index, metadata, texts = load_index()
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(q_emb, k)
    results = []
    for sid, sc in zip(ids[0], scores[0]):
        if sid == -1:
            continue
        md = metadata[sid]
        results.append({
            "score": float(sc),
            "doc_id": md["doc_id"],
            "page": md["page"],
            "index": md["index"],
            "text": texts[sid][:400] + ("..." if len(texts[sid]) > 400 else "")
        })
    return results

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python query.py <question>")
        raise SystemExit(1)
    q = " ".join(sys.argv[1:])
    for r in search(q):
        print(f"[cyan]{r['score']:.4f}[/cyan] {r['doc_id']} p{r['page']} #{r['index']} -> {r['text']}")
