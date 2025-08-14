import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import faiss, json, numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "vector_store.index")
META_PATH = VECTOR_STORE_PATH + ".meta.json"

class QueryIn(BaseModel):
    query: str
    top_k: int = 5

class QAIn(QueryIn):
    max_context_chunks: int | None = None

class QAOut(BaseModel):
    answer: str
    contexts: List['ChunkOut']

class ChunkOut(BaseModel):
    score: float
    doc_id: str
    page: int
    index: int
    text: str

from llm import answer as gen_answer

app = FastAPI(title="Simple RAG API")
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True, # 允许cookies
    allow_methods=["*"],    # 允许所有HTTP方法 (GET, POST, etc.)
    allow_headers=["*"],    # 允许所有HTTP请求头
)

model = SentenceTransformer(EMBEDDING_MODEL)
_index = None
_meta = None
_texts = None


def ensure_index():
    global _index, _meta, _texts
    if _index is not None:
        return
    if not os.path.exists(VECTOR_STORE_PATH):
        raise HTTPException(status_code=500, detail="Vector store not built. Run ingest.py")
    _index = faiss.read_index(VECTOR_STORE_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    _meta = data["metadata"]
    _texts = data["texts"]

@app.post("/search", response_model=List[ChunkOut])
async def search(body: QueryIn):
    ensure_index()
    q_emb = model.encode([body.query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, ids = _index.search(q_emb, body.top_k)
    out = []
    for sid, sc in zip(ids[0], scores[0]):
        if sid == -1:
            continue
        md = _meta[sid]
        txt = _texts[sid]
        if len(txt) > 500:
            txt = txt[:500] + "..."
        out.append({
            "score": float(sc),
            "doc_id": md["doc_id"],
            "page": md["page"],
            "index": md["index"],
            "text": txt
        })
    return out

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/qa", response_model=QAOut)
async def qa(body: QAIn):
    ensure_index()
    top_k = body.top_k
    q_emb = model.encode([body.query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, ids = _index.search(q_emb, top_k)
    chunks: List[dict] = []
    for sid, sc in zip(ids[0], scores[0]):
        if sid == -1:
            continue
        md = _meta[sid]
        txt = _texts[sid]
        if len(txt) > 800:
            txt = txt[:800] + "..."
        chunks.append({
            "score": float(sc),
            "doc_id": md["doc_id"],
            "page": md["page"],
            "index": md["index"],
            "text": txt
        })
    max_ctx = body.max_context_chunks or int(os.getenv("MAX_CONTEXT_CHUNKS", "4"))
    used = chunks[:max_ctx]
    ans = gen_answer(body.query, used)
    # 将 used 转换为 ChunkOut 结构
    used_out = [ChunkOut(**c) for c in used]
    return QAOut(answer=ans, contexts=used_out)
