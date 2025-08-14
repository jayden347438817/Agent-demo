"""
MCP 服务器示例：将本项目现有的本地 RAG 检索以 MCP 工具形式暴露。

提供能力：
- 工具 search_docs(query: str, k: int=5) -> List[Chunk]
- 资源 rag://stats 返回库信息
- 可选提示模板（prompt）rag_summarize

前置：请先运行 ingest.py 构建向量库。
环境变量：EMBEDDING_MODEL、VECTOR_STORE_PATH（与现有项目一致，可选 OPENAI_* 与生成无关）。

运行：
- 直接运行（stdio）:  python mcp_rag_server.py
- 使用 MCP Inspector:  mcp dev mcp_rag_server.py

快速梳理（MCP/FastMCP）：
- FastMCP 是 MCP Python SDK 的高层封装：用装饰器定义工具(@mcp.tool)、资源(@mcp.resource)和提示(@mcp.prompt)。
- lifespan(启动/关闭钩子)可在服务器启动时加载重资源（如模型/索引），供所有请求复用。
- 工具函数若声明了 ctx: Context，可在运行时取得请求上下文与启动期注入的对象。
"""

import os, json
from dataclasses import dataclass  # 保留导入（其他地方可能复用），但下方不再使用装饰器以规避动态导入 bug
from typing import List, TypedDict, Any, Dict, Optional
import faiss, numpy as np  # type: ignore
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from mcp.server.fastmcp import FastMCP, Context


load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")  # 默认轻量嵌入模型
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "vector_store.index")  # FAISS 索引文件
META_PATH = VECTOR_STORE_PATH + ".meta.json"  # 存储切片文本与元信息


class SearchChunk(TypedDict):
    """对外返回的片段结构（需 JSON 可序列化）。"""
    score: float
    doc_id: str
    page: int
    index: int
    text: str


class AppContext:
    """在服务器 lifespan 中初始化并注入的共享对象。

    说明：原本使用 @dataclass，但在 mcp dev 动态 import (module name=server_module, 未提前写入 sys.modules)
    场景下，Python 3.12 dataclasses 在处理 forward 引用字符串注解时会访问 sys.modules[__module__] 失败，
    触发 AttributeError('NoneType' object has no attribute '__dict__').
    因此改为普通类，避免 dataclass 的注解解析路径。
    """
    def __init__(self, model: SentenceTransformer, index: Any, meta: List[dict], texts: List[str]):
        self.model = model
        self.index = index
        self.meta = meta
        self.texts = texts


def _ensure_index() -> tuple[Any, List[dict], List[str]]:
    """读取本地向量库：FAISS 索引 + 元数据与文本。

    返回： (faiss.Index, metadata_list, texts_list)
    """
    if not os.path.exists(VECTOR_STORE_PATH):
        raise RuntimeError("Vector store not built. Run ingest.py first.")
    index = faiss.read_index(VECTOR_STORE_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    meta = data["metadata"]
    texts = data["texts"]
    return index, meta, texts


def _build_retriever() -> tuple[SentenceTransformer, Any, List[dict], List[str]]:
    """加载嵌入模型并打开向量库。生命周期内只做一次。"""
    model = SentenceTransformer(EMBEDDING_MODEL)
    index, meta, texts = _ensure_index()
    return model, index, meta, texts


def _search_docs_local(model: SentenceTransformer, index: Any, meta: List[dict], texts: List[str], query: str, k: int) -> List[SearchChunk]:
    """执行本地检索：
    1) 将 query 编码成向量（normalize_embeddings=True 以便用内积近似余弦）
    2) 用 FAISS 检索 top-k，得到 (scores, ids)
    3) 过滤无意义或过短文本，控制长度避免消息过大
    """
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(q_emb, k)
    chunks: List[SearchChunk] = []
    for sid, sc in zip(ids[0], scores[0]):
        if int(sid) == -1:
            continue
        md = meta[int(sid)]
        txt = texts[int(sid)]
        if not txt or len(txt.strip()) < 10:
            continue
        if txt.strip() in {"谢谢", "致谢", "感谢"}:
            continue
        if len(txt) > 800:
            txt = txt[:800] + "..."
        chunks.append(
            {
                "score": float(sc),
                "doc_id": md["doc_id"],
                "page": md["page"],
                "index": md["index"],
                "text": txt,
            }
        )
    return chunks


# 生命周期：启动时加载模型与索引
from contextlib import asynccontextmanager  # lifespan 让我们在启动时准备共享资源
from collections.abc import AsyncIterator


APP_CTX: Optional[AppContext] = None  # 全局 lifespan 上下文
def _ensure_global_app() -> AppContext:
    if APP_CTX is None:
        raise RuntimeError("APP_CTX 未初始化（lifespan 可能尚未完成或启动失败）")
    return APP_CTX


@asynccontextmanager
async def lifespan(_server: FastMCP):
    """MCP 服务器的启动/关闭钩子：
    - 启动时加载模型与索引
    - 通过 yield 将 AppContext 暴露给每次请求（ctx.request_context.lifespan_context）
    """
    print(f"[LIFESPAN] 初始化: 准备加载检索模型 {EMBEDDING_MODEL}")
    model, index, meta, texts = _build_retriever()
    global APP_CTX
    APP_CTX = AppContext(model=model, index=index, meta=meta, texts=texts)
    print(f"[LIFESPAN] 加载完成: vectors={getattr(index,'ntotal',len(meta))} meta={len(meta)} texts={len(texts)}")
    try:
        yield APP_CTX
    finally:
        print("[LIFESPAN] 关闭: 资源清理")


# 创建 MCP 服务器（在构造时传入 lifespan）
mcp = FastMCP(name="RAG-MCP-Server", instructions="向 LLM 暴露本地文档检索工具。", lifespan=lifespan)


@mcp.tool()
def search_docs(query: str, k: int = 5) -> List[SearchChunk]:
    """从本地向量库检索与给定主题最相关的前K个文档片段（1-10）。"""
    app = _ensure_global_app()
    kk = max(1, min(10, int(k)))
    # 返回的 List[SearchChunk] 将被 SDK 自动作为结构化输出暴露 schema
    return _search_docs_local(app.model, app.index, app.meta, app.texts, query, kk)


@mcp.resource("rag://stats")
def rag_stats() -> str:
    """查看向量库信息。"""
    # 资源函数的参数需与 URI 模板参数一致；此处无需 ctx，直接读取文件即可
    try:
        index, meta, _texts = _ensure_index()
        n = index.ntotal if hasattr(index, "ntotal") else len(meta)
        doc_names = sorted({m.get("doc_id", "") for m in meta})
    except Exception as e:
        return f"索引不可用: {e}"

    return (
        f"Embedding: {EMBEDDING_MODEL}\n"
        f"Index file: {os.path.abspath(VECTOR_STORE_PATH)}\n"
        f"Meta file: {os.path.abspath(META_PATH)}\n"
        f"Vectors: {n}\n"
        f"Docs ({len(doc_names)}):\n- " + "\n- ".join(doc_names)
    )


@mcp.prompt(title="RAG Summarize")
def rag_summarize(query: str) -> str:
    """生成一个对话提示，指导模型先调用 search_docs，再基于返回片段写出带引用的结构化总结。"""
    return (
        "你是严谨的文档检索助手。请先调用工具 search_docs 获取与问题最相关的片段，"
        "再按以下格式作答：\n\n"
        "- 一句话概览\n- 分点要点（必要处句末添加 [文件名:页码]）\n\n"
        f"问题：{query}"
    )


@mcp.tool(title="RAG Summarize")
def summarize(query: str, k: int = 5, max_points: int = 5) -> str:
    """
    基于 search_docs 的片段做一个轻量总结（模板化），句末附上 [文件名:页码]。
    无外部 LLM 依赖；想更智能可在此处接入 OpenAI。
    """
    app = _ensure_global_app()
    kk = max(1, min(10, int(k)))
    chunks = _search_docs_local(app.model, app.index, app.meta, app.texts, query, kk)
    if not chunks:
        return "没有找到相关文档片段。"
    lines = [f"概览: 检索到 {len(chunks)} 个相关片段, 要点如下："]
    for c in chunks[:max_points]:
        text = c['text'].strip()
        text = (text[:180] + '...') if len(text) > 200 else text
        lines.append(f"- {text} [{c['doc_id']}:{c['page']}]")
    return "\n".join(lines)


@mcp.tool()
def debug_ctx() -> Dict[str, Any]:
    return {
        'has_global_app': APP_CTX is not None,
        'global_app_fields': list(APP_CTX.__dict__.keys()) if APP_CTX else None,
    }


def main() -> None:
    # 使用 stdio 传输：适合被 MCP 客户端（如 Inspector/Claude Desktop 等）直接连接
    # 等价于 "像一个命令行程序" 被另一端进程通过标准输入/输出驱动
    mcp.run()


if __name__ == "__main__":
    main()
