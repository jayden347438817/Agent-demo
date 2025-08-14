import os
import json
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from openai import OpenAI

"""
RAG function-calling 演示脚本：
用户示例输入："帮我找操作系统相关的内容"
流程：LLM 通过 function call 调用本地检索 → 返回前K片段 → LLM 基于上下文生成总结（带引用）。

前置：请先运行 ingest.py 构建向量库。
环境变量：OPENAI_API_KEY、OPENAI_BASE_URL（可选）、GEN_MODEL、EMBEDDING_MODEL、VECTOR_STORE_PATH。
"""

load_dotenv()

GEN_MODEL = os.getenv("GEN_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
VECTOR_STORE_PATH = os.getenv("VECTOR_STORE_PATH", "vector_store.index")
META_PATH = VECTOR_STORE_PATH + ".meta.json"
BASE_URL = os.getenv("OPENAI_BASE_URL")

# 确保向量索引存在
def ensure_index():
    if not os.path.exists(VECTOR_STORE_PATH):
        raise RuntimeError("Vector store not built. Run ingest.py first.")
    index = faiss.read_index(VECTOR_STORE_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    meta = data["metadata"]
    texts = data["texts"]
    return index, meta, texts

# 构建文档检索器
def build_retriever():
    model = SentenceTransformer(EMBEDDING_MODEL)
    index, meta, texts = ensure_index()
    return model, index, meta, texts

# 本地文档检索
def search_docs_local(model: SentenceTransformer, index, meta, texts, query: str, k: int) -> List[Dict[str, Any]]:
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(q_emb, k)
    chunks: List[Dict[str, Any]] = []
    for sid, sc in zip(ids[0], scores[0]):
        if int(sid) == -1:
            continue
        md = meta[int(sid)]
        txt = texts[int(sid)]
        # 过滤过短/无意义片段
        if not txt or len(txt.strip()) < 10:
            continue
        if txt.strip() in {"谢谢", "致谢", "感谢"}:
            continue
        if len(txt) > 800:
            txt = txt[:800] + "..."
        chunks.append({
            "score": float(sc),
            "doc_id": md["doc_id"],
            "page": md["page"],
            "index": md["index"],
            "text": txt,
        })
    return chunks

# 获取 OpenAI 客户端
def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if BASE_URL:
        return OpenAI(api_key=api_key, base_url=BASE_URL)
    return OpenAI(api_key=api_key)

# 系统提示
SYSTEM_PROMPT = (
    "你是一个严谨的文档检索与总结助手。始终先调用工具搜索相关资料，"
    "拿到资料后再输出结构化总结：先一句话概览，再用分点列出要点。"
    "严格基于工具返回的片段作答，不使用外部知识；在需要的句子末尾添加引用 [文件名:页码]。"
    "如资料不足，请说明无法回答，并给出2-5个检索关键词建议（不加引用）。"
)


def run_dialog(query: str, k: int = 5) -> str:
    """使用 function calling：
    1) 让模型决定调用 search_docs 并给出参数
    2) 用本地向量库执行检索
    3) 把检索结果作为工具消息返回给模型，获得最终总结
    """
    client = get_client()
    model, index, meta, texts = build_retriever()

    # 工具（函数）定义：仅声明 schema，真实执行在本地
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "从本地向量库检索与给定主题最相关的前K个文档片段。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "要检索的主题或关键词"},
                        "k": {"type": "integer", "description": "返回的片段数量，1-10"},
                    },
                    "required": ["query"],
                },
            },
        }
    ]

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]

    # 第一次：让模型决定是否调用工具
    print(f"[INFO] Using model={GEN_MODEL}, tool_choice=auto")
    print(f"[USER] {query}")
    first = client.chat.completions.create(
        model=GEN_MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.2,
    )

    msg = first.choices[0].message
    tool_calls = getattr(msg, "tool_calls", None)
    print("[DEBUG] first.message.received")
    # 打印第一轮 content（有些供应商会返回可读内容，function call 时常为空）
    try:
        if getattr(msg, "content", None):
            print(f"[LLM:first.content] {msg.content}")
    except Exception:
        pass
    if tool_calls:
        for i, c in enumerate(tool_calls, 1):
            if getattr(c, "type", None) == "function" and getattr(c, "function", None):
                print(f"[LLM->TOOL] call#{i}: {c.function.name} args={getattr(c.function, 'arguments', '')}")
    else:
        print("[LLM] No tool call requested. Will fallback to local retrieval + light summarization.")

    if tool_calls:
        # 目前只处理单一调用（可扩展为多次调用/多工具）
        call = tool_calls[0]
        if call.type == "function" and call.function and call.function.name == "search_docs":
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"query": query, "k": k}
            q = args.get("query", query)
            kk = int(args.get("k", k) or k)
            kk = max(1, min(10, kk))

            chunks = search_docs_local(model, index, meta, texts, q, kk)
            print(f"[TOOL] search_docs(query='{q}', k={kk}) -> {len(chunks)} chunks")
            for i, c in enumerate(chunks[:3], 1):
                try:
                    print(f"  [{i}] {c['doc_id']}:{c['page']} score={c['score']:.4f} len={len(c['text'])}")
                except Exception:
                    pass
            tool_payload = {
                "query": q,
                "k": kk,
                "results": chunks,
            }

            # 把工具结果返回给模型
            print("[INFO] Returning tool results to model for final synthesis...")
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": "search_docs", "arguments": call.function.arguments},
                    }
                ],
            })
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": "search_docs",
                "content": json.dumps(tool_payload, ensure_ascii=False),
            })

            final = client.chat.completions.create(
                model=GEN_MODEL,
                messages=messages,
                temperature=0.2,
            )
            print("[DEBUG] final.message.received")
            try:
                final_msg = final.choices[0].message
                if getattr(final_msg, "content", None):
                    print(f"[LLM:final.content] {final_msg.content}")
                return final_msg.content.strip()
            except Exception:
                return final.choices[0].message.content.strip()

    # 若供应商不支持 function calling 或模型没有调用工具：
    # 退化为：直接抽取主题词并检索，然后用简单模板总结
    # 提取主题词（简化做法：直接使用原始 query）
    print("[FALLBACK] Performing local retrieval with original query...")
    chunks = search_docs_local(model, index, meta, texts, query, k)
    print(f"[FALLBACK] Retrieved {len(chunks)} chunks")
    for i, c in enumerate(chunks[:3], 1):
        try:
            print(f"  [{i}] {c['doc_id']}:{c['page']} score={c['score']:.4f} len={len(c['text'])}")
        except Exception:
            pass
    if not chunks:
        return "根据提供的资料，我无法回答该问题。建议关键词：操作系统, 进程, 线程, 内存管理"

    # 用一个轻量提示生成总结
    light_prompt = (
        "请基于下列文档片段生成结构化总结：先一句话概览，再分点列要点；"
        "只使用片段内容作答，并在句末添加 [文件名:页码] 引用。\n\n" +
        "片段：\n" +
        "\n".join(
            f"- [{c['doc_id']}:{c['page']}] {c['text']}" for c in chunks
        )
    )
    client = get_client()
    print("[INFO] Generating summary from retrieved chunks (fallback path)...")
    resp = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": light_prompt}],
        temperature=0.2,
    )
    try:
        fallback_msg = resp.choices[0].message
        if getattr(fallback_msg, "content", None):
            print(f"[LLM:fallback.content] {fallback_msg.content}")
        return fallback_msg.content.strip()
    except Exception:
        return resp.choices[0].message.content.strip()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG function-calling demo")
    parser.add_argument("question", nargs="?", default="帮我找操作系统相关的内容")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    try:
        out = run_dialog(args.question, args.k)
        print("\n===== 最终回答 =====\n")
        print(out)
    except Exception as e:
        print("[ERROR]", e)
