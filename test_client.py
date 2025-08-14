"""最小 MCP 客户端：通过 stdio 启动并连接本地 mcp_rag_server.py。
功能：列出工具、调用 debug_ctx / search_docs / 读取 rag://stats。

改进：
 - 使用 sys.executable 确保使用当前虚拟环境 Python。
 - 增加启动延迟与重试，避免服务器初始化慢导致的 Connection closed。
 - 可通过 --server-python 指定其它解释器。
 - 失败时打印简要诊断建议。
"""
from __future__ import annotations
import argparse
import asyncio
import json
import sys, os
from typing import Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run(query: str, k: int, server_python: Optional[str], retries: int, delay: float):
    # 确保使用当前虚拟环境的 Python 解释器，无论 PATH 里有什么（如 Anaconda），子进程都会用同一 venv。
    py = server_python or sys.executable  # 确保使用当前 venv 解释器
    # 强制 UTF-8，避免 Windows 控制台编码导致子进程输出非 UTF-8 被解码失败
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    params = StdioServerParameters(command=py, args=["-X", "utf8", "mcp_rag_server.py"], env=env)  # 以子进程形式启动服务器

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[CLIENT] Attempt {attempt}/{retries} launching server: {py} mcp_rag_server.py")
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    # 等待服务器加载（首轮模型下载较慢时可增大 delay）
                    await asyncio.sleep(delay)
                    await session.initialize()
                    tools = await session.list_tools()
                    print("TOOLS:", [t.name for t in tools.tools])

                    # 调用 debug_ctx
                    dbg = await session.call_tool("debug_ctx", arguments={})
                    dbg_struct = getattr(dbg, "structuredContent", None)
                    print("DEBUG_CTX:", dbg_struct if dbg_struct else dbg.content)

                    # search_docs
                    if any(t.name == "search_docs" for t in tools.tools):
                        res = await session.call_tool("search_docs", arguments={"query": query, "k": k})
                        struct = getattr(res, "structuredContent", None)
                        if struct is not None:
                            # FastMCP 会把原生返回包装为 {'result': <value>} 形式
                            if isinstance(struct, dict) and 'result' in struct:
                                payload = struct['result']
                            else:
                                payload = struct
                            if isinstance(payload, list):
                                print("SEARCH_DOCS: 返回片段数=", len(payload))
                                preview = payload[:2]
                                print(json.dumps(preview, ensure_ascii=False, indent=2))
                            else:
                                print("SEARCH_DOCS(struct 非列表):", payload)
                        else:
                            print("SEARCH_DOCS content=", res.content)
                    else:
                        print("search_docs 工具未注册。")

                    # 资源 rag://stats
                    try:
                        stats = await session.read_resource("rag://stats")
                        c0 = stats.contents[0]
                        text = getattr(c0, "text", str(c0))
                        print("RAG_STATS:\n", text)
                    except Exception as e:
                        print("读取资源 rag://stats 失败:", e)
                    return  # 成功后退出函数
        except Exception as e:  # 捕获初始化/通信错误
            last_err = e
            print(f"[CLIENT][WARN] Attempt {attempt} failed: {e}")
            if attempt < retries:
                await asyncio.sleep(delay)
            else:
                print("[CLIENT][ERROR] 所有重试均失败。诊断建议:\n"
                      " 1) 单独运行: python mcp_rag_server.py 是否报错\n"
                      " 2) 检查 ingest 是否生成索引文件\n"
                      " 3) 首次运行模型下载可能耗时, 可增加 --delay\n"
                      " 4) 确认当前使用的 Python 与服务器依赖一致")
    if last_err:
        raise last_err


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="操作系统 进程", help="检索查询")
    parser.add_argument("--k", type=int, default=3, help="返回片段数")
    parser.add_argument("--server-python", help="显式指定服务器 python 解释器路径")
    parser.add_argument("--retries", type=int, default=2, help="连接重试次数")
    parser.add_argument("--delay", type=float, default=0.3, help="初始化前等待秒数(模型加载缓冲)")
    args = parser.parse_args()
    await run(args.query, args.k, args.server_python, args.retries, args.delay)


if __name__ == "__main__":
    asyncio.run(main())
