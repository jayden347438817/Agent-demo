# 简易本地 RAG 项目

该项目演示如何对 `documents/` 目录下 PDF 文档做切分、向量化、建立向量索引，并提供命令行检索与简单 API 服务。

## 组件
- `rag_utils.py` PDF 解析与切分
- `ingest.py` 构建向量索引 (FAISS)
- `query.py` 命令行相似度检索
- `server.py` FastAPI 提供 /search 与 /qa 接口
 - `mcp_rag_server.py` MCP 服务器，暴露 search_docs 工具与 rag://stats 资源

## 安装依赖
```powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
pip install -r requirements.txt
copy .env.example .env  # 根据需要修改
```

## 运行向量构建
```powershell
python ingest.py
```

## 命令行检索
```powershell
python query.py "你的问题"
```

## 启动 API 服务
```powershell
uvicorn server:app --reload --port 8000
```
访问: http://127.0.0.1:8000/docs  试用 /search 和 /qa

## 以 MCP 服务器形式使用（适合对接 Agent/MCP 客户端）
依赖安装（含 MCP CLI）：
```powershell
pip install -r requirements.txt
```

启动（stdio 模式，便于本地测试或被客户端连接）：
```powershell
python .\mcp_rag_server.py
```

用 MCP Inspector 调试（需安装 `mcp[cli]`）：
```powershell
mcp dev .\mcp_rag_server.py
```

可用能力：
- 工具 `search_docs(query: str, k: int=5)` 返回片段列表（score, doc_id, page, index, text）
- 资源 `rag://stats` 查看索引与文档统计
- 提示 `RAG Summarize` 返回一段推荐的对话提示

## 环境变量
- `EMBEDDING_MODEL` 默认 `sentence-transformers/all-MiniLM-L6-v2`
- `VECTOR_STORE_PATH` 索引文件名
- `CHUNK_SIZE` 每块最大字符
- `CHUNK_OVERLAP` 相邻块重叠字符
 - `OPENAI_API_KEY` 用于 /qa 生成
 - `OPENAI_BASE_URL` 可选，第三方 OpenAI 兼容平台地址（例如 https://api.yourvendor.com/v1）
 - `GEN_MODEL` 生成模型名，默认 gpt-4o-mini
 - `MAX_CONTEXT_CHUNKS` 回答时最多引用的片段数
 - `ANSWER_LANG` 回答语言（zh/en 等）

## 后续可改进
- 使用更强 Embedding 模型 (bge / m3e)
- 增加去重、清洗、语言检测
- 增加缓存 & 热加载
- 引入本地 LLM 做生成回答 (将检索结果拼接后喂入 LLM)
