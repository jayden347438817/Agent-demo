import os
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

GEN_MODEL = os.getenv("GEN_MODEL", "gpt-4o-mini")
ANSWER_LANG = os.getenv("ANSWER_LANG", "zh")
BASE_URL = os.getenv("OPENAI_BASE_URL")  # 例如 https://your-endpoint/v1

_client = None

def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if BASE_URL:
            _client = OpenAI(api_key=api_key, base_url=BASE_URL)
        else:
            _client = OpenAI(api_key=api_key)
    return _client

PROMPT_TEMPLATE = """
# 角色
你是一个严谨的文档分析与问答助手。请使用中文（{lang}）回答。你的唯一知识来源是下方【参考资料】。

# 任务
- 先识别用户意图与主题（如：概览/总结/整理要点/列清单/比较/解释/具体问答）。
- 无论是哪种意图，输出都必须仅基于【参考资料】：
    - 若问题是“请检索/总结/概览/整理”等请求，给出“主题小结”：先一句话概述主题，再用要点列表总结关键信息。
    - 若问题是具体问答，直接作答；必要时给出分点说明与结论。
- 忽略与主题无关或内容过短的片段（如致谢、问候等）。

# 严格规则
1. 只使用【参考资料】，禁止外部知识或臆测。
2. 使用资料的信息时，在相应句子末尾添加引用，格式：[文件名:页码]。
3. 若资料不足以回答，直接说明：“根据提供的资料，我无法回答该问题。” 同时给出2–5个从问题中抽取的关键词建议，帮助后续检索（这部分不加引用）。
4. 结构清晰：优先使用分点或小标题组织内容。

---
# 参考资料
{contexts}
---
# 用户问题
{question}
---
# 输出
- 先给出1句总览（若是问答则为直接结论）。
- 随后用分点细化内容，并在需要的句子后添加引用。
- 必要时补充注意事项或边界条件。
"""


def build_context(chunks: List[Dict]) -> str:
    lines = []
    for i, ch in enumerate(chunks, 1):
        citation = f"[{ch['doc_id']}:{ch['page']}]"
        lines.append(f"[{i}] {citation} {ch['text']}")
    return "\n".join(lines)


def answer(question: str, chunks: List[Dict]) -> str:
    if not chunks:
        return "暂无足够资料回答此问题。"
    prompt = PROMPT_TEMPLATE.format(question=question, contexts=build_context(chunks), lang=ANSWER_LANG)
    client = get_client()
    resp = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

def chat(prompt: str) -> str:
    """
    A general-purpose function for single-turn chat with the LLM.
    """
    client = get_client()
    resp = client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return resp.choices[0].message.content.strip()



