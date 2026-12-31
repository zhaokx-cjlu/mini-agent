"""联网搜索工具。

优先使用 Tavily（需 TAVILY_API_KEY 环境变量），
未配置时回退到 DuckDuckGo（需安装 ddgs 包），
两者都不可用时返回错误字符串，由模型自行决定下一步。
"""

import asyncio
import os

import httpx

WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        # description 直接影响模型能否选对工具，必须写清适用场景
        "description": "联网搜索实时信息或本地知识库中没有的内容。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
            },
            "required": ["query"],
        },
    },
}

TAVILY_URL = "https://api.tavily.com/search"
MAX_RESULTS = 5


async def web_search(query: str) -> str:
    api_key = os.environ.get("TAVILY_API_KEY")
    if api_key:
        return await _tavily(query, api_key)

    try:
        from ddgs import DDGS
    except ImportError:
        return "工具执行出错: 未配置 TAVILY_API_KEY，且未安装 ddgs（pip install ddgs）。"

    # DDGS 是同步库，用 to_thread 放到线程里避免阻塞事件循环
    results = await asyncio.to_thread(lambda: DDGS().text(query, max_results=MAX_RESULTS))
    return _format([{"title": r["title"], "content": r["body"], "url": r["href"]} for r in results])


async def _tavily(query: str, api_key: str) -> str:
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "max_results": MAX_RESULTS},
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    return _format(results)


def _format(results: list[dict]) -> str:
    # 清洗为纯文本摘要，避免把原始 JSON 塞给模型浪费 token
    if not results:
        return "未搜索到结果。"
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r.get('title', '')}\n   {r.get('content', '')}\n   来源: {r.get('url', '')}")
    return "\n\n".join(lines)
