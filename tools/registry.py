"""工具注册表：把工具的 Schema（给 LLM 看的说明书）和真实处理函数绑定在一起。

agent.py 只依赖这里的 TOOLS / all_schemas，不关心具体有哪些工具——
新增工具时只需在对应模块定义 schema + handler，然后在这里登记一行。
"""

from tools.rag import SEARCH_NOTES_SCHEMA, search_notes
from tools.web_search import WEB_SEARCH_SCHEMA, web_search

TOOLS: dict = {
    "web_search": {"schema": WEB_SEARCH_SCHEMA, "handler": web_search},
    "search_notes": {"schema": SEARCH_NOTES_SCHEMA, "handler": search_notes},
}


def all_schemas() -> list[dict]:
    """返回所有工具的 Schema，随每次 LLM 调用一并发送"""
    return [t["schema"] for t in TOOLS.values()]


def get_tool(name: str) -> dict | None:
    """按名字取工具登记项（schema + handler）；找不到返回 None。

    循环层的 prepare_tool_call 用它区分"工具名幻觉"和"工具存在但参数错"，
    两种失败给模型的错误文本不同，模型更容易自我修正。
    """
    return TOOLS.get(name)
