"""本地知识库检索工具（最小版 Agentic RAG）。

固定管线：notes/*.md → 切块 → embedding → numpy 余弦相似度检索。
刻意不做重排、混合检索、查询改写等检索侧优化——
查询改写由 Agent 循环天然提供：模型发现结果不好会自行换词重查。
"""

import glob
import os
from langchain_text_splitters import MarkdownTextSplitter
import numpy as np
import httpx
from openai import AsyncOpenAI

SEARCH_NOTES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "检索本地知识库（个人 markdown 笔记）。回答笔记中已有的知识时应优先使用本工具。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词"},
            },
            "required": ["query"],
        },
    },
}

_NOTES_DIR = os.path.join(os.path.dirname(__file__), "..", "notes")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
CHUNK_SIZE = 300  # 每块约 300 字符
CHUNK_OVERLAP = 50
TOP_K = 3
EMBEDDING_BATCH_SIZE = 32  # 硅基流动单次 embedding 请求的批量上限

# 与 llm.py 同理：模块导入时不因缺 key 崩溃；真调用时由 handler 抛错，
# 循环层会把异常转成错误 toolResult 交给模型自行降级（这正是错误处理的设计原则）。
_client = AsyncOpenAI(
    api_key=os.environ.get("SILICONFLOW_API_KEY", "") or "missing-key",
    base_url="https://api.siliconflow.cn/v1",
    timeout=30,
    max_retries=1,
    # 硅基流动是国内接口，trust_env=False 绕过终端里的 https_proxy 等代理变量，
    # 避免请求被转发到海外代理节点导致超时
    http_client=httpx.AsyncClient(trust_env=False),
)


async def _embed(texts: list[str]) -> list[list[float]]:
    """按批调用硅基流动 embedding 接口，返回与输入顺序一致的向量列表"""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        resp = await _client.embeddings.create(
            model=EMBEDDING_MODEL, input=texts[i : i + EMBEDDING_BATCH_SIZE]
        )
        vectors.extend(d.embedding for d in resp.data)
    return vectors

# 进程内索引：首次调用时构建一次，之后复用
_chunks: list[str] = []
_sources: list[str] = []
_matrix: np.ndarray | None = None  # 形状 (块数, 向量维度)，已做 L2 归一化


def _load_notes() -> list[tuple[str, str]]:
    """读取 notes/*.md，按 Markdown 结构切块并附加来源文件名"""
    pairs = []
    splitter = MarkdownTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    for path in sorted(glob.glob(os.path.join(_NOTES_DIR, "*.md"))):
        name = os.path.basename(path)

        with open(path, encoding="utf-8") as f:
            text = f.read()

        for chunk in splitter.split_text(text):
            chunk = chunk.strip()
            if chunk:
                pairs.append((chunk, name))

    return pairs


async def _build_index() -> None:
    global _chunks, _sources, _matrix
    pairs = _load_notes()
    _chunks = [p[0] for p in pairs]
    _sources = [p[1] for p in pairs]
    if not _chunks:
        _matrix = np.empty((0, 0), dtype=np.float32)
        return

    vectors = np.array(await _embed(_chunks), dtype=np.float32)
    # L2 归一化后余弦相似度等价于点积，检索时一次矩阵乘法即可
    _matrix = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


async def search_notes(query: str) -> str:
    global _matrix
    if _matrix is None:
        await _build_index()
    if len(_chunks) == 0:
        return "知识库为空，请在 notes/ 目录下添加 markdown 文件。"

    q = np.array((await _embed([query]))[0], dtype=np.float32)
    q = q / np.linalg.norm(q)

    scores = _matrix @ q
    top = np.argsort(scores)[::-1][:TOP_K]

    lines = []
    for i in top:
        lines.append(f"[来源: {_sources[i]}] 相似度 {scores[i]:.3f}\n{_chunks[i]}")
    return "\n\n".join(lines)
