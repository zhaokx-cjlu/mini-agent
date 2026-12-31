# Mini-Agent Demo 软件设计文档

> 目标：用约 200~300 行 Python 实现一个不依赖任何 Agent 框架的裸 Agent 循环，
> 支持两个工具：联网搜索（`web_search`）和本地知识库检索（`search_notes`，即最小版 Agentic RAG）。
> 本文档同时作为编码规范：实现时注释需按本文"核心代码标注"章节的要求完善。

---

## 1. 项目概述

### 1.1 目标

- 亲手实现 Agent 最核心的循环：`LLM 决策 → 工具调用 → 结果回填 → 再决策`
- 支持多工具，由 LLM 自行判断调用哪个、调用几个、何时停止
- 内置一个最小 Agentic RAG：本地 markdown 笔记 → 切块 → 向量检索，封装为 tool
- 观察两个实验点（见 7. 节）：工具选择行为、检索不足时的自主重查

### 1.2 非目标（明确不做）

- 不做重排序、混合检索、chunk 策略优化等检索侧优化
- 不做流式输出、并发服务化、MCP（留给阶段 5）
- 不做结构化输出校验与重试（模型原生 function calling 已足够）

### 1.3 技术选型

| 项 | 选择 | 理由 |
|---|---|---|
| 语言 | Python 3.10+ | 生态最全，方便后续对接 LangGraph |
| LLM | OpenAI 兼容接口（`openai` SDK） | function calling 协议事实标准，可换任何兼容模型 |
| Embedding | OpenAI `text-embedding-3-small` 或本地 sentence-transformers | 可替换，接口不变 |
| 向量检索 | numpy 内存余弦相似度 | demo 数据量小（几个 md 文件），无需向量数据库；pgvector 属于"生产化存储选型"，不在本 demo 目标内，接口留好即可替换 |
| 联网搜索 | Tavily（`tavily-python`） | 专为 LLM Agent 设计的搜索 API，返回已清洗的摘要、免费额度够用；备选 `ddgs`（DuckDuckGo，免 API key）|

---

## 2. 整体架构

### 2.1 模块划分

```
mini_agent/
├── agent.py          # 核心：Agent 循环（约 80 行，本项目的灵魂）
├── llm.py            # LLM 调用封装：发消息、解析 tool_calls
├── tools/
│   ├── registry.py   # 工具注册表：名称 → (schema, handler)
│   ├── web_search.py # 联网搜索工具
│   └── rag.py       # 本地知识库检索工具（切块 + embedding + 余弦检索）
├── notes/            # 本地知识库源文件（几个 markdown）
└── main.py           # 入口：组装并运行一次对话
```

### 2.2 核心数据结构

**1. 消息列表（messages）** —— Agent 的全部记忆，就是不断变长的数组：

```python
[
    {"role": "system",    "content": "系统提示词（含工具使用倾向规则）"},
    {"role": "user",      "content": "用户问题"},
    # ↓ 循环体：以下两类消息可能重复多轮
    {"role": "assistant", "content": null, "tool_calls": [
        {"id": "call_abc", "type": "function",
         "function": {"name": "search_notes", "arguments": "{\"query\": \"...\"}"}}
    ]},
    {"role": "tool", "tool_call_id": "call_abc", "content": "工具返回结果字符串"},
]
```

**2. 工具 Schema（暴露给 LLM 的工具说明书）** —— JSON Schema 格式：

```python
{
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "检索本地知识库。优先使用本工具；",  # description 直接影响模型选对工具
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词"}
            },
            "required": ["query"],
        },
    },
}
```

**3. 工具注册表** —— Python dict，把 schema 和真实函数绑定：

```python
TOOLS = {
    "web_search":   {"schema": WEB_SEARCH_SCHEMA,   "handler": web_search},
    "search_notes": {"schema": SEARCH_NOTES_SCHEMA, "handler": search_notes},
}
```

---

## 3. Agent 核心流程（重点）

### 3.1 流程总览

```
用户 query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│ 初始化 messages = [system, user]                    │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────┐
│              ★ Agent 循环（最多 N 轮）★              │
│                                                     │
│  1. 带 messages + tools 调用 LLM                    │
│            │                                        │
│            ▼                                        │
│  2. LLM 返回：                                     │
│     ├─ 无 tool_calls ──→ 有最终答案，跳出循环       │
│     └─ 有 tool_calls ──→ 进入第 3 步                │
│            │                                        │
│            ▼                                        │
│  3. 逐个/并行执行工具，收集结果                      │
│            │                                        │
│            ▼                                        │
│  4. 把 assistant(tool_calls) + tool(结果) 追加进    │
│     messages，回到第 1 步                            │
│                                                     │
│  达到最大轮数仍未收敛 ──→ 强制终止                   │
└─────────────────────────────────────────────────────┘
    │
    ▼
输出最终答案
```

### 3.2 核心循环伪代码

```python
import asyncio

async def run_agent(user_query: str, max_turns: int = 8) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_query},
    ]

    for turn in range(max_turns):                    # 终止条件②：轮数上限，防死循环
        resp = await llm.chat(messages, tools=all_schemas())  # ① 决策：LLM 决定调什么

        if not resp.tool_calls:                       # 终止条件①：模型认为可以回答
            return resp.content                      #   无 tool_calls = 最终答案

        messages.append(resp.message)                # ② 记录：先存模型的"调用请求"

        # ③ 并行执行：同一轮的多个 tool_calls 互不依赖，用 gather 并发执行。
        #    gather 按传入顺序返回结果，保证与 tool_calls 顺序一一对应（配对靠 id，但顺序一致更稳）。
        results = await asyncio.gather(
            *(execute_tool_safe(tc) for tc in resp.tool_calls)
        )

        for tc, result in zip(resp.tool_calls, results):  # ④ 回填
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,               #    用 id 与上面的调用请求配对
                "content": result,
            })
        # ⑤ 结果已在 messages 中，下一轮 LLM 会看到它们

    return "已达最大轮数，未能得出结论。"

async def execute_tool_safe(tc) -> str:
    """执行单个工具调用；任何异常都转为错误字符串回填，不向循环层抛出。"""
    try:
        handler = TOOLS[tc.function.name]["handler"]  # 从注册表找到真实函数
        args = json.loads(tc.function.arguments)     # 参数是 JSON 字符串，需解析
        return await handler(**args)                 # handler 统一 async 签名
    except Exception as e:
        return f"工具执行出错: {e}"                   # 错误交给模型自行恢复
```

**并行的边界（重要）**：
- **同一轮内**的多个 tool_calls 互不依赖（模型发起时还看不到任何结果），可以放心并行
- **跨轮**的调用无法并行：后一轮的调用依赖前一轮结果（如先本地检索发现没有、再联网），必须等 LLM 看到结果后才能发起

### 3.3 关键设计决策

| 决策点 | 选择 | 原因 |
|---|---|---|
| 循环终止 | 双条件：无 tool_calls 或达轮数上限 | 只靠模型自觉不可靠，必须有硬上限防死循环 |
| 工具调用编排 | 完全交给 LLM | 本 demo 的观察重点；代码不写任何调度逻辑 |
| 工具报错 | 把错误信息作为 tool 结果回填给 LLM | 让模型自行调整（换参数重试/换工具/直接回答），而不是程序崩溃 |
| 同轮多调用 | `asyncio.gather` 并行执行 | 工具执行是 I/O 密集（搜索 API、embedding API），并行能显著缩短单轮耗时；同一轮调用互不依赖，可放心并发 |
| RAG 定位 | 仅是 tools 中的一员 | 检索与联网搜索平级，由模型按需选用 |

---

## 4. 工具设计

### 4.1 web_search（联网搜索）

- **输入**：`query: str`
- **输出**：`str`（前几条结果的标题+摘要拼接）
- **实现**：Tavily（`tavily-python`），备选 `ddgs`；两者都封装在同一 async 函数后，接口不变
- **注意**：搜索 API 的返回需清洗为纯文本摘要，避免把原始 JSON 塞给模型浪费 token
- **async 签名**：handler 统一为 `async def handler(**args) -> str`，便于循环层用 `asyncio.gather` 并行执行

### 4.2 search_notes（本地知识库检索，最小 Agentic RAG）

- **输入**：`query: str`
- **输出**：`str`（top-k 相关片段拼接，带来源文件名）
- **内部流程**（固定管线，无 LLM 参与优化）：

```
启动时一次性构建索引：
  notes/*.md → 按段落/固定长度切块(~300字) → 逐块 embedding → numpy 矩阵

每次调用时检索：
  query embedding → 与所有块做余弦相似度 → 取 top-k(3~5) → 拼接返回
```

- **为什么这么简陋**：检索质量优化（重排/混合检索/查询改写）不属于本 demo 目标；
  查询改写由 Agent 循环天然提供——模型发现结果不好会自行换词重查（见 7. 节实验二）

---

## 5. 系统提示词设计

```python
SYSTEM_PROMPT = """你是一个研究助手，可以调用工具来回答问题。

规则：
1. 优先使用 search_notes 检索本地知识库。
2. 本地知识库没有答案，或问题需要实时信息时，再使用 web_search。
3. 工具返回结果不足以回答时，可以更换关键词重试，或换用其他工具。
4. 信息充分后，直接给出最终答案，不要再调用工具。
"""
```

- 规则 1/2 是**工具使用倾向**，直接引导模型的工具选择顺序
- 规则 3 显式允许重查，用于观察 Agentic RAG 的自主优化行为
- 规则 4 减少不必要的多余调用

---

## 6. 错误处理

| 场景 | 处理方式 |
|---|---|
| 工具执行抛异常 | 捕获，把 `f"工具执行出错: {e}"` 作为 tool 结果回填，模型自行决定下一步 |
| `arguments` 不是合法 JSON | 同上，回填报错，模型通常会修正参数重新调用 |
| 达到最大轮数 | 返回兜底话术并记录日志 |
| 搜索 API 限流/超时 | 在工具内部捕获，返回错误字符串（同第一行） |

原则：**工具层永不 raise 到循环层**——一切错误都变成模型的"观察信息"，让模型自己恢复。

**注意**：本节不是"结构化输出校验+重试"那种独立重试机制，错误恢复同样走的是正常循环，模型可能选择重试、也可能直接回答。

---

## 6.1 LLM 层（llm.py）职责

- 封装 `chat(messages, tools)`: 调用 OpenAI 兼容接口
- 从响应中解析出 `content` 与 `tool_calls`（含 `id` / `name` / `json.loads(arguments)`）
- 注意：`tool_calls` 原始对象需保留（含 id），agent 层追加 assistant 消息时要用，用于与后续 tool 结果消息配对

---

## 7. 验证与观察点

### 7.1 基本功能验证

| 用例 | 预期行为 |
|---|---|
| 问笔记里有的内容 | 只调 `search_notes`，不联网 |
| 问实时信息 | 调 `web_search` |
| 问"A 的作者"这类本地库没有的 | 先 `search_notes` → 发现没有 → 再 `web_search`（跨轮串行） |
| 问包含两个独立子问题的复合问题 | 同一轮同时发起两个 tool_calls |
| 工具故意报错 | 模型看到错误后自行调整，不崩溃 |

---

### 7.2 实验一：工具选择行为对比

- **A 组**：系统提示词不含规则 1/2（无倾向规则）
- **B 组**：含规则 1/2
- **对比**：同一批问题下，模型调用工具的顺序与频率差异

- **预期**：A 组模型可能两个工具同时调用（广撒网），B 组倾向于先本地后联网的串行调用。

---

### 7.3 实验二：Agentic RAG 自主重查

- 在 `search_notes` 中临时屏蔽某关键词，让第一次检索必然失败
- **观察**：模型是否会换关键词再次调用 `search_notes`（跨轮），而非直接回答"找不到"

- **预期**：系统提示词规则 3 允许重查，模型大概率会重试 1~2 次，之后再联网或直接回答。

---

### 7.4 关键日志

打印每轮的决策日志，用于第 7 章观察：

```
[Turn 1] LLM 决定调用: search_notes(query="...")
[Turn 1] search_notes → "共找到 3 条相关片段..."
[Turn 2] LLM 决定调用: web_search(query="...)
[Turn 7] 达到最大轮数，强制终止
```

---

