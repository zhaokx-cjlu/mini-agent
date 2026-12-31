# 批次一：StreamFn 契约、事件流、工具执行契约

依据：`agent.py` / `llm.py` / `events.py` / `tools/contract.py`，对照 pi 仓库 `packages/agent/src/agent-loop.ts`、`packages/ai/src/utils/validation.ts` 与 `pi/docs/agent-study/01~02` 篇。行号会漂移，下面一律用「文件 → 函数/类」定位。

一句话概括：**循环骨架一行没改（还是决策 → 记录 → 执行 → 回填 → 循环），改的全是循环与外界的四个接口。**

---

## 1. 设计原理：四个问题，四个解法

### 1.1 模型调用失败怎么办

**问题**：原来 `llm.chat()` 直接 `await _client.chat.completions.create(...)`。鉴权失败、限流、断网都会把异常抛进 `run_agent`，进程直接崩，日志里只有一段堆栈。

**例子**：`XING_API_KEY` 过期 → `AuthenticationError` 冒到 `main.py` → 整个 run 没了。但正确的行为应该是「把失败当数据告诉上层」，而不是让控制流断裂。

**解法（StreamFn 契约）**：`chat()` 永远返回 `LLMResponse`，失败时是 `stop_reason="error"` + `error_message`。循环只看一个字段就收工。这与 pi 的 `StreamFn` 约定完全一致："Must not throw ... failures must be encoded in the returned stream ... with stopReason error or aborted"。

前端类比：不是一个会 reject 的 Promise，而是一个 `Result<T, E>` / `stopReason` 联合类型，状态机只有一条失败分支要处理。

### 1.2 循环怎么同时喂饱日志、UI、会话、成本统计

**问题**：原来循环里到处是 `print`。将来加流式输出、TUI、JSONL 落盘、token 统计，每加一个就往 `run_agent` 里塞一段，循环会迅速变成杂物间。

**解法（事件流 + reducer 思路）**：循环只 `await bus.emit(event)`；日志订阅者、测试收集器、未来的持久化都是订阅者。`EventBus.history` 是完整事件序列，当前状态可以纯函数式地由它推导。

**关键区分**（面试常问）：`toolResult` 是**消息**，要进 messages、要持久化、要重发；`message_update` / `tool_execution_start` 这类是**事件**，只给渲染和观测，不进上下文。本 demo 的 `message_end` 事件只是通知，真正进上下文的仍是 `messages.append(resp.message)`。

### 1.3 模型给的参数不可信

**问题**：模型输出的是 JSON 字符串，可能缺字段、类型写成字符串、甚至被截断成半截 JSON。原来 `json.loads` 后直接 `handler(**args)`，错误只能变成一句含糊的「工具执行出错」。

**例子**：`search_notes({"query": {"a": 1}})` → TypeError → 模型只看到「出错」，不知道错在 `query`、也不知道自己传了什么，下一轮大概率原样再错一次。

**解法**：执行前 `validate_arguments(schema, args)`（带 coerce 的最小校验器），失败文本带**字段路径 + 期望类型 + 原始参数**；工具结果结构化成 `ToolResult(content, is_error, details)`。任何失败都成为一条 `is_error=True` 的 tool 消息回给模型，由模型自行修正。

`content` 给模型，`details` 给 UI/日志（如 `stage="validate"`），后者**不进上下文**——这是排查问题的便宜手段，也是 pi 的 `AgentToolResult` 同款设计。

### 1.4 权限 / 人工批准 / 结果脱敏放哪

**解法**：`Hooks.before_tool_call` 与 `Hooks.after_tool_call` 挂在**循环层**。工具函数完全不知道权限系统的存在，所以：

- 拦截（`before` 返回原因字符串）→ 变成错误 toolResult，模型可以换工具或向用户要授权；
- 改写（`after` 返回新 `ToolResult`）→ 脱敏、截断、加标记，不动 handler；
- 这两个点就是 TODOLIST 里 human-in-the-loop 和权限校验钩子的**统一入口**，将来接 LangGraph 的 `interrupt` 也是替换钩子实现，不动循环。

### 1.5 附带修掉的两个正确性细节

- **并行三段式**：顺序准备（解析/校验/钩子）→ `asyncio.gather` 并发执行 → 按 `resp.tool_calls` 源序发事件和追加 tool 消息。准备阶段串行的原因是权限确认不能并发弹；结果按源序的原因是有 provider 会校验 toolCall/toolResult 顺序。
- **`stop_reason == "length"`**：输出被截断时，provider 可能「抢救解析」出合法但残缺的参数 JSON，执行它比不执行更危险，所以整批工具调用一律变成错误结果、一个都不跑（pi `agent-loop.ts:488` 同款决策）。

---

## 2. 架构位置与一次 turn 的时序

```
main.py
  └─ agent.run_agent(chat=..., hooks=..., events=...)      ← 三个可注入接口
       ├─ llm.chat                StreamFn：只负责"调一次模型"，失败编码进 stop_reason
       ├─ events.EventBus         循环 emit，订阅者消费
       └─ tools.contract          参数校验 + ToolResult + to_message
            └─ tools.registry.TOOLS[name]["handler"]       真正的工具函数
```

一次带工具调用的 turn，事件顺序（可在验证脚本场景 1 里亲眼看到）：

```
run_start
turn_start
message_end(assistant, tool_calls=[...])
tool_execution_start × N        ← 顺序准备阶段，逐个发
tool_execution_end   × N        ← 并发执行完，按源序发
turn_end(tool_results=N)
（下一轮）turn_start → message_end(assistant 文本)
agent_end(reason="stop")
```

失败路径：`turn_start → agent_end(reason="error", error_message=...)`，不发任何工具事件。

---

## 3. 重点代码定位表

| 文件 → 定位 | 看什么 | pi 对应 |
|---|---|---|
| `llm.py` → `LLMResponse` / `_error_response` / `chat` | ★ StreamFn 契约：`stop_reason` 五态、异常统一转返回值、`finish_reason=length` 标记 | `agent/src/types.ts` StreamFn、`ai/src/types.ts` StopReason |
| `events.py` → `AgentEvent` / `EventBus.emit` / `log_subscriber` | ★ 只 push 的事件流、串行 await 订阅者、`history` 可重放 | `ai/src/utils/event-stream.ts`、`agent.ts` processEvents |
| `tools/contract.py` → `validate_arguments` / `_coerce` | ★ 先强转再校验、错误带字段路径 + 原始参数 | `ai/src/utils/validation.ts` |
| `tools/contract.py` → `ToolResult` / `to_message` | content 给模型、details 给 UI、is_error 显式标记、tool_call_id 配对 | `agent/src/types.ts` AgentToolResult |
| `agent.py` → `Hooks` | ★ 两个拦截点挂在循环层 | beforeToolCall / afterToolCall |
| `agent.py` → `prepare_tool_call` | 四种「短路」：JSON 解析失败 / 未知工具 / 校验失败 / 钩子拦截 | `agent-loop.ts` prepareToolCall 的 tagged union |
| `agent.py` → `run_agent` 的 `truncated` 分支与三段式 | 整批不执行、顺序准备 / 并发执行 / 源序回填 | `agent-loop.ts:488`、`:592` |
| `examples/verify_batch1.py` → `FakeChat` / `install_stub_tools` | 免 API key 的脚本化假 LLM，记录每轮 messages | `ai/src/providers/faux.ts` |

---

## 4. 关键代码讲评

### 4.1 失败只是一条数据（`llm.py` → `chat`）

```python
try:
    resp = await _client.chat.completions.create(...)
except Exception as e:
    return _error_response(f"{type(e).__name__}: {e}")
```

循环里对应的唯一分支：

```python
if resp.stop_reason in ("error", "aborted"):
    await bus.emit(AgentEvent("agent_end", turn, {...}))
    return f"模型调用失败（{resp.stop_reason}）：{resp.error_message}"
```

**取舍**：pi 把失败做成一条 assistant 消息留在 transcript 里（历史完整可重放）；本 demo 不写进上下文，只作为事件 + 返回值。理由：当前没有会话持久化，把错误说明留在 messages 里会被后续轮次误当成模型的发言。等批次二做 JSONL 会话时再补齐这条。

### 4.2 参数校验的错误文本是给模型看的（`tools/contract.py` → `format_error`）

```
工具 "search_notes" 参数校验失败
  - query: 期望 string，实际收到 dict ({'a': 1})

收到的原始参数：
{"query": {"a": 1}}
```

注意它**不是**给人看的报错，是给下一轮模型的「观察信息」。所以必须带字段路径和原始值。coerce 则相反：模型把 `123` 写成数字时直接修成 `"123"`，不浪费一整轮重试。`_coerce` 里的类型分支不值得背，知道「执行前有一层可替换的校验器，生产换 pydantic」就够。

### 4.3 准备与执行分离（`agent.py` → `prepare_tool_call` / `_run_prepared`）

```python
prepared.append((tc, args, immediate))          # 第一遍：串行，决定"能不能跑"
results = await asyncio.gather(*(_run_prepared(p) for p in prepared))  # 第二遍：并发跑
for (tc, _), result in zip(prepared, results):  # 第三遍：按源序落结果
```

`immediate` 非空的调用根本不进 gather 的 await 分支（协程里立刻 return），所以「被拦截」和「真执行」对循环来说形状完全一样。这是 tagged union 在 Python 里的最简写法，对应 pi 的 `PreparedToolCall | ImmediateToolCallOutcome`。

### 4.4 事件携带 details，消息不携带（`agent.py` → `tool_execution_end`）

```python
await bus.emit(AgentEvent("tool_execution_end", turn, {
    "name": ..., "is_error": result.is_error,
    "content": result.content, "details": result.details,
}))
messages.append(result.to_message(tc.id))   # 只有 content 进上下文
```

场景 4 会让你亲眼看到：事件里有 `rewritten: True`，模型的 messages 里没有。

---

## 5. 事件表

| type | 何时发 | data 主要字段 | 谁会关心 |
|---|---|---|---|
| `run_start` | run 开始 | `query` | 日志、会话头 |
| `turn_start` | 每次调模型前 | — | 日志、计时 |
| `message_end` | 拿到完整 assistant 消息 | `content`, `tool_calls` | 未来：持久化（pi 就在 message_end 落盘） |
| `tool_execution_start` | 准备完成、执行前 | `name`, `arguments` | UI 转圈、审计 |
| `tool_execution_end` | 结果确定后 | `name`, `is_error`, `content`, `details` | 日志、eval、成本统计 |
| `turn_end` | 一轮工具结果全部回填 | `tool_results` | 评估脚本 |
| `agent_end` | run 结束 | `reason`(`stop`/`error`/`aborted`/`max_turns`), `error_message` | 上层收尾 |

---

## 6. 与 pi 的对照：刻意简化了什么

| pi 有，本批没做 | 原因 |
|---|---|
| `agentLoop`（无状态函数）与 `Agent`（有状态类）两套 API | Mini-Agent 一个 `run_agent` 够用 |
| 流式增量事件 `text_delta` / `toolcall_delta` | 本 demo 还不做流式输出（P2）；事件类型先留位置 |
| `transformContext` / `convertToLlm` 边界、自定义消息类型 | 批次二做压缩/会话时再引入，避免提前抽象 |
| `afterToolCall` 的字段级覆盖、`structuredContent`、`terminate`、`executionMode` | 大型产品才需要，见 agent-study 02 篇 |
| steering / follow-up 队列、abort | 批次一后续的批次；`aborted` 状态位已预留 |
| 多 provider 统一 API | 只接一家 OpenAI 兼容接口，接口形状留好即可 |

---

## 7. 值得执行感受的用例

### 7.1 免 API key、免联网（推荐先跑）

```bash
cd /Users/zkx/Desktop/wyb-workspace/mini-agent
.venv/bin/python examples/verify_batch1.py
```

六个场景，每个都会打印中文日志、事件序列、以及「模型下一轮实际看到了什么」：

| 场景 | 你会感受到什么 |
|---|---|
| 1 正常两轮 | 完整事件序列 `run_start → ... → agent_end`；`tool_call_id=call_1` 的配对；日志只是订阅者 |
| 2 参数校验 | 错误全文带字段路径 + 原始参数；下一轮模型「修正」参数后成功；`is_error`/`stage=validate`；coerce 把 `123` 修成 `"123"` |
| 3 before 拦截 | 高危工具被拦但循环不中断，模型看到原因后自己换工具（HITL 的最小形态） |
| 4 after 改写 | `[after 改写]` 出现在模型上下文，`rewritten` 只出现在事件 details 里 |
| 5 length 截断 | 残缺 JSON 一个工具都没执行，错误原因回给模型 |
| 6 失败编码 | 429/断网/缺 key 都变成 `stop_reason=error`，没有堆栈、进程不崩 |

**建议动手改两处再跑一次**，感受会深很多：把 `log_subscriber` 换成自己写的订阅者只打印 `tool_execution_end`；把场景 3 的拦截条件改成按参数值判断（模拟参数级权限）。

### 7.2 配了 key 之后的真实用例（可选）

```bash
# ① 看真实模型下的事件日志（本地知识库命中，应只调 search_notes）
.venv/bin/python main.py "笔记里 Agent 的终止条件是什么"

# ② 故意不配 TAVILY_API_KEY，问实时信息：观察 web_search 的错误 toolResult
#    如何被模型看到、它是否降级为"直接回答/换工具"
.venv/bin/python main.py "今天有什么 AI 新闻"

# ③ 把 XING_API_KEY 设成一个错值再跑：应该只看到
#    "Agent 结束: error — ..."，而不是一屏 traceback
XING_API_KEY=wrong .venv/bin/python main.py "你好"
```

这三个正好对应 DESIGN.md 第 7 章的验证用例，现在日志更结构化了，可以对照着看「工具选择行为」有没有被工程层改动影响（结论应该是没有：循环骨架未变）。

---

## 8. 学习深度

**必须掌握**
- `StreamFn` 契约：失败编码进数据，循环只认 `stop_reason`。
- 失败是 `is_error` 的 toolResult（消息），事件只是通知；两者受众不同。
- 工具参数是不可信输入；校验错误要带字段路径和原始值才能自我修正。
- 钩子挂在循环层，工具函数不感知权限。
- 并行三段式的三个「为什么」：钩子串行、execute 并发、结果按源序。

**需要理解**
- `ToolResult.content` / `details` 分两套受众。
- `length` 截断时整批不执行。
- 事件流 + `history` 与前端 reducer/store 的同构关系。

**可跳过**
- `_coerce` 各类型分支、手写校验器的实现细节（生产换 pydantic）。
- `EventBus` 里 `inspect.isawaitable` 的同步/异步兼容写法。
- `execute_tool_safe` 兼容旧入口的薄封装。

---

## 9. 自检问题

1. 为什么 `tool_result` 要进 messages 而 `tool_execution_end` 不进？
2. 模型传了不存在的工具名，循环会崩吗？错误文本里为什么要列出可用工具？
3. `stop_reason="length"` 且带 toolCall 时，为什么一个工具都不能执行？
4. 准备阶段为什么必须串行？如果两个 `write` 同一文件类工具并发，冲突该在哪一层解决？
5. `after_tool_call` 改写了 `details` 会不会影响模型下一轮看到的内容？
6. 如果要把「暂停等人工批准」接进来，应该改循环、改工具，还是改钩子？

（答案都能在上面的定位表里找到对应代码。）
