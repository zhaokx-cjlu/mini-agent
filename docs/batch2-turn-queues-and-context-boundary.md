# 批次二：turn/run 双层循环、插话队列、abort 与上下文边界

依据：`agent.py`（`AgentSession`）、`queues.py`、`messages.py`、`events.py`，对照 pi 仓库 `packages/agent/src/agent-loop.ts`、`agent.ts`、`packages/ai/src/types.ts` 与 `pi/docs/agent-study/03~04` 篇。行号会漂移，下面一律用「文件 → 函数/类」定位。

**本批范围说明**：你点名的四项里，**4（content/details/isError）和 6（并行三段式）已在批次一落地**，本批做了回归复核（`examples/verify_batch2.py` 场景 7）并补齐教学说明；真正新增的是 **7（双层循环 + steering/follow-up + abort）** 和 **8（两层消息类型 + transformContext/convertToLlm 边界）**。项目已从 `mini_agent` 迁到 `mini-agent`，代码、依赖、git 历史都已在新路径可用。

一句话概括：**循环从「一个函数里的一层 for」变成「一个对象里的双层 while」，并在调模型前多了一道唯一的转换边界。**

---

## 1. 设计原理

### 1.1 运行中用户插话，消息该在哪一帧进入上下文（功能 7）

**问题**：agent 跑了 30 秒，用户发现方向错了，发一句「改用 pnpm」。三个选项都不好：

- 立刻插进 messages：可能落在 assistant 的 toolCall 和它的 toolResult 之间，provider 重放时直接拒绝（工具结果必须紧跟调用请求）；
- 丢弃：用户输入不能丢；
- 等整个任务跑完：太晚，模型已经沿着错方向又跑了好几轮。

**两种意图要分开**：steering（纠偏，越快越好）在当前这批工具执行完之后、下一次调模型之前；follow-up（追加任务，比如「顺便更新 README」）等当前任务完全结束。

**解法**：两条队列 + **只在 turn 边界注入**（工具批次之后、模型调用之前）。为什么不在流式输出中途打断：工具可能有副作用，打到一半的状态比跑完更糟。Pi 的选择是「让这一批跑完，但不让模型再基于旧方向继续推理」。

### 1.2 为什么要双层循环

原来 `for turn in range(max_turns)` 只有一个终止条件：模型不再调工具。引入队列后，「循环继续」有了三个来源：有 tool_calls、有 steering、有 follow-up。三者的检查时机不同，于是自然分层：

```
run（一次 prompt 引发的全部 turn）
  └─ turn（一次模型调用 + 它引发的全部工具执行）
```

- **内层 while**：`has_more_tool_calls or pending` → turn 是否继续；
- **外层 while**：内层退出后才查 follow-up，有就带着新消息重进内层；
- **优先级**：steering > follow-up。只要还有工具或 steering，follow-up 根本不会被检查。

`max_turns` 现在是**跨整个 run 累计**的硬上限，防止 follow-up 无限排队导致死循环。

### 1.3 abort 到底中止什么

`session.abort()` 只置一个标志，循环在三个点检查：调模型前、工具执行前、turn 结束后。语义与 pi 一致：

- 中止当前 run，**不清队列**（队列里的用户输入下次 `run()` 启动时仍会被 drain）；
- 已发出但没执行的 toolCall 要**补一条「调用被中止，该工具未执行」的占位结果**（`_fill_aborted_tool_results`），否则 transcript 里出现孤儿 toolCall，恢复会话时 provider 会拒绝重放；
- `stop_reason="aborted"` 是模型调用层被中止的信号，循环同样硬退出。

### 1.4 应用里的消息种类，比模型能懂的多（功能 8）

**问题 A**：LLM 只认四种角色（本 demo 沿用 OpenAI 命名 `system/user/assistant/tool`，pi 把工具结果叫 `toolResult`）。但应用里还有 UI 状态、扩展注入的补充说明、以及将来批次三的压缩摘要。全塞进「发给模型的消息」会让类型变成大杂烩。

**问题 B**：发给模型的上下文 ≠ 应用内部保存的历史。压缩、裁剪、隐藏工具声明都是「改请求，不改历史」，历史必须完整可回看。

**解法**（与 pi 同构）：

```
AgentMessage[]  ──transform_context──▶ AgentMessage[]  ──convert_to_llm──▶ LLM Message[]
                 （裁剪/压缩/投影，仍用应用类型）        （改类型：自定义 role → user 文本或丢弃）
```

这是循环和模型之间**唯一**的边界。循环、队列、事件、未来的持久化都只认应用内部消息。前端类比：`transform_context` 是 selector，`convert_to_llm` 是 DTO 序列化，模型请求是最终 payload。

---

## 2. 架构位置与双层循环骨架

```
main.py / 验证脚本
  └─ agent.run_agent(...)                 兼容包装：建一个 AgentSession 并 run 一次
       └─ agent.AgentSession
            ├─ messages            应用内部历史（跨 run 保留 → 多轮对话记忆）
            ├─ _steering / _follow_up   queues.PendingMessageQueue
            ├─ steer() / follow_up() / abort() / inject()   同步 API，可在 run 进行中调用
            └─ run()               双层 while；每次调模型前走 _call_llm 唯一边界
                 ├─ messages.build_llm_messages → messages.default_convert_to_llm
                 ├─ llm.chat（StreamFn）
                 └─ _execute_tools（批次一的三段式）
```

去掉事件和 abort 检查后的骨架（`agent.py` → `AgentSession.run`）：

```python
while True:                                  # 外层：run（follow-up 决定）
    while has_more_tool_calls or pending:     # 内层：turn（工具 + steering 决定）
        resp = await self._call_llm(turn)     # 唯一边界：transform → convert → chat
        if resp.tool_calls:
            has_more_tool_calls = await self._execute_tools(resp, turn) > 0
        else:
            has_more_tool_calls = False
        pending = await self._drain(self._steering, "steering", turn)   # ★ turn 边界
    follow = await self._drain(self._follow_up, "follow_up", turn)      # ★ 任务结束才查
    if follow:
        pending = follow
        has_more_tool_calls = True
        continue
    break
```

---

## 3. 重点代码定位表

| 文件 → 定位 | 看什么 | pi 对应 |
|---|---|---|
| `agent.py` → `AgentSession` | ★ 状态、两条队列、abort 标志、可注入接口；为什么需要对象而非函数 | `agent/src/agent.ts` Agent 类 |
| `agent.py` → `AgentSession.run` | ★ 双层 while、turn 边界、steering 优先、max_turns 跨 run 累计 | `agent-loop.ts` runLoop (`:172`) |
| `agent.py` → `_drain` | 唯一的消息注入点：取队列 → append 历史 → 发事件 | `agent-loop.ts` 三个 drain 点 (`:185/:213/:304`) |
| `agent.py` → `_abort_if_needed` / `_fill_aborted_tool_results` | abort 不清队列、补占位 toolResult 保证 transcript 合法 | `agent.ts` abort()、`agent-loop.ts` prepareToolCall |
| `agent.py` → `_call_llm` | ★ 功能 8 唯一边界的调用位置 + `context_built` 事件 | `agent-loop.ts:397-406` |
| `agent.py` → `_execute_tools` | 功能 6 三段式 + 功能 4 结构化结果（批次一代码，本批只搬家） | `agent-loop.ts:592` |
| `queues.py` → `PendingMessageQueue` | ★ `peek` / `drain` / `clear` 与 `one-at-a-time` / `all` 两种模式 | `agent.ts:151` |
| `messages.py` → `default_convert_to_llm` | ★ 四种标准角色原样、status 丢弃、summary/note/custom 转 user 文本、未知 role 抛错 | `coding-agent/src/core/messages.ts:157` |
| `messages.py` → `build_llm_messages` | 先 transform 再 convert，返回投影供事件观测 | `types.ts` 两个钩子定义 |
| `events.py` → `log_subscriber` | 新增 `queue_drained` / `context_built` 的可读输出 | `agent/src/types.ts` AgentEvent |

---

## 4. 关键代码讲评

### 4.1 队列实现就是 20 行（`queues.py`）

```python
def peek(self):
    if self.mode == "all": return list(self._messages)
    first = self._messages[0] if self._messages else None
    return [first] if first else []
def drain(self):
    drained = self.peek()
    self._messages = self._messages[len(drained):]
    return drained
```

`one-at-a-time`（pi 默认）让连发的三条插话分三个 turn 依次被看到，每条都能影响后续处理；`all` 实现更简单但多条 steering 可能互相覆盖。`clear()` 单独存在，是因为**abort 不能顺手清队列**——中止 run 和丢弃用户输入是两件事，该由调用方显式决定。

### 4.2 注入点只有一个（`agent.py` → `_drain`）

```python
msgs = queue.drain()
for msg in msgs:
    self.messages.append(msg)
    await self._emit_user_message(msg, turn)
```

调用位置决定语义：启动时查一次 steering（用户可能在等待启动时就输入了）、每个 turn 结束后查 steering、内层退出后才查 follow-up。`runLoop` 本身不知道队列实现，只看到两个回调——这是 pi 让循环可独立测试的做法；本 demo 直接让 `run()` 调 `_drain`，语义等价但少一层抽象。

### 4.3 边界只有一个（`agent.py` → `_call_llm`）

```python
projected, llm_messages = build_llm_messages(
    self.messages, self.transform_context, self.convert_to_llm
)
await self.bus.emit(AgentEvent("context_built", turn, {...}))
return await self.chat(llm_messages, all_schemas())
```

`context_built` 事件把「内部几条 → 投影几条 → 发送几条、什么角色」暴露出来，压缩/裁剪是否生效一眼可见，不用打断点看 chat 参数。这也是批次一事件流设计的直接收益。

`default_convert_to_llm` 里对未知 role 抛 `UnknownMessageRole`，等价于 pi 的 `const _exhaustiveCheck: never = m`：加了新消息类型却忘了处理，应该**开发期立刻报错**，而不是悄悄丢进上下文或消失。

### 4.4 abort 的占位结果

```python
for call in last_assistant.get("tool_calls", []):
    if call_id not in answered:
        result = ToolResult.error("调用被中止，该工具未执行。", stage="aborted")
        self.messages.append(result.to_message(call_id))
```

这条容易被忽略：工具没执行 ≠ 不用回填。消息协议要求 toolCall 后面跟 toolResult，孤儿 toolCall 会让恢复会话时 provider 拒绝重放。错误也要编码成数据，和批次一的 `is_error` 一脉相承。

---

## 5. 批次二新增的事件

| type | 何时发 | data 主要字段 |
|---|---|---|
| `queue_drained` | 队列在允许的检查点被取空 | `queue`(`steering`/`follow_up`), `count`, `contents` |
| `context_built` | transform/convert 边界完成 | `before`, `projected`, `after`, `roles` |
| `message_end`（扩展） | 现在也发 user 消息（初始问题、注入的插话） | `role`, `content`, `tool_calls` |
| `agent_end`（扩展） | reason 新增 `aborted` | `reason`, `error_message` |

pi 用「UI 文本镜像 + `message_start` 同步」显示排队中的消息；本 demo 用 `queue_drained` 事件替代，够观察、够断言。

---

## 6. 与 pi 的对照：刻意简化了什么

| pi 有，本批没做 | 原因 |
|---|---|
| `agentLoop`（无状态函数）与 `Agent`（有状态类）两套 API | 一个 `AgentSession` + 一个 `run_agent` 包装够用 |
| `prepareNextTurn` 后再查一次 steering、`one-at-a-time` 防重复 drain 的 `skipInitialSteeringPoll` | 三个 drain 点里只保留最核心的两个 + 启动时一次 |
| `continue()` 在 assistant 尾巴时的三级队列回退 | `session.run()` 天然会在启动时 drain 队列，不需要额外 API |
| `AgentMessage` 的 declaration merging 跨包扩展、system 消息 `sections` / `toolsAdded` 补丁 | Python 里直接定义 role 联合 + 字典；中途开关工具的需求还没出现 |
| `transformContext` 允许异步、带 signal；`convertToLlm` 的 provider 折叠层 | 单 provider、本地历史，同步函数足够 |
| 会话持久化（JSONL 树）、压缩摘要 entry | 后续批次；本批的 `messages` 和 `transform_context` 已经把地基铺好 |

---

## 7. 值得执行感受的用例

### 7.1 主脚本（免 API key、免联网）

```bash
cd /Users/zkx/Desktop/wyb-workspace/mini-agent
.venv/bin/python examples/verify_batch2.py   # 7 个场景
.venv/bin/python examples/verify_batch1.py   # 批次一 6 个场景回归
```

| 场景 | 你会感受到什么 |
|---|---|
| 1 steering 边界 | `queue_drained` 夹在 `turn_end` 与下一次 `turn_start` 之间；第 2 轮模型收到的消息里，插话在所有 toolResult **之后**（顺序合法性） |
| 2 follow-up 与优先级 | 模型第一轮就答完，follow-up 触发第二个 turn；同时排 steering 和 follow-up 时，后者要等内层完全退出 |
| 3 队列模式 | `one-at-a-time` 下连发两条插话分两个 turn 注入；改成 `all` 后一次全给 |
| 4 abort | 工具一个没跑、进程没崩、`agent_end(aborted)`、**队列仍有 1 条**；未执行的 toolCall 补了占位结果；再 `run("继续")` 时插话被 drain |
| 5 两层消息类型 | `status` 不进上下文；`summary` 变成带固定前后缀的 user 文本；`note` 带 `[补充上下文]`；未知 role 触发穷尽检查 |
| 6 transform_context | 请求被裁成 `[system, user]`，而 `session.messages` 一字未改——「改投影不改历史」 |
| 7 功能 4/6 复核 | 两个 tool_calls 的准备/事件/回填都按源序；`tool_call_id` 配对；after 改写进 content，details 只在事件里 |

**建议动手改三处再跑**：把场景 1 的 `sess.steer(...)` 时机改到「工具执行过程中」（在 stub handler 里调用），观察注入点是否仍在 turn 边界；给 `messages.default_convert_to_llm` 加一个新 role（比如 `plan`）并写断言；把场景 6 的 `trim` 换成「把历史压成一条 summary 消息」，这就是压缩的雏形。

### 7.2 配 key 后的真实对照（可选）

```bash
.venv/bin/python main.py "笔记里 Agent 的终止条件是什么"   # 看 context_built 事件
XING_API_KEY=wrong .venv/bin/python main.py "你好"          # 仍是 error 而非 traceback
```

想真实感受插话，需要交互式入口（`main.py` 目前是一次性输入）。可以在 REPL 里自己写几行：

```python
import asyncio
from agent import AgentSession
s = AgentSession()
task = asyncio.create_task(s.run("查一下笔记里 RAG 的取舍"))
s.steer("顺便说明它和 Agentic RAG 的区别")   # run 进行中调用
print(asyncio.run(_await(task)))             # 用 await task 收结果即可
```

更简单的写法是在 async 函数里 `await asyncio.gather(s.run(...), later_steer())`，让 `later_steer` 稍微延后入队——观察日志里 `queue_drained` 出现在第几个 turn。

---

## 8. 学习深度

**必须掌握**
- turn = 一次模型响应 + 其工具执行；run = 若干 turn；内外两层各自的继续条件。
- 用户消息只在 turn 边界注入，原因是消息顺序合法性，不是性能优化。
- steering 与 follow-up 的意图差异和优先级；abort 不清队列。
- 两层消息类型；`transform_context`（改内容）在 `convert_to_llm`（改类型）之前；这是唯一边界。
- 「改投影不改历史」是后面做压缩的前提。

**需要理解**
- `one-at-a-time` vs `all` 的行为差异。
- 未知 role 的穷尽检查等价于 TS 的 `never` 检查。
- abort 时补占位 toolResult 的协议原因。
- 循环通过事件暴露 `context_built` / `queue_drained`，状态可观测而不必读 chat 参数。

**可跳过**
- `PendingMessageQueue` 的切片实现细节。
- `queued_steering` 只读属性与 pi 的 UI 文本镜像差异。
- `ChatWithSideEffect` 这类测试替身的写法（脚本里看懂即可）。

---

## 9. 自检问题

1. 为什么 steering 不在 `message_end`（assistant 流完）时注入，而要等工具批次结束？
2. 两条 follow-up 排队，模型第一次看到的是一条还是两条？默认模式改成 `all` 呢？
3. abort 后立刻重放会话，为什么会需要一条「该工具未执行」的 toolResult？
4. `status` 和 `summary` 都进了 `session.messages`，为什么模型只看到后者？
5. `transform_context` 返回的新列表被修改了，会影响 `session.messages` 吗？为什么这件事重要？
6. 如果将来做压缩，摘要应该以什么角色、经哪个函数进入模型上下文？

（答案都能在上面的定位表里找到对应代码；第 6 题正好是下一批的入口。）
