"""★ Agent 核心循环 —— 整个项目最核心的文件。

Agent 的"自主性"完全来自这个循环：LLM 决定调什么工具、何时停止，
代码本身不写任何工具调度逻辑。所有 Agent 框架本质上都是对这段循环的封装。

循环五步（对应下方 ★ 标注）：
  ① 决策：带 messages + tools 调用 LLM
  ② 记录：把模型的工具调用请求（assistant 消息）追加进 messages
  ③ 执行：同一轮的多个 tool_calls 互不依赖，用 asyncio.gather 并行执行
  ④ 回填：把每个工具结果作为 tool 消息追加进 messages
  ⑤ 循环：回到 ①，直到模型给出最终答案或达到轮数上限

批次一（保留五步骨架，补齐循环与外界的接口）：
  1. chat 是可注入的 StreamFn：失败编码成 stop_reason，不抛异常（llm.py）
  2. 循环只 emit 事件，日志/测试/未来的 UI 都是订阅者（events.py）
  3. 工具调用走统一契约：校验 → before 钩子 → execute → after 钩子 → 结构化结果
     （tools/contract.py，功能 4 的 content/details/isError 也在这里）
  4. 并行三段式：顺序准备 / 并发执行 / 源序落结果（功能 6）

★ 批次二（功能 7、8）：
  7. `AgentSession` 持有状态、两条队列和 abort 标志；`run()` 是**双层循环**：
     内层 turn 由「有无 tool_calls + steering 队列」决定，外层 run 由 follow-up 队列决定。
     用户消息只在 **turn 边界**注入，绝不插在 toolCall 与 toolResult 之间。
  8. 两层消息类型 + 唯一边界：`transform_context`（改内容）→ `convert_to_llm`（改类型）
     → chat（messages.py）。循环/队列/事件只认应用内部消息，发给模型的只是历史的一次投影。

教学文档：docs/batch1-stream-events-and-tool-contract.md
          docs/batch2-turn-queues-and-context-boundary.md
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Awaitable, Callable

import llm
from events import AgentEvent, EventBus, log_subscriber
from messages import ConvertToLlm, TransformContext, build_llm_messages
from queues import PendingMessageQueue, QueueMode
from session_store import SessionManager
from tools.contract import ToolResult, ValidationError, format_error, validate_arguments
from tools.registry import TOOLS, all_schemas, get_tool

# 系统提示词中的规则直接影响模型的工具选择行为（可对照实验一增删规则 1/2）
SYSTEM_PROMPT = """你是一个研究助手，可以调用工具来回答问题。

规则：
1. 优先使用 search_notes 检索本地知识库。
2. 本地知识库没有答案，或问题需要实时信息时，再使用 web_search。
3. 工具返回结果不足以回答时，可以更换关键词重试，或换用其他工具。
4. 信息充分后，直接给出最终答案，不要再调用工具。"""

MAX_TURNS = 8  # 硬上限：跨整个 run 累计的 turn 数，防死循环（也防 follow-up 无限排队）

# 可注入的"调一次模型"函数（pi 叫 StreamFn）。测试时换成脚本化假 LLM 即可零成本验证循环。
ChatFn = Callable[[list[dict], list[dict] | None], Awaitable[llm.LLMResponse]]


@dataclass
class Hooks:
    """★ 工具执行的两个拦截点（对应 pi 的 beforeToolCall / afterToolCall）。

    钩子挂在**循环层**，工具函数自身完全不知道权限检查、人工批准、日志的存在：
    这是后续做 human-in-the-loop、工具白名单、参数审计的唯一切入点。

    - before_tool_call(tool_call, args) -> None 放行 / str 拦截原因
      拦截原因会变成一条 is_error 的 toolResult，模型下一轮看得到，可自行换工具或解释。
    - after_tool_call(tool_call, result) -> ToolResult
      可改写结果（脱敏、截断、加标记）。注意是**整体替换**，不是深合并。
    """

    before_tool_call: Callable[[llm.ToolCall, dict], str | None] | None = None
    after_tool_call: Callable[[llm.ToolCall, ToolResult], ToolResult] | None = None


def prepare_tool_call(
    tc: llm.ToolCall, hooks: Hooks | None
) -> tuple[dict | None, ToolResult | None]:
    """★ 准备阶段（串行，功能 6 的第一段）：解析 → 找工具 → 校验 → before 钩子。

    返回 `(args, immediate)`：
    - `immediate` 不为空 = 不用执行了，这就是本调用的结果（四种"短路"之一）；
      用 tagged union 式的返回值让"执行"和"不执行"走同一条结果通道（pi 的 PreparedToolCall）。
    - 本阶段必须**逐调用串行**：before 钩子将来可能弹人工确认框，并发弹两个会乱。

    设计原则：任何异常都不向循环层抛，一律变成错误 ToolResult 回填给模型。
    """
    name = tc.function.name
    raw = tc.function.arguments

    # ① 参数是 JSON 字符串，需解析；模型偶尔输出半截 JSON
    try:
        raw_args = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        return None, ToolResult.error(
            format_error(f'工具 "{name}" 的参数不是合法 JSON', [str(e)], raw), stage="parse"
        )

    # ② 工具名也可能幻觉；把可用工具列进错误文本，模型能直接改对
    tool = get_tool(name)
    if tool is None:
        return None, ToolResult.error(
            format_error("工具不存在", [f"未知工具 {name}，可用工具：{', '.join(TOOLS)}"], raw_args),
            stage="unknown_tool",
        )

    # ③ 校验 + 类型强转（带字段路径和原始参数的错误文本，模型可据此自我修正）
    try:
        args = validate_arguments(tool["schema"], raw_args)
    except ValidationError as e:
        return None, ToolResult.error(str(e), stage="validate")

    # ④ 拦截点：权限 / 人工批准 / 审计都挂这里
    if hooks and hooks.before_tool_call:
        reason = hooks.before_tool_call(tc, args)
        if reason:
            return None, ToolResult.error(
                f"工具 {name} 的调用被拦截：{reason}\n请改用其他工具，或向用户说明需要授权。",
                stage="blocked",
            )

    return args, None


async def execute_tool_call(tc: llm.ToolCall, args: dict) -> ToolResult:
    """★ 执行阶段（可并发，功能 6 的第二段）：调真正的 handler，异常转成错误结果。"""
    try:
        handler = TOOLS[tc.function.name]["handler"]
        out = await handler(**args)  # 所有 handler 统一 async 签名
        return ToolResult.ok(str(out), tool=tc.function.name)
    except Exception as e:
        # 工具层永不 raise 到循环层：错误是给模型的"观察信息"，由模型自己恢复
        return ToolResult.error(
            format_error(f'工具 "{tc.function.name}" 执行出错', [f"{type(e).__name__}: {e}"], args),
            stage="execute",
        )


async def _run_prepared(
    item: tuple[llm.ToolCall, dict | None, ToolResult | None],
) -> ToolResult:
    """把"短路结果"和"真正执行"统一成同一个协程，供 gather 并发调用。"""
    tc, args, immediate = item
    if immediate is not None:
        return immediate
    return await execute_tool_call(tc, args or {})


class AgentSession:
    """★ 运行期会话：把「状态、队列、abort」从循环函数里抽出来（对应 pi 的 `Agent` 类）。

    为什么需要对象而不是一个 `run_agent()` 函数：
    `steer()` / `follow_up()` / `abort()` 必须在 **run 还在进行中**被外部调用
    （另一个协程、UI 线程、Ctrl-C 回调），只有持有会话对象才能做到。

    持有的东西：
    - `messages`：应用内部历史（AgentMessage），**跨 run 保留** → 顺带得到多轮对话记忆
    - `steering` / `follow_up`：两条待注入队列（queues.py）
    - `_aborted`：中止标志；中止只结束当前 run，**不清队列**
    - 可注入的 `chat` / `hooks` / `events` / `transform_context` / `convert_to_llm`
    - 可选的 `session_manager`（批次三，功能 9/10/11）：挂上后每条消息经
      `message_end` 事件订阅者写入 append-only JSONL，`run()` 从树投影恢复历史。
      不传时行为与批次二完全一致（纯运行期会话）。
    """

    def __init__(
        self,
        *,
        chat: ChatFn | None = None,
        hooks: Hooks | None = None,
        events: EventBus | None = None,
        max_turns: int = MAX_TURNS,
        queue_mode: QueueMode = "one-at-a-time",
        transform_context: TransformContext | None = None,
        convert_to_llm: ConvertToLlm | None = None,
        session_manager: SessionManager | None = None,
    ):
        self.chat = chat or llm.chat
        self.hooks = hooks
        self.bus = events or EventBus([log_subscriber])
        self.max_turns = max_turns
        self.transform_context = transform_context
        self.convert_to_llm = convert_to_llm
        self.session_manager = session_manager
        # ★ 批次一事件流设计的收益在这里兑现：pi 在 message_end 事件里落盘，
        #   我们也挂一个订阅者，循环/工具/队列都不需要知道持久化的存在。
        if self.session_manager is not None:
            self.bus.subscribe(self._persistence_subscriber)

        self.messages: list[dict] = []
        # 队列是内部实现；对外只暴露 steer()/follow_up() 方法与两个只读 peek 属性。
        # （pi 的 Agent 类同样把队列设为私有，AgentSession 另做一份文本镜像给 UI）
        self._steering = PendingMessageQueue(queue_mode)
        self._follow_up = PendingMessageQueue(queue_mode)
        self._aborted = False
        self._running = False
        self.final_answer: str | None = None

    # ---------- 外部同步 API：都不需要 await，可在 run 进行中调用 ----------

    def steer(self, text: str) -> None:
        """运行中纠偏：当前这批工具执行完、下一次调模型前注入。"""
        self._steering.enqueue({"role": "user", "content": text})

    def follow_up(self, text: str) -> None:
        """追加任务：当前任务完全结束（模型不再调工具、也没有 steering）后注入。"""
        self._follow_up.enqueue({"role": "user", "content": text})

    @property
    def queued_steering(self) -> list[dict]:
        """排队中的 steering 消息（只看不取，UI 显示/测试断言用）。"""
        return self._steering.peek()

    @property
    def queued_follow_up(self) -> list[dict]:
        """排队中的 follow-up 消息（只看不取）。"""
        return self._follow_up.peek()

    def inject(self, message: dict) -> None:
        """★ 往内部历史追加一条应用自定义消息（status / summary / note / custom）。

        它**不直接给模型**：由 convert_to_llm 决定是转成 user 文本还是丢弃。
        扩展注入上下文、UI 状态消息、将来的压缩摘要都走这个入口。
        这是同步 API（可能在 run 之外调用），所以直接落盘而不走事件订阅者。
        """
        self._append_message_sync(message)

    def branch(self, entry_id: str) -> None:
        """★ 功能 11：回到某一轮重试 = 把叶子指针挪过去 + 用投影刷新内部历史。

        旧分支的 entry 原地保留在 JSONL 里（append-only，文件行数只增不减）。
        下一次 `run()` 会看到「从根到新叶子」这条路径上的消息。
        """
        if self.session_manager is None:
            raise RuntimeError("需要先传 session_manager 才能分支")
        self.session_manager.branch(entry_id)
        self.messages = self.session_manager.build_projection()

    def branch_with_summary(self, entry_id: str, summary: str) -> None:
        """分支时追加一条摘要，让新分支模型知道被放弃的分支探索过什么。

        摘要以 `{"role": "summary"}` 出现在投影里，经 convert_to_llm 变成一条
        user 文本——正好把功能 8 的边界和功能 11 的分支串起来（pi 的 branchWithSummary）。
        """
        if self.session_manager is None:
            raise RuntimeError("需要先传 session_manager 才能分支")
        old_leaf = self.session_manager.get_leaf_id()
        self.branch(entry_id)
        self.session_manager.append_branch_summary(old_leaf, summary)
        self.messages = self.session_manager.build_projection()

    def session_entries(self) -> list[dict]:
        """返回会话树里的全部 entry（教学/调试/用例观察用）。"""
        return self.session_manager.get_entries() if self.session_manager else []

    def session_tree(self) -> dict[str, list[str]]:
        """返回 `id → 子节点 id 列表`，看分支形状用。"""
        return self.session_manager.get_tree() if self.session_manager else {}

    def abort(self) -> None:
        """中止当前 run；**不清队列**（pi 同款语义）。

        循环在调模型前、工具执行前、turn 结束后检查这个标志；
        排队中的消息下次 `run()` 时依然会被 drain。
        """
        self._aborted = True

    def clear_queue(self) -> list[dict]:
        """显式丢弃两条队列里的消息，返回被丢弃的内容。abort 不会自动调用它。"""
        return self._steering.clear() + self._follow_up.clear()

    # ---------- 内部：事件、边界、工具批次 ----------

    def _persistence_subscriber(self, event: AgentEvent) -> None:
        """★ 唯一的落盘动作：订阅 message_end，把完整消息写成一条 session entry。

        pi 的 `AgentSession._handleAgentEvent` 就是这么做的。事件流设计的收益在此兑现：
        想换存储（数据库、远程），换这个订阅者即可，循环一行不改。
        """
        if event.type == "message_end" and event.get("message") is not None:
            self.session_manager.append_message(event.get("message"))

    def _append_message_sync(self, msg: dict) -> None:
        """同步版消息入口（inject 等同步 API 用）：进历史 + 直接落盘，不发事件。"""
        self.messages.append(msg)
        if self.session_manager is not None:
            self.session_manager.append_message(msg)

    async def _append_message(self, msg: dict, turn: int) -> None:
        """★ 统一的异步消息入口：进内部历史 + 发 message_end（订阅者负责持久化）。"""
        self.messages.append(msg)
        await self._emit_message_end(msg, turn)

    async def _emit_message_end(self, msg: dict, turn: int) -> None:
        """发一条完整的 message_end 事件；data.message 是给持久化订阅者看的原对象。"""
        await self.bus.emit(AgentEvent(
            "message_end", turn,
            {
                "role": msg.get("role"),
                "content": msg.get("content"),
                "tool_calls": msg.get("tool_calls", []),
                "message": msg,
            },
        ))

    async def _drain(self, queue: PendingMessageQueue, name: str, turn: int) -> list[dict]:
        """★ 唯一的消息注入点：取队列 → 追加到内部历史 → 发事件。

        调用位置决定语义：
        - run 启动时查一次 steering（用户可能在等待启动时就输入了）
        - 每个 turn 结束后查 steering（工具批次之后、下次调模型之前）
        - 内层循环退出后才查 follow_up（任务完全结束）
        """
        msgs = queue.drain()
        if msgs:
            await self.bus.emit(AgentEvent("queue_drained", turn, {
                "queue": name, "count": len(msgs),
                "contents": [m.get("content") for m in msgs],
            }))
            for msg in msgs:
                await self._append_message(msg, turn)
        return msgs

    async def _call_llm(self, turn: int) -> llm.LLMResponse:
        """★ 功能 8 的唯一边界：内部历史 → transform_context → convert_to_llm → chat。

        `transform_context` 改内容（裁剪、压缩、投影），`convert_to_llm` 改类型
        （自定义 role → user 文本 / 丢弃）。顺序不能反：先投影再翻译。
        """
        projected, llm_messages = build_llm_messages(
            self.messages, self.transform_context, self.convert_to_llm
        )
        await self.bus.emit(AgentEvent("context_built", turn, {
            "before": len(self.messages),
            "projected": len(projected),
            "after": len(llm_messages),
            "roles": [m.get("role") for m in llm_messages],
        }))
        return await self.chat(llm_messages, all_schemas())

    async def _execute_tools(self, resp: llm.LLMResponse, turn: int) -> int:
        """★ 功能 6 三段式 + 功能 4 结构化结果；返回本轮回填的 tool 消息数。"""
        # 截断响应里的工具参数可能是 provider "抢救解析"的残缺 JSON，整批不执行
        truncated = resp.stop_reason == "length"
        prepared: list[tuple[llm.ToolCall, dict | None, ToolResult | None]] = []
        for tc in resp.tool_calls:
            if truncated:
                prepared.append((
                    tc, None,
                    ToolResult.error(
                        "本轮输出被截断（stop_reason=length），这批工具调用一律不执行；请重新发起完整的调用。",
                        stage="truncated",
                    ),
                ))
            else:
                args, immediate = prepare_tool_call(tc, self.hooks)
                prepared.append((tc, args, immediate))
            await self.bus.emit(AgentEvent(
                "tool_execution_start", turn,
                {"name": tc.function.name, "arguments": tc.function.arguments},
            ))

        results = await asyncio.gather(*(_run_prepared(p) for p in prepared))

        # 按 assistant 消息里的源序发事件、追加 tool 消息（有的 provider 会校验顺序）
        for (tc, _args, _immediate), result in zip(prepared, results):
            if self.hooks and self.hooks.after_tool_call:
                result = self.hooks.after_tool_call(tc, result)
            await self.bus.emit(AgentEvent(
                "tool_execution_end", turn,
                {
                    "name": tc.function.name,
                    "is_error": result.is_error,
                    "content": result.content,
                    "details": result.details,
                },
            ))
            # 下一轮 LLM 通过这条消息看到工具结果（或错误原因）
            await self._append_message(result.to_message(tc.id), turn)
        return len(results)

    async def _fill_aborted_tool_results(self, turn: int) -> None:
        """★ abort 时给"已发出但没执行"的 toolCall 补占位结果，保证 transcript 合法。

        消息协议要求：assistant 的 tool_calls 后面必须跟 tool 结果，否则恢复会话后
        provider 重放会直接拒绝。工具没跑不等于可以不回填——要回填一条说明
        「该工具未执行」的错误结果。这也是"失败编码进数据"的又一个例子。
        """
        last_assistant = next(
            (m for m in reversed(self.messages) if m.get("role") == "assistant"), None
        )
        if not last_assistant:
            return
        answered = {
            m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"
        }
        for call in last_assistant.get("tool_calls", []):
            call_id = call.get("id")
            if call_id in answered:
                continue
            result = ToolResult.error("调用被中止，该工具未执行。", stage="aborted")
            await self._append_message(result.to_message(call_id), turn)
            await self.bus.emit(AgentEvent("tool_execution_end", turn, {
                "name": call.get("function", {}).get("name"),
                "is_error": True, "content": result.content, "details": result.details,
            }))

    async def _abort_if_needed(self, turn: int) -> str | None:
        """统一的 abort 检查点；返回非 None 表示 run 该结束了。"""
        if not self._aborted:
            return None
        await self._fill_aborted_tool_results(turn)
        await self.bus.emit(AgentEvent("agent_end", turn, {"reason": "aborted"}))
        return "已中止（队列中的消息仍保留，可用 session.run() 继续）"

    async def run(self, user_query: str) -> str:
        """★ 双层循环（对应 pi `agent-loop.ts` 的 runLoop，去掉钩子后约 40 行骨架）。

        外层 while：一次 `run()` 引发的**整个 run**，由 follow-up 队列决定是否再开一轮。
        内层 while：**turn** 是否继续，条件是「模型还要调工具」或「steering 队列有消息」。
        turn = 一次模型调用 + 它引发的全部工具执行；run = 若干 turn。

        优先级：steering > follow-up。只要还有工具或 steering，follow-up 就不会被检查。
        """
        if self._running:
            raise RuntimeError("已有 run 在进行中（pi 的 Agent.prompt 同样拒绝并发 run）")
        self._running = True
        self._aborted = False  # 每次 run 重置中止标志，但队列保留
        turn = 0
        try:
            await self.bus.emit(AgentEvent("run_start", data={"query": user_query}))

            # ★ 功能 9：挂了 session_manager 就从 JSONL 树的投影恢复历史
            #   （首次 run 或重启进程都走这里），否则沿用运行期的 self.messages。
            if not self.messages and self.session_manager is not None:
                self.messages = self.session_manager.build_projection()
            # 没有历史时才加 system；后续 run 复用同一份历史 → 多轮对话记忆
            if not self.messages:
                await self._append_message({"role": "system", "content": SYSTEM_PROMPT}, 0)
            initial = {"role": "user", "content": user_query}
            await self._append_message(initial, 0)

            # 启动时无条件查一次 steering：用户可能在等待启动时就插话了
            pending = await self._drain(self._steering, "steering", 0)
            has_more_tool_calls = True

            while True:  # 外层：run 是否继续
                while has_more_tool_calls or pending:  # 内层：turn 是否继续
                    if turn >= self.max_turns:
                        await self.bus.emit(AgentEvent("agent_end", turn, {"reason": "max_turns"}))
                        return "已达最大轮数，未能得出结论。"
                    turn += 1
                    await self.bus.emit(AgentEvent("turn_start", turn))

                    if (msg := await self._abort_if_needed(turn)) is not None:
                        return msg

                    # ① 决策：唯一边界在此，循环全程只带应用内部消息
                    resp = await self._call_llm(turn)

                    # StreamFn 契约：error / aborted 是硬退出，不执行工具、不看队列
                    if resp.stop_reason in ("error", "aborted"):
                        if resp.stop_reason == "aborted":
                            await self.bus.emit(AgentEvent("agent_end", turn, {"reason": "aborted"}))
                            return "已中止（队列中的消息仍保留，可用 session.run() 继续）"
                        await self.bus.emit(AgentEvent("agent_end", turn, {
                            "reason": resp.stop_reason, "error_message": resp.error_message,
                        }))
                        return f"模型调用失败（{resp.stop_reason}）：{resp.error_message}"

                    # ② 记录：assistant 消息（含 tool_calls 原始 id）先进历史，
                    #    再由 message_end 订阅者写成 JSONL entry
                    await self._append_message(resp.message, turn)

                    if not resp.tool_calls:
                        # 终止条件①：模型不再调工具
                        self.final_answer = resp.content or ""
                        n_results = 0
                        has_more_tool_calls = False
                    else:
                        # ③④ 执行与回填：abort 后不再动工具（工具的副作用不能打断到一半）
                        if (msg := await self._abort_if_needed(turn)) is not None:
                            return msg
                        n_results = await self._execute_tools(resp, turn)
                        has_more_tool_calls = n_results > 0

                    await self.bus.emit(AgentEvent("turn_end", turn, {"tool_results": n_results}))
                    if (msg := await self._abort_if_needed(turn)) is not None:
                        return msg

                    # ★ turn 边界：工具批次之后、下一次调模型之前，注入 steering
                    pending = await self._drain(self._steering, "steering", turn)

                # 内层退出 = 没有工具调用、也没有 steering；这时才轮到 follow-up
                follow = await self._drain(self._follow_up, "follow_up", turn)
                if follow:
                    pending = follow
                    has_more_tool_calls = True
                    continue
                break

            await self.bus.emit(AgentEvent("agent_end", turn, {"reason": "stop"}))
            return self.final_answer or ""
        finally:
            self._running = False


async def run_agent(
    user_query: str,
    max_turns: int = MAX_TURNS,
    *,
    chat: ChatFn | None = None,
    hooks: Hooks | None = None,
    events: EventBus | None = None,
    transform_context: TransformContext | None = None,
    convert_to_llm: ConvertToLlm | None = None,
    queue_mode: QueueMode = "one-at-a-time",
    session_manager: SessionManager | None = None,
) -> str:
    """兼容原始 demo 的函数式入口：内部就是「建一个 AgentSession 并 run 一次」。

    想在运行中 steer / follow_up / abort、或用到会话树分支，直接构造 AgentSession 使用。
    """
    session = AgentSession(
        chat=chat, hooks=hooks, events=events, max_turns=max_turns,
        transform_context=transform_context, convert_to_llm=convert_to_llm,
        queue_mode=queue_mode, session_manager=session_manager,
    )
    return await session.run(user_query)


async def execute_tool_safe(tc: llm.ToolCall) -> str:
    """兼容 DESIGN.md 伪代码里的旧入口：走同一套准备/执行契约，只返回文本。

    单独想验证"一个工具调用"时可以调它；主循环现在用的是三段式，不再走这里。
    """
    args, immediate = prepare_tool_call(tc, None)
    result = immediate if immediate is not None else await execute_tool_call(tc, args or {})
    return result.content
