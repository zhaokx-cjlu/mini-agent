"""★ Agent 核心循环 —— 整个项目最核心的文件。

Agent 的"自主性"完全来自这个循环：LLM 决定调什么工具、何时停止，
代码本身不写任何工具调度逻辑。所有 Agent 框架本质上都是对这段循环的封装。

循环五步（对应下方 ★ 标注）：
  ① 决策：带 messages + tools 调用 LLM
  ② 记录：把模型的工具调用请求（assistant 消息）追加进 messages
  ③ 执行：同一轮的多个 tool_calls 互不依赖，用 asyncio.gather 并行执行
  ④ 回填：把每个工具结果作为 tool 消息追加进 messages
  ⑤ 循环：回到 ①，直到模型给出最终答案或达到轮数上限

★ 批次一在保留这五步骨架的前提下，补齐了四件工程化的事（参考 pi-agent-core）：
  1. chat 是**可注入的 StreamFn**：失败不抛异常，编码成 stop_reason（llm.py）
  2. 循环只 emit 事件，日志/测试/未来的 UI 都是订阅者（events.py）
  3. 工具调用走统一契约：参数校验 → before 钩子 → execute → after 钩子 → 结构化结果
     （tools/contract.py），任何失败都变成 is_error 的 toolResult 回给模型
  4. 并行执行采用**顺序准备 / 并发执行 / 源序落结果**三段式（pi agent-loop.ts:592）

教学文档见 docs/batch1-stream-events-and-tool-contract.md。
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Awaitable, Callable

import llm
from events import AgentEvent, EventBus, log_subscriber
from tools.contract import ToolResult, ValidationError, format_error, validate_arguments
from tools.registry import TOOLS, all_schemas, get_tool

# 系统提示词中的规则直接影响模型的工具选择行为（可对照实验一增删规则 1/2）
SYSTEM_PROMPT = """你是一个研究助手，可以调用工具来回答问题。

规则：
1. 优先使用 search_notes 检索本地知识库。
2. 本地知识库没有答案，或问题需要实时信息时，再使用 web_search。
3. 工具返回结果不足以回答时，可以更换关键词重试，或换用其他工具。
4. 信息充分后，直接给出最终答案，不要再调用工具。"""

MAX_TURNS = 8  # 终止条件②：轮数上限，防止模型陷入无限调工具的死循环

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
    """★ 准备阶段（串行）：解析参数 → 找工具 → schema 校验 → before 钩子。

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
    """★ 执行阶段（可并发）：调真正的 handler，任何异常都转成错误结果。"""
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


async def run_agent(
    user_query: str,
    max_turns: int = MAX_TURNS,
    *,
    chat: ChatFn | None = None,
    hooks: Hooks | None = None,
    events: EventBus | None = None,
) -> str:
    """运行一次完整的 Agent 对话，返回最终答案。

    后三个参数都是**可注入的**，不传时行为与原始 demo 完全一致：
    - `chat`：替换"调一次模型"（测试用假 LLM，零 API key 验证循环）
    - `hooks`：工具执行前后的拦截点
    - `events`：自定义事件总线（不传则挂默认日志订阅者）
    """
    chat_fn = chat or llm.chat
    bus = events or EventBus([log_subscriber])

    await bus.emit(AgentEvent("run_start", data={"query": user_query}))

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    for turn in range(1, max_turns + 1):
        await bus.emit(AgentEvent("turn_start", turn))

        # ① 决策：LLM 根据当前 messages 决定下一步（调用工具 or 直接回答）
        resp = await chat_fn(messages, all_schemas())

        # ★ StreamFn 契约的收益在这里兑现：失败不是异常，只是一个字段。
        #   循环遇到 error / aborted 直接收工，不会执行任何工具、也不会崩进程。
        if resp.stop_reason in ("error", "aborted"):
            await bus.emit(
                AgentEvent(
                    "agent_end", turn,
                    {"reason": resp.stop_reason, "error_message": resp.error_message},
                )
            )
            return f"模型调用失败（{resp.stop_reason}）：{resp.error_message}"

        # 终止条件①：模型没有发起工具调用 = 它认为可以给出最终答案了
        if not resp.tool_calls:
            await bus.emit(AgentEvent("message_end", turn, {"content": resp.content, "tool_calls": []}))
            await bus.emit(AgentEvent("agent_end", turn, {"reason": "stop"}))
            return resp.content or ""

        # ② 记录：先存模型的"调用请求"，tool 结果消息靠 tool_call_id 与之配对
        messages.append(resp.message)
        await bus.emit(
            AgentEvent(
                "message_end", turn,
                {"content": resp.content, "tool_calls": resp.message.get("tool_calls", [])},
            )
        )

        # ③ 三段式之一：顺序准备（解析/校验/钩子），并发前先把"能不能执行"确定下来
        #    stop_reason == "length" 时整批不执行：被截断的响应里，工具参数可能是
        #    provider 抢救解析出的残缺 JSON（pi agent-loop.ts:488 的同一决策）。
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
                args, immediate = prepare_tool_call(tc, hooks)
                prepared.append((tc, args, immediate))
            await bus.emit(
                AgentEvent(
                    "tool_execution_start", turn,
                    {"name": tc.function.name, "arguments": tc.function.arguments},
                )
            )

        # ③ 三段式之二：真正耗时的 execute 并发跑。gather 按传入顺序返回结果，
        #    与 resp.tool_calls 源序一一对应（有的 provider 会校验 toolResult 顺序）。
        results = await asyncio.gather(*(_run_prepared(p) for p in prepared))

        # ④ 三段式之三 + 回填：after 钩子改写 → 发事件 → 按源序追加 tool 消息
        for (tc, _args, _immediate), result in zip(prepared, results):
            if hooks and hooks.after_tool_call:
                result = hooks.after_tool_call(tc, result)
            await bus.emit(
                AgentEvent(
                    "tool_execution_end", turn,
                    {
                        "name": tc.function.name,
                        "is_error": result.is_error,
                        "content": result.content,
                        "details": result.details,
                    },
                )
            )
            # 下一轮 LLM 就是通过这条消息看到工具结果（或错误原因）的
            messages.append(result.to_message(tc.id))

        await bus.emit(AgentEvent("turn_end", turn, {"tool_results": len(results)}))

    # ⑤ 达到最大轮数仍未收敛，强制终止
    await bus.emit(AgentEvent("agent_end", max_turns, {"reason": "max_turns"}))
    return "已达最大轮数，未能得出结论。"


async def execute_tool_safe(tc: llm.ToolCall) -> str:
    """兼容 DESIGN.md 伪代码里的旧入口：走同一套准备/执行契约，只返回文本。

    单独想验证"一个工具调用"时可以调它；主循环现在用的是三段式，不再走这里。
    """
    args, immediate = prepare_tool_call(tc, None)
    result = immediate if immediate is not None else await execute_tool_call(tc, args or {})
    return result.content
