"""批次一验证脚本：零 API key、零网络，用"脚本化假 LLM + stub 工具"跑真实循环。

为什么这么设计：
- 要感受的是**循环与工程契约**（事件序列、错误回传、钩子拦截），不是检索质量或模型能力；
- 假 LLM 按预设剧本返回 tool_calls，工具 handler 换成本地 stub，因此完全离线、结果确定。
- 这对应 pi 的 `packages/ai/src/providers/faux.ts`（脚本化假 provider）+ 测试里的 stub 工具，
  也是后面做 eval 脚本的雏形：把"模型输出"变成可编排的输入，循环行为就可回归验证。

运行：
    .venv/bin/python examples/verify_batch1.py

每个场景都会打印完整的中文日志、事件序列和"模型实际看到了什么"，最后给汇总。
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

# examples/ 下运行时，把项目根加入 import 路径
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent
import llm
from events import EventBus, log_subscriber
from tools import registry
from tools.contract import ToolResult, validate_arguments

STUB_CALLS: list[tuple[str, str]] = []


async def stub_search_notes(query: str) -> str:
    STUB_CALLS.append(("search_notes", query))
    return f"[stub 本地笔记] 关于「{query}」：Agent 循环 = 决策 → 工具 → 回填。"


async def stub_web_search(query: str) -> str:
    STUB_CALLS.append(("web_search", query))
    return f"[stub 联网结果] 关于「{query}」的一条实时摘要。"


def install_stub_tools() -> None:
    """把注册表里的 handler 换成本地 stub；TOOLS 是同一个 dict 对象，循环层立即生效。"""
    registry.TOOLS["search_notes"]["handler"] = stub_search_notes
    registry.TOOLS["web_search"]["handler"] = stub_web_search


def tool_response(*calls: tuple, stop_reason: str = "tool_use") -> llm.LLMResponse:
    """构造一次"模型决定调工具"的响应。calls 里每项是 (工具名, 参数 dict 或原始 JSON 字符串)。"""
    tool_calls, raw = [], []
    for i, (name, args) in enumerate(calls, 1):
        arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        cid = f"call_{i}"
        tool_calls.append(llm.ToolCall(id=cid, function=llm.FunctionCall(name=name, arguments=arg_str)))
        raw.append({"id": cid, "type": "function", "function": {"name": name, "arguments": arg_str}})
    return llm.LLMResponse(
        content=None, tool_calls=tool_calls,
        message={"role": "assistant", "content": None, "tool_calls": raw},
        stop_reason=stop_reason,
    )


def text_response(text: str | None, stop_reason: str = "stop", error_message: str | None = None) -> llm.LLMResponse:
    """构造一次"模型给最终答案"或"模型调用失败"的响应。"""
    return llm.LLMResponse(
        content=text, tool_calls=[], message={"role": "assistant", "content": text},
        stop_reason=stop_reason, error_message=error_message,
    )


class FakeChat:
    """脚本化假 LLM：按预设序列返回响应，并记录每轮**实际收到的 messages**。

    记录 seen 很重要：验证"错误有没有回给模型"、"after 有没有改写进上下文"，
    靠的就是检查下一轮请求的 messages，而不是检查控制台输出。
    """

    def __init__(self, *responses: llm.LLMResponse):
        self.responses = list(responses)
        self.seen: list[list[dict]] = []

    async def __call__(self, messages: list[dict], tools: list[dict] | None = None) -> llm.LLMResponse:
        self.seen.append([dict(m) for m in messages])
        if not self.responses:
            return text_response("（假模型：剧本已用完，兜底收尾）")
        return self.responses.pop(0)


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def tool_messages(fake: FakeChat, round_index: int) -> list[dict]:
    """取第 round_index 次模型调用（从 0 开始）时上下文里的 tool 消息。"""
    return [m for m in fake.seen[round_index] if m["role"] == "tool"]


async def case_1_event_sequence() -> None:
    print("\n" + "=" * 72)
    print("场景 1｜正常两轮：观察完整事件序列与 tool_call_id 配对")
    print("=" * 72)
    fake = FakeChat(
        tool_response(("search_notes", {"query": "agent 循环"})),
        text_response("答案：Agent 循环就是决策、执行、回填的往复。"),
    )
    bus = EventBus([log_subscriber])
    answer = await agent.run_agent("解释 agent 循环", chat=fake, events=bus)

    print("\n事件序列：", " → ".join(bus.types()))
    check(bus.types()[0] == "run_start", "应以 run_start 开始")
    check(bus.types()[-1] == "agent_end", "应以 agent_end 结束")
    check(bus.types().count("turn_start") == 2, "应有 2 个 turn")
    check(bus.types().count("tool_execution_start") == 1, "应有 1 次工具执行事件")
    end_ev = [e for e in bus.history if e.type == "agent_end"][0]
    check(end_ev.get("reason") == "stop", "结束原因应为 stop")
    print("模型第 2 轮看到的 tool 消息：", tool_messages(fake, 1)[0]["content"][:80])
    check(tool_messages(fake, 1)[0]["tool_call_id"] == "call_1", "tool_call_id 必须与调用请求配对")
    check(answer.startswith("答案"), "应返回最终答案")
    print("观察点：循环只 emit，日志是订阅者；tool 结果靠 id 配对进入下一轮上下文。")


async def case_2_validation() -> None:
    print("\n" + "=" * 72)
    print("场景 2｜参数不可信：校验错误回传 + 类型强转（coerce）")
    print("=" * 72)
    STUB_CALLS.clear()
    fake = FakeChat(
        tool_response(("search_notes", {"query": {"a": 1}})),  # 类型彻底错，模型会看到错误
        tool_response(("search_notes", {"query": "agent"})),   # 模型"修正"后的调用
        text_response("修正参数后拿到了答案。"),
    )
    bus = EventBus([log_subscriber])
    await agent.run_agent("查笔记", chat=fake, events=bus)

    err_msg = tool_messages(fake, 1)[0]["content"]
    print("\n模型第 2 轮看到的错误全文：\n", err_msg)
    check("参数校验失败" in err_msg and "- query:" in err_msg and "原始参数" in err_msg,
          "错误文本要带字段路径和原始参数")
    err_ev = [e for e in bus.history if e.type == "tool_execution_end"][0]
    check(err_ev.get("is_error") is True and err_ev.get("details", {}).get("stage") == "validate",
          "事件应显式标记 is_error 与 stage=validate")
    check(len(STUB_CALLS) == 1, "校验失败的调用不该真的执行 handler")
    print("coerce 演示：", {"query": 123}, "→", validate_arguments(registry.TOOLS["search_notes"]["schema"], {"query": 123}))
    check(validate_arguments(registry.TOOLS["search_notes"]["schema"], {"query": 123}) == {"query": "123"},
          "数字字符串应被强转成 string")
    print("观察点：错误不是异常，是一条 is_error 的 toolResult；模型下一轮自己改对参数。")


async def case_3_before_hook() -> None:
    print("\n" + "=" * 72)
    print("场景 3｜before_tool_call 拦截：模拟人工批准 / 工具白名单")
    print("=" * 72)
    STUB_CALLS.clear()
    hooks = agent.Hooks(
        before_tool_call=lambda tc, args: "web_search 需人工批准，暂不可用" if tc.function.name == "web_search" else None
    )
    fake = FakeChat(
        tool_response(("web_search", {"query": "实时新闻"})),
        tool_response(("search_notes", {"query": "本地知识"})),
        text_response("已改用本地知识库回答。"),
    )
    bus = EventBus([log_subscriber])
    await agent.run_agent("查点资料", chat=fake, hooks=hooks, events=bus)

    blocked = tool_messages(fake, 1)[0]["content"]
    print("\n模型看到的拦截原因：", blocked)
    check("被拦截" in blocked and "人工批准" in blocked, "拦截原因要回给模型")
    check(all(name != "web_search" for name, _ in STUB_CALLS), "被拦截的工具不能执行")
    print("观察点：钩子挂在循环层，工具函数完全不知道权限这回事；这就是 HITL 的统一入口。")


async def case_4_after_hook() -> None:
    print("\n" + "=" * 72)
    print("场景 4｜after_tool_call 改写：content 进上下文，details 只给日志")
    print("=" * 72)
    hooks = agent.Hooks(
        after_tool_call=lambda tc, r: ToolResult(
            content="[after 改写] " + r.content, is_error=r.is_error,
            details={**r.details, "rewritten": True},
        )
    )
    fake = FakeChat(
        tool_response(("search_notes", {"query": "x"})),
        text_response("收到改写后的结果。"),
    )
    bus = EventBus([log_subscriber])
    await agent.run_agent("查笔记", chat=fake, hooks=hooks, events=bus)

    msg = tool_messages(fake, 1)[0]["content"]
    print("\n模型看到的（改写后）：", msg)
    check(msg.startswith("[after 改写]"), "after 钩子应改写进上下文")
    check("rewritten" not in msg, "details 不能进模型上下文")
    ev = [e for e in bus.history if e.type == "tool_execution_end"][0]
    check(ev.get("details", {}).get("rewritten") is True, "details 应出现在事件里给 UI/日志")
    print("观察点：content / details 分两套受众；改结果不用动工具函数。")


async def case_5_truncated() -> None:
    print("\n" + "=" * 72)
    print("场景 5｜输出被截断（length）：整批工具调用一律不执行")
    print("=" * 72)
    STUB_CALLS.clear()
    fake = FakeChat(
        tool_response(("search_notes", '{"query": "截'), stop_reason="length"),
        text_response("重新发起完整调用后回答。"),
    )
    bus = EventBus([log_subscriber])
    await agent.run_agent("查笔记", chat=fake, events=bus)

    msg = tool_messages(fake, 1)[0]["content"]
    print("\n模型看到的：", msg)
    check("截断" in msg and "不执行" in msg, "应告知模型整批未执行")
    check(len(STUB_CALLS) == 0, "残缺参数绝不能被执行")
    print("观察点：provider 可能「抢救解析」出合法但残缺的 JSON，宁可不执行也不能乱执行。")


async def case_6_error_encoding() -> None:
    print("\n" + "=" * 72)
    print("场景 6｜StreamFn 契约：LLM 失败不抛异常，只编码成 stop_reason")
    print("=" * 72)
    fake = FakeChat(text_response(None, stop_reason="error", error_message="模拟 429 限流"))
    bus = EventBus([log_subscriber])
    answer = await agent.run_agent("随便问点什么", chat=fake, events=bus)
    check("模型调用失败" in answer and "429" in answer, "失败应变成可读的返回值")
    end_ev = [e for e in bus.history if e.type == "agent_end"][0]
    check(end_ev.get("reason") == "error", "事件应记录失败原因")

    with patch.object(llm, "API_KEY", ""):
        resp = await llm.chat([{"role": "user", "content": "hi"}])
    check(resp.stop_reason == "error" and "XING_API_KEY" in (resp.error_message or ""), "缺 key 不应崩溃")

    with patch.object(llm, "API_KEY", "fake-key"), \
         patch.object(llm._client.chat.completions, "create", new=AsyncMock(side_effect=RuntimeError("模拟网络断"))):
        resp = await llm.chat([{"role": "user", "content": "hi"}])
    print("\n真 llm.chat 遇到网络异常时返回：", resp.stop_reason, "|", resp.error_message)
    check(resp.stop_reason == "error" and "模拟网络断" in (resp.error_message or ""),
          "异常必须编码进返回值")
    print("观察点：循环只认 stop_reason 一个字段；不会有一段堆栈把进程打崩。")


async def main() -> None:
    install_stub_tools()
    cases = [
        ("事件序列", case_1_event_sequence),
        ("参数校验", case_2_validation),
        ("before 拦截", case_3_before_hook),
        ("after 改写", case_4_after_hook),
        ("length 截断", case_5_truncated),
        ("失败编码", case_6_error_encoding),
    ]
    passed = 0
    for name, fn in cases:
        try:
            await fn()
            passed += 1
            print(f"\n>>> {name}: PASS")
        except AssertionError as e:
            print(f"\n>>> {name}: FAIL — {e}")
    print("\n" + "=" * 72)
    print(f"批次一验证汇总：{passed}/{len(cases)} 个场景通过")
    print("=" * 72)
    if passed != len(cases):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
