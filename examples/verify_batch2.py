"""批次二验证脚本：零 API key、零网络，用"脚本化假 LLM + stub 工具"跑真实双层循环。

复用批次一的 `FakeChat` / `tool_response` / `text_response` / `install_stub_tools`
（来自 examples/verify_batch1.py），验证的是**循环结构与上下文边界**，不是模型能力。

运行：
    cd /Users/zkx/Desktop/wyb-workspace/mini-agent
    .venv/bin/python examples/verify_batch2.py

七个场景：steering 注入时机、follow-up 时机与优先级、队列模式、abort 不清队列、
两层消息类型、transform_context 改投影不改历史、以及功能 4/6 的回归复核。
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent
import llm
import messages as msg_mod
from events import EventBus, log_subscriber
from examples.verify_batch1 import (
    FakeChat, STUB_CALLS, check, install_stub_tools,
    text_response, tool_messages, tool_response,
)


def make_bus() -> EventBus:
    """默认挂中文日志订阅者，同时保留完整 history 供断言。"""
    return EventBus([log_subscriber])


def roles_of(messages: list[dict]) -> list[str]:
    return [m.get("role", "?") for m in messages]


def event_index(bus: EventBus, event_type: str, occurrence: int = 0) -> int:
    """某类事件第 occurrence 次出现的位置，用来断言事件时序。"""
    hits = [i for i, e in enumerate(bus.history) if e.type == event_type]
    return hits[occurrence]


class ChatWithSideEffect(FakeChat):
    """在第 N 次模型调用前执行一个副作用（模拟用户中途插话 / 按 Ctrl-C）。"""

    def __init__(self, side_effect, *responses: llm.LLMResponse):
        super().__init__(*responses)
        self.side_effect = side_effect

    async def __call__(self, messages: list[dict], tools: list[dict] | None = None) -> llm.LLMResponse:
        if not self.seen:  # 只在第一次调用前触发
            self.side_effect()
        return await super().__call__(messages, tools)


async def case_1_steering_boundary() -> None:
    print("\n" + "=" * 72)
    print("场景 1｜steering 插话：只在 turn 边界注入，不插进 toolCall/toolResult 中间")
    print("=" * 72)
    sess = agent.AgentSession(events=make_bus())
    fake = ChatWithSideEffect(
        lambda: sess.steer("改用 pnpm，不要 npm"),
        tool_response(("search_notes", {"query": "构建工具"})),
        text_response("已按 pnpm 调整。"),
    )
    sess.chat = fake
    await sess.run("查一下构建工具")

    drained = [e for e in sess.bus.history if e.type == "queue_drained"]
    check(len(drained) == 1 and drained[0].get("queue") == "steering", "应有一次 steering 注入")
    check(event_index(sess.bus, "turn_end") < event_index(sess.bus, "queue_drained"),
          "注入必须发生在本轮工具批次结束之后")
    check(event_index(sess.bus, "queue_drained") < event_index(sess.bus, "turn_start", 1),
          "注入必须发生在下一次调模型之前")

    second_round = fake.seen[1]
    print("\n第 2 轮模型收到的消息角色：", roles_of(second_round))
    print("事件序列：", " → ".join(sess.bus.types()))
    check("改用 pnpm，不要 npm" not in str(fake.seen[0]), "第 1 轮不该看到插话")
    contents = [m.get("content") for m in second_round]
    check("改用 pnpm，不要 npm" in contents, "第 2 轮应看到插话")
    last_tool = max(i for i, m in enumerate(second_round) if m.get("role") == "tool")
    steer_pos = contents.index("改用 pnpm，不要 npm")
    check(steer_pos > last_tool, "插话必须在所有 toolResult 之后，否则 provider 重放会拒绝")
    print("观察点：工具批次跑完才纠偏；消息顺序合法，模型下一轮带着新方向推理。")


async def case_2_follow_up_and_priority() -> None:
    print("\n" + "=" * 72)
    print("场景 2｜follow-up 只在任务结束后；steering 优先于 follow-up")
    print("=" * 72)
    # 2a：模型第一轮就给答案，follow-up 应触发第二个 turn
    sess = agent.AgentSession(events=make_bus())
    sess.follow_up("顺便把 README 更新了")
    fake = FakeChat(text_response("第一问答案"), text_response("追加任务答案"))
    sess.chat = fake
    answer = await sess.run("先回答问题")

    drained = [e for e in sess.bus.history if e.type == "queue_drained"]
    check(any(e.get("queue") == "follow_up" for e in drained), "follow-up 应被取出")
    check("顺便把 README 更新了" not in str(fake.seen[0]), "第 1 轮不该看到追加任务")
    check("顺便把 README 更新了" in str(fake.seen[1]), "任务结束后才注入")
    check(answer == "追加任务答案", "最终答案应来自追加任务那一轮")

    # 2b：同时排队，steering 应先到，follow-up 要等内层循环退出
    sess2 = agent.AgentSession(events=make_bus())
    sess2.steer("纠偏：用 A 方案")
    sess2.follow_up("追加：再写个测试")
    fake2 = ChatWithSideEffect(
        lambda: None,  # 占位，下面用 FakeChat 就直接看结果
        tool_response(("search_notes", {"query": "A"})),
        text_response("处理完纠偏"),
        text_response("处理完追加"),
    )
    # 让两条队列在启动时都不被误取：steering 只在 turn 边界取，follow_up 在内层退出后取
    sess2.chat = fake2
    await sess2.run("开始")
    print("\n第 1 轮含纠偏：", "纠偏：用 A 方案" in str(fake2.seen[0]))
    print("第 2 轮含纠偏：", "纠偏：用 A 方案" in str(fake2.seen[1]))
    print("第 2 轮含追加：", "追加：再写个测试" in str(fake2.seen[1]))
    check("追加：再写个测试" not in str(fake2.seen[0]) and "追加：再写个测试" not in str(fake2.seen[1]),
          "内层还在跑时 follow-up 不该被检查")
    check("追加：再写个测试" in str(fake2.seen[2]), "内层退出后 follow-up 才注入")
    print("观察点：两条队列的检查条件不同，steering 天然优先。")


async def case_3_queue_mode() -> None:
    print("\n" + "=" * 72)
    print("场景 3｜队列模式：one-at-a-time 逐条注入 vs all 一次全给")
    print("=" * 72)
    sess = agent.AgentSession(events=make_bus())  # 默认 one-at-a-time
    sess.steer("第一条插话")
    sess.steer("第二条插话")
    fake = FakeChat(text_response("答1"), text_response("答2"))
    sess.chat = fake
    await sess.run("问题")

    check("第一条插话" in str(fake.seen[0]) and "第二条插话" not in str(fake.seen[0]),
          "第一轮只应看到最旧一条")
    check("第二条插话" in str(fake.seen[1]), "第二条应在下一个 turn 注入")
    print("queue_drained 次数：", len([e for e in sess.bus.history if e.type == "queue_drained"]))

    sess_all = agent.AgentSession(events=make_bus(), queue_mode="all")
    sess_all.steer("第一条插话")
    sess_all.steer("第二条插话")
    fake_all = FakeChat(text_response("答1"))
    sess_all.chat = fake_all
    await sess_all.run("问题")
    check("第一条插话" in str(fake_all.seen[0]) and "第二条插话" in str(fake_all.seen[0]),
          "all 模式应一次全给")
    print("观察点：pi 默认 one-at-a-time，让连发的多条插话逐条影响后续处理。")


async def case_4_abort_keeps_queue() -> None:
    print("\n" + "=" * 72)
    print("场景 4｜abort：不执行工具、不崩进程、不清队列；下次 run 继续")
    print("=" * 72)
    STUB_CALLS.clear()
    sess = agent.AgentSession(events=make_bus())
    fake = ChatWithSideEffect(
        lambda: (sess.steer("插话：别继续了"), sess.abort()),
        tool_response(("search_notes", {"query": "不该被执行"})),
        text_response("继续后的答案"),
    )
    sess.chat = fake
    answer = await sess.run("开始")

    print("\n返回值：", answer)
    end_ev = [e for e in sess.bus.history if e.type == "agent_end"][0]
    check(end_ev.get("reason") == "aborted", "结束原因应为 aborted")
    check(len(STUB_CALLS) == 0, "abort 后不该执行任何工具")
    check(len(sess.queued_steering) == 1, "★ abort 不清队列")
    print("队列中仍在的消息数：", len(sess.queued_steering))
    check("调用被中止，该工具未执行" in str(sess.messages),
          "★ 未执行的 toolCall 要补占位结果，否则恢复会话时 provider 会拒绝重放")

    await sess.run("继续")
    check("插话：别继续了" in str(fake.seen[1]), "下次 run 启动时应 drain 排队的插话")
    print("观察点：中止当前 run 与丢弃用户输入是两件事；恢复会话不需要额外 API。")


async def case_5_two_layer_messages() -> None:
    print("\n" + "=" * 72)
    print("场景 5｜两层消息类型：status 丢弃，summary / note 转成 user 文本")
    print("=" * 72)
    sess = agent.AgentSession(events=make_bus())
    # run() 不会覆盖已有历史，所以手动补一条 system（对应"恢复已有会话"的形态）
    sess.messages.append({"role": "system", "content": agent.SYSTEM_PROMPT})
    sess.inject({"role": "status", "content": "UI 转圈中", "display": True})
    sess.inject({"role": "summary", "content": "用户之前问过 Agent 终止条件"})
    sess.inject({"role": "note", "content": "笔记在 notes/ 目录"})
    fake = FakeChat(text_response("答案"))
    sess.chat = fake
    await sess.run("继续问")

    sent = fake.seen[0]
    print("\n发给模型的角色：", roles_of(sent))
    print("发给模型的 user 文本：")
    for m in sent:
        if m.get("role") == "user":
            print("  -", str(m.get("content"))[:90])
    text = str(sent)
    check("UI 转圈中" not in text, "status 只给 UI，不能进上下文")
    check("以下是之前对话的摘要" in text and "Agent 终止条件" in text, "summary 应变成 user 文本")
    check("[补充上下文] 笔记在 notes/" in text, "note 应变成 user 文本")
    ctx = [e for e in sess.bus.history if e.type == "context_built"][0]
    check(ctx.get("before") > ctx.get("after"), "投影后条数应变少（事件可观测）")

    try:
        msg_mod.default_convert_to_llm([{"role": "mystery", "content": "x"}])
    except msg_mod.UnknownMessageRole:
        print("未知角色触发穷尽检查：UnknownMessageRole（等价于 pi 的 never 检查）")
    else:
        raise AssertionError("未知角色必须显式报错")
    print("观察点：模型不知道有 status / summary 这些类型；翻译只在边界发生一次。")


async def case_6_transform_context() -> None:
    print("\n" + "=" * 72)
    print("场景 6｜transform_context：改投影不改历史（压缩的理论基础）")
    print("=" * 72)

    def trim(msgs: list[dict]) -> list[dict]:
        """模拟一次压缩投影：只留 system 和最后一条 user。"""
        return [m for m in msgs if m.get("role") == "system"] + msgs[-1:]

    sess = agent.AgentSession(events=make_bus(), transform_context=trim)
    # run() 不覆盖已有历史，这里手动补一条 system（模拟"已有会话"的形态）
    sess.messages.append({"role": "system", "content": agent.SYSTEM_PROMPT})
    sess.inject({"role": "status", "content": "UI 状态"})
    sess.inject({"role": "note", "content": "补充信息"})
    fake = FakeChat(text_response("答案"))
    sess.chat = fake
    await sess.run("问题")

    print("\n发给模型：", roles_of(fake.seen[0]), "| 内部历史：", roles_of(sess.messages))
    check(roles_of(fake.seen[0]) == ["system", "user"], "请求应被裁剪")
    check("status" in roles_of(sess.messages) and "note" in roles_of(sess.messages),
          "★ 内部历史一字未改")
    check("补充信息" not in str(fake.seen[0]), "投影里不该有被裁掉的内容")
    print("观察点：压缩/裁剪是历史的一次投影，原历史仍在，才能回看、重压缩、分支。")


async def case_7_recheck_4_and_6() -> None:
    print("\n" + "=" * 72)
    print("场景 7｜回归复核功能 4（content/details/isError）与 6（并行三段式）")
    print("=" * 72)
    STUB_CALLS.clear()

    def rewrite(tc, r):
        from tools.contract import ToolResult
        return ToolResult(content="[复核改写] " + r.content, is_error=r.is_error,
                          details={**r.details, "rewritten": True})

    hooks = agent.Hooks(after_tool_call=rewrite)
    fake = FakeChat(
        tool_response(("search_notes", {"query": "A"}), ("web_search", {"query": "B"})),
        text_response("答案"),
    )
    bus = make_bus()
    await agent.run_agent("两个独立子问题", chat=fake, hooks=hooks, events=bus)

    starts = [e.get("name") for e in bus.history if e.type == "tool_execution_start"]
    ends = [e.get("name") for e in bus.history if e.type == "tool_execution_end"]
    tools = tool_messages(fake, 1)
    print("\n准备顺序（tool_execution_start）：", starts)
    print("结果事件顺序（tool_execution_end）：", ends)
    print("回填顺序（tool_call_id）：", [m["tool_call_id"] for m in tools])
    check(starts == ["search_notes", "web_search"], "准备阶段按源序串行")
    check(ends == ["search_notes", "web_search"], "结果事件按源序发出")
    check([m["tool_call_id"] for m in tools] == ["call_1", "call_2"], "tool 消息按源序回填并配对")
    check(all(m["content"].startswith("[复核改写]") for m in tools), "after 钩子改写了 content")
    ev = [e for e in bus.history if e.type == "tool_execution_end"][0]
    check(ev.get("is_error") is False and ev.get("details", {}).get("rewritten") is True,
          "is_error / details 在事件里")
    check("rewritten" not in str(tools), "details 不进上下文")
    check(len(STUB_CALLS) == 2, "两个工具都应真正执行（并发段）")
    print("观察点：顺序准备、并发执行、源序落结果；给模型的内容和给 UI 的 details 分开。")


async def main() -> None:
    install_stub_tools()
    cases = [
        ("steering 边界", case_1_steering_boundary),
        ("follow-up 时机与优先级", case_2_follow_up_and_priority),
        ("队列模式", case_3_queue_mode),
        ("abort 不清队列", case_4_abort_keeps_queue),
        ("两层消息类型", case_5_two_layer_messages),
        ("transform_context 投影", case_6_transform_context),
        ("功能 4/6 回归", case_7_recheck_4_and_6),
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
    print(f"批次二验证汇总：{passed}/{len(cases)} 个场景通过")
    print("=" * 72)
    if passed != len(cases):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
