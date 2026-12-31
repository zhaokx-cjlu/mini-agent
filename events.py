"""★ 事件流：循环只负责 emit，日志 / UI / 持久化都由订阅者消费。

设计动机（对应 pi 的 `packages/agent` EventStream + `Agent.processEvents`）：
原来的 agent.py 直接 print 日志，循环层同时承担了"决策"和"展示"两件事。
一旦要加流式输出、TUI、会话落盘、成本统计，就得往循环里塞越来越多无关代码。

解法是前端熟悉的思路：**循环是 action 的生产者，事件是 action，状态由 reducer 推导**。
- 循环：`await bus.emit(event)`，不关心谁在听。
- 订阅者：日志打印、事件收集、后续批次的会话持久化，都挂在这里。
- `history`：所有事件的完整序列，就是"reduce 出当前状态"的输入，也方便测试和复盘。

事件类型约定（data 字段见各 emit 处，教学文档 docs/ 有完整表格）：
    run_start / turn_start / message_end / tool_execution_start /
    tool_execution_end / turn_end / agent_end
批次二新增：
    queue_drained  steering/follow-up 队列在 turn 边界被取空
    context_built  transform_context → convert_to_llm 边界完成，带投影前后的数量/角色

刻意简化：pi 的 EventStream 是 async-iterable（只 push 的流），本 demo 用
"订阅者列表 + 串行 await"更直观；`await` 的屏障语义与 pi 的 processEvents 一致
——保证订阅者写完日志/落盘后，循环才继续往下走。
"""

import inspect
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass
class AgentEvent:
    """一次事件。turn 表示发生在第几轮（run_start / agent_end 为 0）。"""

    type: str
    turn: int = 0
    data: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        """取 data 里的字段，订阅者写起来比 event.data["x"] 稳一点（缺字段不炸）。"""
        return self.data.get(key, default)


# 订阅者可以是同步函数，也可以是 async 函数：事件流层统一处理
Subscriber = Callable[[AgentEvent], Awaitable[None] | None]


class EventBus:
    """极简事件总线：emit 只做一件事——先记历史，再按订阅顺序串行通知。"""

    def __init__(self, subscribers: list[Subscriber] | None = None):
        self._subscribers: list[Subscriber] = list(subscribers or [])
        self.history: list[AgentEvent] = []

    def subscribe(self, fn: Subscriber) -> None:
        """加一个订阅者。返回 None，想移除直接操作 bus._subscribers（demo 不封装）。"""
        self._subscribers.append(fn)

    async def emit(self, event: AgentEvent) -> None:
        """发一个事件：先写 history，再逐个 await 订阅者（顺序 = 订阅顺序）。"""
        self.history.append(event)
        for fn in self._subscribers:
            result = fn(event)
            if inspect.isawaitable(result):
                await result

    def types(self) -> list[str]:
        """返回历史事件的类型序列，写断言 / 观察事件时序时很方便。"""
        return [e.type for e in self.history]


def log_subscriber(event: AgentEvent) -> None:
    """默认订阅者：把事件翻译回原来那种中文日志（DESIGN.md 第 7.4 节的关键日志）。"""
    tag = f"[Turn {event.turn}] " if event.turn else ""
    if event.type == "run_start":
        print(f"\n===== Agent 启动: {event.get('query')} =====")
    elif event.type == "turn_start":
        print(f"\n{tag}--- 开始第 {event.turn} 轮决策 ---")
    elif event.type == "message_end":
        role = event.get("role", "assistant")
        if role == "system":
            print("初始化系统提示（首条会话消息）")
        elif role == "tool":
            print(f"{tag}回填工具结果: {str(event.get('content', ''))[:100]}")
        elif role == "user":
            print(f"{tag}注入用户消息: {str(event.get('content', ''))[:100]}")
        else:
            names = [c["function"]["name"] for c in event.get("tool_calls", [])]
            if names:
                print(f"{tag}LLM 决定调用: {', '.join(names)}")
            else:
                print(f"{tag}LLM 给出最终答案")
    elif event.type == "tool_execution_start":
        print(f"{tag}准备执行: {event.get('name')}({event.get('arguments')})")
    elif event.type == "tool_execution_end":
        flag = "错误" if event.get("is_error") else "成功"
        text = str(event.get("content", "")).replace("\n", " ")[:120]
        print(f"{tag}{event.get('name')} → [{flag}] {text}...")
    elif event.type == "turn_end":
        print(f"{tag}本轮结束，回填 {event.get('tool_results', 0)} 条工具结果")
    elif event.type == "queue_drained":
        print(f"{tag}队列 {event.get('queue')} 注入 {event.get('count')} 条: "
              f"{' | '.join(str(x) for x in event.get('contents', []))}")
    elif event.type == "context_built":
        print(f"{tag}上下文投影: 内部 {event.get('before')} 条 → 发送 {event.get('after')} 条 "
              f"(roles: {', '.join(event.get('roles', []))})")
    elif event.type == "agent_end":
        reason = event.get("reason")
        if reason == "stop":
            print(f"\nAgent 结束: 模型给出最终答案")
        elif reason == "max_turns":
            print(f"\nAgent 结束: 达到最大轮数，强制终止")
        elif reason == "aborted":
            print(f"\nAgent 结束: 已中止（队列里的消息仍保留）")
        else:
            print(f"\nAgent 结束: {reason} — {event.get('error_message')}")
