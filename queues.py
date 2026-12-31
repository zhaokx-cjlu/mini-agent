"""★ 待注入消息队列（功能 7，对应 pi `agent/src/agent.ts` 的 PendingMessageQueue）。

问题：agent 跑了 30 秒，用户发现方向错了，发一句「停，先别改测试」。这条消息该什么时候进上下文？
- 立刻插进 messages：可能落在 assistant 的 toolCall 和它的 toolResult 之间，
  provider 重放时会直接拒绝（工具结果必须紧跟调用请求）。
- 等整个任务跑完：太晚，模型可能已经沿着错方向又跑了好几轮。

两种用户意图要分开：
| 意图 | 例子 | 期望时机 |
|---|---|---|
| steering（纠偏） | 「不对，用 pnpm 不是 npm」 | 当前这批工具执行完，**下一次调模型前** |
| follow-up（追加任务） | 「顺便把 README 也更新了」 | 当前任务**完全结束**后 |

所以：两条队列 + 只在 **turn 边界**（工具批次之后、模型调用之前）注入。
为什么不中途打断工具：工具可能有副作用，打到一半的状态比跑完更糟。
Pi 的选择是「让这一批跑完，但不让模型再基于旧方向继续推理」。
"""

from dataclasses import dataclass, field

# "one-at-a-time"：一次只取最旧一条（用户连发三条，模型分三个 turn 依次看到）
# "all"：一次全给（实现简单，但多条 steering 可能互相覆盖）
QueueMode = str


@dataclass
class PendingMessageQueue:
    """20 行级别的队列实现，和 pi 的 `PendingMessageQueue` 同构。"""

    mode: QueueMode = "one-at-a-time"
    _messages: list[dict] = field(default_factory=list)

    def enqueue(self, message: dict) -> None:
        """入队。纯同步：用户可能在事件循环外/另一个协程里调用 steer()。"""
        self._messages.append(message)

    def peek(self) -> list[dict]:
        """只看不取。UI 想显示「排队中」时用得着（pi 在 AgentSession 里做文本镜像）。"""
        if self.mode == "all":
            return list(self._messages)
        first = self._messages[0] if self._messages else None
        return [first] if first else []

    def drain(self) -> list[dict]:
        """取出本轮要注入的消息，并从队列里移除。"""
        drained = self.peek()
        self._messages = self._messages[len(drained):]
        return drained

    def clear(self) -> list[dict]:
        """清空并返回被丢弃的消息。**abort 不调用它**——中止 run 不该丢用户输入。"""
        dropped = list(self._messages)
        self._messages = []
        return dropped

    def __len__(self) -> int:
        return len(self._messages)
