"""★ 两层消息类型与唯一转换边界（功能 8，对应 pi 的 `AgentMessage` / `convertToLlm`）。

两个独立的问题：

**A. 应用里的消息种类比模型能懂的多。**
LLM 只认四种角色（本 demo 沿用 OpenAI 命名：`system` / `user` / `assistant` / `tool`；
pi 把工具结果叫 `toolResult`）。但真实 agent 还会有：只给 UI 看的状态消息、
扩展注入的补充上下文、以及将来批次三的压缩摘要 / 分支摘要。
如果把这些都塞进「发给模型的消息」类型，类型会变成大杂烩，每接一个 provider 都要处理一遍。

**B. 发给模型的上下文，不等于应用内部保存的历史。**
压缩、裁剪、隐藏工具声明都是「改请求，不改历史」：历史永远完整，
请求是历史的一次**投影**。这是后面做会话压缩的理论基础。

解法（与 pi 同构）：
    AgentMessage[]  ──transform_context──▶ AgentMessage[]  ──convert_to_llm──▶ LLM Message[]
                     （裁剪/压缩/投影，仍用应用类型）        （改类型：自定义 role 转 user 文本或丢弃）

这是循环和模型之间**唯一**的边界。循环、队列、事件、未来的持久化都只认应用内部消息。
"""

from typing import Callable

# 模型认识的四种角色（OpenAI 协议形状）
LLM_ROLES = frozenset({"system", "user", "assistant", "tool"})

# 自定义角色：转成一条 user 文本进上下文
#   summary：压缩/分支摘要。对模型来说就是「之前的历史总结如下」这条 user 消息，
#            模型根本不知道发生过压缩（pi 的 convertToLlm 也是这么做的）
#   note / custom：扩展注入的补充上下文
CONTEXT_TEXT_ROLES = frozenset({"summary", "note", "custom"})

# 只给 UI/日志看，不进上下文（也可对任意消息设置 exclude_from_context=True）
EXCLUDED_ROLES = frozenset({"status"})

SUMMARY_PREFIX = "以下是之前对话的摘要（供续接，不是用户的新问题）：\n"
SUMMARY_SUFFIX = "\n请结合这段摘要和后面的对话继续。"
NOTE_PREFIX = "[补充上下文] "

TransformContext = Callable[[list[dict]], list[dict]]
ConvertToLlm = Callable[[list[dict]], list[dict]]


class UnknownMessageRole(Exception):
    """出现了 convert_to_llm 不认识的角色。

    这是**开发期错误**而非运行时失败：等价于 pi 里 `const _exhaustiveCheck: never = m`
    的穷尽检查——加了新角色就必须回来这里显式处理，不能悄悄丢掉。
    """


def is_llm_message(msg: dict) -> bool:
    """判断一条应用内部消息是不是模型原生能懂的形状。"""
    return msg.get("role") in LLM_ROLES


def default_transform_context(messages: list[dict]) -> list[dict]:
    """默认投影：恒等变换。注入自定义函数时可以裁剪、替换、丢弃历史里的任意条目。"""
    return list(messages)


def default_convert_to_llm(messages: list[dict]) -> list[dict]:
    """★ 唯一的类型翻译点：应用消息 → 模型消息。

    规则（对照 pi `coding-agent/src/core/messages.ts` 的 switch）：
      - 标准四角色：原样（浅拷贝，防止后续处理污染内部历史）
      - status / exclude_from_context：丢弃
      - summary / note / custom：转成一条 user 文本
      - 未知 role：抛 UnknownMessageRole（穷尽检查）
    """
    out: list[dict] = []
    for msg in messages:
        role = msg.get("role")
        if msg.get("exclude_from_context") or role in EXCLUDED_ROLES:
            continue
        if role in LLM_ROLES:
            out.append(dict(msg))
        elif role == "summary":
            out.append({"role": "user", "content": SUMMARY_PREFIX + str(msg.get("content", "")) + SUMMARY_SUFFIX})
        elif role in ("note", "custom"):
            out.append({"role": "user", "content": NOTE_PREFIX + str(msg.get("content", ""))})
        else:
            raise UnknownMessageRole(
                f"未知消息角色 {role!r}：请在 messages.convert_to_llm 里显式处理（穷尽检查）。"
            )
    return out


def build_llm_messages(
    messages: list[dict],
    transform_context: TransformContext | None = None,
    convert_to_llm: ConvertToLlm | None = None,
) -> tuple[list[dict], list[dict]]:
    """★ 边界入口：先 transform（改内容），再 convert（改类型）。

    返回 `(projected, llm_messages)`，多返回一份投影是为了让事件流能观测
    「投影前后各有多少条、什么角色」——教学和调试都靠它。
    两个钩子都不许抛运行时异常，否则事件序列会断（pi types.ts:203 同款约定）。
    """
    transform = transform_context or default_transform_context
    convert = convert_to_llm or default_convert_to_llm
    projected = transform(messages)
    return projected, convert(projected)
