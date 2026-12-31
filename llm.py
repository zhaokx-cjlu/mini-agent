"""LLM 调用封装：只负责与 OpenAI 兼容接口通信，并解析 tool_calls。

本模块不含任何 agent 逻辑——"决策"全部发生在 agent.py 的循环里，
这里只隔离 HTTP 调用和响应解析，方便以后更换模型供应商。

★ 批次一新增：StreamFn 契约（对应 pi `packages/agent/src/types.ts:19-37`）
    `chat()` **永远不抛异常**，失败一律编码进返回值：
        LLMResponse(stop_reason="error", error_message="...")
    循环层只需检查 stop_reason 一个字段，日志/UI/持久化也只认一种对象。
    原来网络断、鉴权失败、限流都会把异常冒到 run_agent 直接崩掉，这是最脆的一环。

stop_reason 取值（对齐 pi 的 StopReason，做了最小化简）：
    "tool_use"  模型发起了工具调用
    "stop"      模型给出最终答案
    "length"    输出被截断（参数 JSON 可能残缺，循环层会拒绝执行这一批工具）
    "error"     调用失败（鉴权/网络/限流/缺 key）
    "aborted"   调用被中止（预留给后续批次的 abort/Ctrl-C）
"""

import os
from dataclasses import dataclass

import httpx
from openai import AsyncOpenAI

# 模型名可用环境变量覆盖（如换成 deepseek / qwen 等 OpenAI 兼容服务）
MODEL = os.environ.get("LLM_MODEL", "Xing4.1-Preview")

# 注意：这里用 get + 占位值，而不是 os.environ["XING_API_KEY"]。
# 模块导入时不应该因为没配 key 就炸——教学/验证脚本要能在零配置下跑。
# 真要发请求时，chat() 会把"没配 key"编码成 stop_reason="error"，由循环层决定怎么展示。
API_KEY = os.environ.get("XING_API_KEY", "")

_client = AsyncOpenAI(
    api_key=API_KEY or "missing-key",
    base_url="https://api-maas.teleai.com.cn/v1",
    timeout=60,
    max_retries=1,
    # 电信 MaaS 是国内接口，trust_env=False 绕过终端代理变量，避免走海外节点超时
    http_client=httpx.AsyncClient(trust_env=False),
)


@dataclass
class FunctionCall:
    name: str
    arguments: str  # 原始 JSON 字符串，由 agent 层负责 json.loads


@dataclass
class ToolCall:
    """模型发起的一次工具调用请求"""

    id: str  # 模型生成的调用 id，tool 结果消息靠它与本请求配对
    function: FunctionCall


@dataclass
class LLMResponse:
    """一次 LLM 调用的统一返回值：成功和失败长得一样，只差 stop_reason。"""

    content: str | None  # 模型的文本回复；发起工具调用时通常为 None
    tool_calls: list[ToolCall]
    # 可直接 append 进 messages 的 assistant 消息（含 tool_calls 原始字段）。
    # 必须保留原始 tool_calls（尤其是 id），下一轮 LLM 才能对应上 tool 结果。
    message: dict
    stop_reason: str = "stop"
    error_message: str | None = None


def _error_response(message: str, stop_reason: str = "error") -> LLMResponse:
    """把一次失败包装成"正常的" LLMResponse。循环层看到 stop_reason 就知道该收工了。"""
    return LLMResponse(
        content=None,
        tool_calls=[],
        # pi 会把失败做成一条 assistant 消息留在 transcript 里；本 demo 不写进上下文，
        # 只作为事件 + 返回值交给调用方（避免"错误说明"被后续轮次误当成模型的发言）。
        message={"role": "assistant", "content": None},
        stop_reason=stop_reason,
        error_message=message,
    )


async def chat(messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
    """发起一次 LLM 调用，返回统一格式的 LLMResponse。

    ★ StreamFn 契约：不向循环层抛异常。测试脚本可以注入一个假的 chat 来替换本函数。
    """
    if not API_KEY:
        return _error_response("未配置 XING_API_KEY，无法调用模型（教学脚本可用假 chat 注入）。")

    kwargs = {}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"  # 由模型自行决定是否调用工具

    try:
        resp = await _client.chat.completions.create(
            model=MODEL,
            messages=messages,
            **kwargs,
        )
    except Exception as e:
        # ① 失败编码进数据：鉴权失败、限流、超时、连接断，全都走这一条路径
        return _error_response(f"{type(e).__name__}: {e}")

    msg = resp.choices[0].message
    raw_calls = msg.tool_calls or []

    tool_calls = [
        ToolCall(
            id=tc.id,
            function=FunctionCall(name=tc.function.name, arguments=tc.function.arguments or "{}"),
        )
        for tc in raw_calls
    ]

    # 构造可直接回填进 messages 的 assistant 消息
    assistant_message: dict = {"role": "assistant", "content": msg.content}
    if tool_calls:
        assistant_message["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in raw_calls
        ]

    # ② finish_reason == "length" 要单独标记：输出被截断时，工具参数可能是
    #    provider "抢救解析"出来的合法但残缺的 JSON，执行它比不执行更危险。
    #    pi 的做法是把这一批工具调用全部变成错误 toolResult（不执行），我们在 agent.py 照做。
    finish_reason = resp.choices[0].finish_reason
    stop_reason = "length" if finish_reason == "length" else ("tool_use" if tool_calls else "stop")

    return LLMResponse(
        content=msg.content,
        tool_calls=tool_calls,
        message=assistant_message,
        stop_reason=stop_reason,
    )
