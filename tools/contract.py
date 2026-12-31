"""★ 工具执行契约：参数校验 + 结构化结果。

设计动机（对应 pi 的 `packages/ai/src/utils/validation.ts` 和 `AgentToolResult`）：
模型返回的参数是**不可信输入**：可能缺字段、类型写成字符串、JSON 被截断成半截。
直接 `handler(**args)` 会把 TypeError 变成"工具执行出错"，模型只知道错了，
但不知道错在哪个字段、当时传了什么，重试成功率低。

三件事在这里定死：
1. `validate_arguments`：按 JSON Schema 的**最小子集**校验并做类型强转（coerce）。
   失败抛 `ValidationError`，错误文本带字段路径 + 原始参数，模型能直接据此改正。
2. `ToolResult`：工具结果分 `content`（给模型）和 `details`（给 UI/日志，不进上下文），
   并用 `is_error` 显式标记失败，而不是把"错误"伪装成一段普通文本。
3. `to_message`：把结果转成 OpenAI 协议要求的 tool 消息，靠 tool_call_id 配对。

刻意简化：这是手写的最小校验器，只覆盖 type / required / coerce。
生产里应该直接换 pydantic 或 jsonschema（校验器本身不是要理解的重点，
重点是"执行前校验、失败变成错误 toolResult 回给模型"这个位置）。
"""

import json
from dataclasses import dataclass, field
from typing import Any


class ValidationError(Exception):
    """参数校验失败。message 已经是格式化好、可以直接给模型看的文本。"""


@dataclass
class ToolResult:
    """一次工具调用的最终结果。"""

    content: str  # 给模型看的纯文本（进 messages）
    is_error: bool = False  # 失败标记：事件流、日志、评估脚本都靠它区分
    details: dict[str, Any] = field(default_factory=dict)  # 给 UI/日志看，不进上下文

    @classmethod
    def ok(cls, content: str, **details: Any) -> "ToolResult":
        """构造成功结果；details 用关键字传，例如 ok(text, elapsed_ms=12)。"""
        return cls(content=content, is_error=False, details=dict(details))

    @classmethod
    def error(cls, message: str, **details: Any) -> "ToolResult":
        """构造失败结果。注意：失败也是一条正常的 toolResult，循环不中断。"""
        return cls(content=message, is_error=True, details=dict(details))

    def to_message(self, tool_call_id: str) -> dict:
        """转成 `{"role": "tool", ...}` 消息，tool_call_id 与 assistant 的调用配对。"""
        return {"role": "tool", "tool_call_id": tool_call_id, "content": self.content}


def format_error(title: str, errors: list[str], raw_args: Any) -> str:
    """统一的错误文本格式：错在哪 + 原始参数。原始参数是模型自我修正的关键线索。"""
    lines = [title, *[f"  - {e}" for e in errors], "", "收到的原始参数：", json.dumps(raw_args, ensure_ascii=False, default=str)]
    return "\n".join(lines)


def _coerce(value: Any, expected: str) -> tuple[bool, Any]:
    """尝试把 value 强转成 expected 类型，返回 (是否成功, 转换后的值)。

    模型常犯的错：把整数写成 "42"、把布尔写成 "true"、把数组写成单个值。
    先强转再判定，比直接报错更容易让循环自己恢复（对应 pi 的 `{ coerce: true }`）。
    """
    if expected == "string":
        if isinstance(value, str):
            return True, value
        if isinstance(value, (int, float, bool)):
            return True, str(value)
        return False, value
    if expected == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return True, value
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return True, int(value.strip())
        return False, value
    if expected == "number":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return True, value
        if isinstance(value, str):
            try:
                return True, float(value.strip())
            except ValueError:
                return False, value
        return False, value
    if expected == "boolean":
        if isinstance(value, bool):
            return True, value
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return True, value.strip().lower() == "true"
        return False, value
    if expected == "array":
        if isinstance(value, list):
            return True, value
        return True, [value]  # 单值 → 单元素数组
    if expected == "object":
        return isinstance(value, dict), value
    return True, value  # 未知类型不拦，交给 handler 自己处理


def validate_arguments(schema: dict, raw_args: Any) -> dict:
    """按工具 schema 校验并强转参数；成功返回新 dict，失败抛 ValidationError。

    schema 形如 registry 里登记的 `{"type": "function", "function": {...}}`，
    真正用到的是 `function.parameters`（JSON Schema 的 properties / required / type）。
    """
    spec = schema["function"]["parameters"]
    properties: dict = spec.get("properties", {})
    required: list[str] = spec.get("required", [])

    if not isinstance(raw_args, dict):
        raise ValidationError(format_error("参数校验失败", [f"参数应为对象，实际为 {type(raw_args).__name__}"], raw_args))

    # 拷贝一份：强转和后续钩子改写都不能污染 transcript 里的原始 toolCall
    args = dict(raw_args)
    errors: list[str] = []

    for key in required:
        if key not in args or args[key] is None:
            errors.append(f"{key}: 缺少必填参数")

    for key, value in args.items():
        prop = properties.get(key)
        if not prop:
            continue  # 额外字段不拦：模型偶尔会多给参数，交给 handler 忽略即可
        expected = prop.get("type")
        if not expected:
            continue
        ok, converted = _coerce(value, expected)
        if not ok:
            errors.append(f"{key}: 期望 {expected}，实际收到 {type(value).__name__} ({value!r})")
        else:
            args[key] = converted

    if errors:
        name = schema["function"]["name"]
        raise ValidationError(format_error(f'工具 "{name}" 参数校验失败', errors, raw_args))
    return args
