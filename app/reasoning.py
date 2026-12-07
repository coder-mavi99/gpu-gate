"""reasoning_effort 请求校验/注入。

硬约束：
- 默认思考 low；显式 none/off/enable_thinking=false/auto_disable_thinking_with_tools
  一律 400，不提供关思考能力。
- high/max 等规范到 xhigh；绝不允许 xhigh 静默降 low。
- 客户端显式值优先于模型/UI 默认；两处显式冲突 400。
- 只加字段，不改 messages/tools/max_tokens 等原有内容；<|think_off|> 标记不修改，
  直接拒绝请求。
- Anthropic /v1/messages 与 Responses 使用各自原生字段，不塞 OpenAI 专属结构。
"""
from __future__ import annotations

from typing import Any

from .model_routes import (
    ModelRoute,
    ReasoningDisabledError,
    ReasoningError,
    ReasoningUnsupportedError,
    canonical_reasoning,
    normalize_effort,
)

THINK_OFF_MARKER = "<|think_off|>"

# WebUI 的 /apply-template 和 chat 一样走模板参数，必须执行同一套禁止关闭/档位注入。
OPENAI_REASONING_PATHS = {
    "/v1/chat/completions",
    "/apply-template",
}
# raw completion / 非生成端点不能假装应用了模板档位；显式传控制字段要明确 400。
RAW_COMPLETION_PATHS = {
    "/v1/completions",
    "/completion",
    "/completions",
}
ANTHROPIC_PATHS = {"/v1/messages"}
RESPONSES_PATHS = {"/v1/responses"}
# 这些端点不做 reasoning 注入，但仍走模型路由/响应头。
NO_REASONING_PATHS = {
    "/v1/embeddings", "/embedding", "/embeddings",
    "/infill", "/rerank", "/v1/rerank",
    "/tokenize", "/detokenize",
}
_UNSUPPORTED_REASONING_KEYS = (
    "reasoning_effort", "chat_template_kwargs", "enable_thinking",
    "auto_disable_thinking_with_tools", "thinking", "output_config",
)


def _bad(message: str, code: str = "invalid_reasoning") -> ReasoningError:
    return ReasoningError(message, code=code)


def _type_error(field: str, value: Any, expected: str) -> ReasoningError:
    return _bad(
        f"{field} 必须是{expected}，收到 {type(value).__name__}",
        code="invalid_reasoning_type",
    )


def _text_blobs(value: Any) -> list[str]:
    """从 content 中提取文本；不修改原对象。"""
    out: list[str] = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, list):
        for part in value:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                for key in ("text", "content"):
                    v = part.get(key)
                    if isinstance(v, str):
                        out.append(v)
                    elif isinstance(v, list):
                        out.extend(_text_blobs(v))
    elif isinstance(value, dict):
        for key in ("text", "content", "input", "instructions"):
            if key in value:
                out.extend(_text_blobs(value[key]))
    return out


def reject_think_off(body: dict[str, Any]) -> None:
    """检测会关闭思考的特殊标记；只读，不悄悄删改消息。"""
    candidates: list[str] = []
    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role in ("user", "system", "developer"):
                candidates.extend(_text_blobs(msg.get("content")))
    for key in ("system", "prompt", "input", "instructions"):
        if key in body:
            candidates.extend(_text_blobs(body.get(key)))
    for text in candidates:
        if THINK_OFF_MARKER in text:
            raise ReasoningDisabledError(
                f"请求文本包含关闭思考标记 {THINK_OFF_MARKER}，本 gate 不支持关闭思考；"
                "请删除该标记后重试")


def reject_close_controls(body: dict[str, Any]) -> None:
    """全端点前置检查：任何顶层关闭思考开关都 400，而不是被端点静默忽略。"""
    if "enable_thinking" in body:
        v = body["enable_thinking"]
        if not isinstance(v, bool):
            raise _type_error("enable_thinking", v, "布尔值")
        if v is False:
            raise ReasoningDisabledError("不支持关闭思考：enable_thinking=false")
    if "auto_disable_thinking_with_tools" in body:
        v = body["auto_disable_thinking_with_tools"]
        if not isinstance(v, bool):
            raise _type_error("auto_disable_thinking_with_tools", v, "布尔值")
        if v is True:
            raise ReasoningDisabledError(
                "不支持 auto_disable_thinking_with_tools=true（会关闭思考）")


def _reject_unsupported_reasoning_fields(path: str, body: dict[str, Any]) -> None:
    present = [k for k in _UNSUPPORTED_REASONING_KEYS if k in body]
    if present:
        raise ReasoningUnsupportedError(
            f"{path} 不支持 reasoning 控制字段 {', '.join(present)}；"
            "该端点不应用模板/native 思考档位，gate 不会静默吞掉")


def reasoning_applied(path: str) -> bool:
    """该端点是否由 gate 真正注入了模板/native 思考结构。"""
    path = path.rstrip("/") or "/"
    return path in OPENAI_REASONING_PATHS or path in ANTHROPIC_PATHS or path in RESPONSES_PATHS


def _validate_chat_template_kwargs(kwargs: Any) -> dict[str, Any]:
    if not isinstance(kwargs, dict):
        raise _type_error("chat_template_kwargs", kwargs, "JSON object")
    out = dict(kwargs)
    if "reasoning_effort" in out:
        normalize_effort(out["reasoning_effort"], field="chat_template_kwargs.reasoning_effort")
    if "enable_thinking" in out:
        v = out["enable_thinking"]
        if not isinstance(v, bool):
            raise _type_error("chat_template_kwargs.enable_thinking", v, "布尔值")
        if v is False:
            raise ReasoningDisabledError(
                "不支持关闭思考：chat_template_kwargs.enable_thinking=false")
    if "auto_disable_thinking_with_tools" in out:
        v = out["auto_disable_thinking_with_tools"]
        if not isinstance(v, bool):
            raise _type_error(
                "chat_template_kwargs.auto_disable_thinking_with_tools", v, "布尔值")
        if v is True:
            raise ReasoningDisabledError(
                "不支持 auto_disable_thinking_with_tools=true（会关闭思考）")
    return out


def _openai_effective(body: dict[str, Any], route: ModelRoute) -> tuple[str, dict[str, Any]]:
    top_present = "reasoning_effort" in body
    top_value = body.get("reasoning_effort")
    top_eff = None
    if top_present:
        top_eff = normalize_effort(top_value, field="reasoning_effort")

    kwargs = _validate_chat_template_kwargs(body.get("chat_template_kwargs", {}))
    kw_eff = None
    if "reasoning_effort" in kwargs:
        kw_eff = normalize_effort(
            kwargs["reasoning_effort"],
            field="chat_template_kwargs.reasoning_effort",
        )

    if top_eff is not None and kw_eff is not None and top_eff != kw_eff:
        raise _bad(
            f"reasoning_effort 冲突：顶层={top_eff}, "
            f"chat_template_kwargs={kw_eff}",
            code="reasoning_conflict",
        )

    if "enable_thinking" in body:
        v = body["enable_thinking"]
        if not isinstance(v, bool):
            raise _type_error("enable_thinking", v, "布尔值")
        if v is False:
            raise ReasoningDisabledError("不支持关闭思考：enable_thinking=false")

    if "auto_disable_thinking_with_tools" in body:
        v = body["auto_disable_thinking_with_tools"]
        if not isinstance(v, bool):
            raise _type_error("auto_disable_thinking_with_tools", v, "布尔值")
        if v is True:
            raise ReasoningDisabledError(
                "不支持 auto_disable_thinking_with_tools=true（会关闭思考）")

    explicit = top_eff if top_eff is not None else kw_eff
    effective = explicit or route.reasoning_effort or "low"
    kwargs["reasoning_effort"] = effective
    kwargs["enable_thinking"] = True
    body["reasoning_effort"] = effective
    body["chat_template_kwargs"] = kwargs
    return effective, body


def _responses_effective(body: dict[str, Any], route: ModelRoute) -> tuple[str, dict[str, Any]]:
    if "reasoning_effort" in body or "chat_template_kwargs" in body:
        raise _bad(
            "/v1/responses 不支持顶层 reasoning_effort/chat_template_kwargs；"
            "请使用 Responses 原生 reasoning.effort 字段",
            code="reasoning_unsupported_field",
        )
    existing = body.get("reasoning")
    if existing is not None and not isinstance(existing, dict):
        raise _type_error("reasoning", existing, "JSON object")
    reasoning = dict(existing or {})
    explicit = None
    if "effort" in reasoning:
        explicit = normalize_effort(reasoning["effort"], field="reasoning.effort")
    effective = explicit or route.reasoning_effort or "low"
    reasoning["effort"] = effective
    body["reasoning"] = reasoning
    return effective, body


def _anthropic_budget(effective: str) -> int:
    """native thinking 预算；不接受 effort 冒充，也不按 max_tokens 缩小。

    固定 NInfer 源码明确允许 budget >= max_tokens（输出上限先到），因此绝不
    修改客户端 max_tokens，也不把 512 输出夹成 511 的非法 budegt。
    """
    return {"low": 2048, "medium": 8192, "xhigh": 32768}[effective]


def _anthropic_effective(body: dict[str, Any], route: ModelRoute) -> tuple[str, dict[str, Any]]:
    if "reasoning_effort" in body or "chat_template_kwargs" in body:
        raise _bad(
            "/v1/messages 不支持 OpenAI 的 reasoning_effort/chat_template_kwargs；"
            "请使用 Anthropic 原生 output_config.effort / thinking 字段",
            code="reasoning_unsupported_field",
        )

    # 档位来自 native output_config.effort；budget 只是 thinking 预算，不能反推档位。
    existing = body.get("output_config")
    if existing is not None and not isinstance(existing, dict):
        raise _type_error("output_config", existing, "JSON object")
    output_config = dict(existing or {})
    explicit = None
    if output_config.get("effort") is not None:
        explicit = normalize_effort(
            output_config["effort"], field="output_config.effort")
    effective = explicit or route.reasoning_effort or "low"
    output_config["effort"] = effective

    thinking = body.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, dict):
            raise _type_error("thinking", thinking, "JSON object")
        thinking = dict(thinking)
        ttype = thinking.get("type")
        if ttype in ("disabled", "between_tools"):
            raise ReasoningDisabledError(
                f"不支持关闭思考：thinking.type={ttype}")
        if ttype not in ("adaptive", "enabled"):
            raise ReasoningUnsupportedError(
                f"不支持的 thinking.type={ttype!r}；只支持 adaptive/enabled")
        if ttype == "enabled":
            budget = thinking.get("budget_tokens")
            if (not isinstance(budget, int) or isinstance(budget, bool)
                    or budget < 1024):
                raise ReasoningError(
                    "thinking.budget_tokens 必须是 >=1024 的整数（native 要求）；"
                    "小输出请改用 thinking.type=adaptive",
                    code="invalid_reasoning_budget",
                )
        body["thinking"] = thinking
        body["output_config"] = output_config
        return effective, body

    # 未显式指定 thinking：优先选 native 合法结构。max_tokens < 1024 时
    # enabled 的 budget 无法合法，改用 adaptive，而不是偷偷抬高输出预算。
    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens < 1024:
        body["thinking"] = {"type": "adaptive"}
    else:
        body["thinking"] = {
            "type": "enabled",
            "budget_tokens": _anthropic_budget(effective),
        }
    body["output_config"] = output_config
    return effective, body


def apply_reasoning(path: str, body: dict[str, Any], route: ModelRoute) -> tuple[str, dict[str, Any]]:
    """按端点注入 reasoning，返回 (effective_effort, 新 body)。"""
    path = path.rstrip("/") or "/"
    reject_think_off(body)
    reject_close_controls(body)
    if path in ANTHROPIC_PATHS:
        return _anthropic_effective(body, route)
    if path in RESPONSES_PATHS:
        return _responses_effective(body, route)
    if path in OPENAI_REASONING_PATHS:
        return _openai_effective(body, route)
    if path in RAW_COMPLETION_PATHS or path in NO_REASONING_PATHS:
        _reject_unsupported_reasoning_fields(path, body)
        return route.reasoning_effort or "low", body
    # 其它受保护端点（未来协议）不塞未知结构，只做模型路由。
    return route.reasoning_effort or "low", body


# 只有 OpenAI 形状的 chat 端点注入采样参数；/v1/responses 与 /v1/messages 的
# 采样字段结构不同，绝不硬塞。
SAMPLING_PATHS = {"/v1/chat/completions"}


def apply_sampling(
    path: str, body: dict[str, Any], route: ModelRoute
) -> list[str]:
    """按路由补采样默认值（官方推荐），返回被补上的键名。

    硬约束：只填客户端**没给**的键；显式值（含 0 / false 语义的 0.0）永远优先。
    """
    path = path.rstrip("/") or "/"
    defaults = getattr(route, "sampling", None) or {}
    if not defaults or path not in SAMPLING_PATHS:
        return []
    applied: list[str] = []
    for key, value in defaults.items():
        if key not in body:
            body[key] = value
            applied.append(key)
    return applied
