"""llama 侧代理：OpenAI 兼容 API + llama 自带 WebUI 透传。

两个关键处理：

1. **流式前必须 drain 请求体**（mitmproxy 官方点名的 FastAPI 陷阱）
   不读请求体就开始流式响应 → 关连接时内核发 TCP RST → mitm 侧丢响应尾部。
   表现为偶发丢最后一个 SSE chunk，一周一次，极难查。
   → 所有流式路径先 `await request.body()`。

2. **GPU 忙时快速 503 而非傻等**
   客户端 的 fallback 只在 429/500/502/503 且重试耗尽后触发。
   宁可 45 秒后 503 让它走云端，也不要阻塞到 stale_timeout 被判死链。
   注意：客户端侧务必配 retry_count: 0，否则等待时间会被重试乘几倍。
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Awaitable

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from ..model_routes import (
    InvalidModelError, ModelRoute, ModelRouteError, ReasoningError,
    UnknownModelError, registry_error_payload,
)
from ..reasoning import apply_reasoning, apply_sampling, reasoning_applied
from ..scheduler import GpuBusy, ModelUnavailable, Scheduler
from .core import forward_request_headers, has_dot_segment, response_headers, upstream_url
from .responses import raw_response, raw_streaming_response
from .ui_streams import SharedSSEStream

# Basalt 自带状态页的 SSE 端点。全进程只维护一条上游流，广播给所有浏览器：
# 直通的话每个页面各占一个上游槽位，而 Basalt v0.7.2 的槽位断开不释放
# （实测 8 条 ESTAB 归零后仍报满），刷新 8 次页面就永久 503。
# 详见 app/proxy/ui_streams.py 文件头。
UI_STREAMS: dict[str, SharedSSEStream] = {
    "/api/state/stream": SharedSSEStream("state", history=1),
    "/api/logs/stream": SharedSSEStream("logs", history=64),
}

# llama.cpp 官方保证这些端点不重置 idle 计时、不触发模型重载，
# 因此不需要争抢 GPU，可直接透传（WebUI 轮询它们）
SAFE_PATHS = {"/health", "/props", "/models", "/v1/models", "/metrics", "/slots"}

# 需要 GPU 的推理端点
INFERENCE_PREFIXES = (
    "/v1/chat/completions", "/v1/completions", "/v1/embeddings",
    "/v1/messages", "/v1/responses", "/completion", "/completions", "/infill",
    "/embedding", "/embeddings", "/rerank", "/v1/rerank", "/apply-template",
    "/tokenize", "/detokenize",
)


logger = logging.getLogger(__name__)


def apply_system_prompt(path: str, payload: dict, route) -> str:
    """把路由的 system_prompt 注入请求。返回 applied 状态，写进响应头便于排障。

    - mode=missing（默认）：客户端已经给了 system 就不动，尊重客户端。
    - mode=always：无论是谁给过 system，都把路由人设前置（用空行分隔）。
    - OpenAI chat 用 messages[0] 的 system；`/v1/messages` 用顶层 system；
      `/v1/responses` 用 instructions。
    """
    text = (getattr(route, "system_prompt", "") or "").strip()
    if not text:
        return "none"
    mode = getattr(route, "system_prompt_mode", "missing") or "missing"
    if path.startswith("/v1/messages"):
        cur = payload.get("system")
        if cur in (None, "", []):
            payload["system"] = text
            return "set"
        if mode != "always":
            return "kept"
        if isinstance(cur, str):
            payload["system"] = text + "\n\n" + cur
        elif isinstance(cur, list):
            payload["system"] = [{"type": "text", "text": text}] + cur
        else:
            payload["system"] = text
        return "prepend"
    if path.startswith("/v1/responses"):
        cur = payload.get("instructions")
        if not cur:
            payload["instructions"] = text
            return "set"
        if mode != "always":
            return "kept"
        payload["instructions"] = text + "\n\n" + str(cur)
        return "prepend"
    msgs = payload.get("messages")
    if not isinstance(msgs, list):
        return "none"
    has_system = any(
        isinstance(m, dict) and m.get("role") in ("system", "developer")
        for m in msgs
    )
    if not has_system:
        payload["messages"] = [{"role": "system", "content": text}] + msgs
        return "insert"
    if mode != "always":
        return "kept"
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("system", "developer"):
            continue
        content = m.get("content")
        if isinstance(content, str):
            m["content"] = text + "\n\n" + content
        elif isinstance(content, list):
            content.insert(0, {"type": "text", "text": text})
        return "prepend"
    return "none"


def strip_unsupported(payload: dict, names) -> list[str]:
    """删掉下游传了但当前引擎不支持的参数，返回被删的名单。

    只删「非空」值：None / {} / [] / "" 不算请求该参数 —— 多槽引擎对空
    logit_bias 是接受的（实测 200），删掉反而盖住客户端的显式语义。
    被删的名字写进 X-Gpu-Gate-Dropped 响应头，便于下游定位。
    """
    dropped: list[str] = []
    for name in names or ():
        if name not in payload:
            continue
        value = payload[name]
        if value is None:
            continue
        if isinstance(value, (dict, list, str)) and len(value) == 0:
            continue
        payload.pop(name, None)
        dropped.append(name)
    return dropped


class _OwnedResponseStream(httpx.AsyncByteStream):
    """拥有 HTTPX 底层 byte stream 的唯一物理关闭任务。

    HTTPX 在 aiter_raw()/aread() 自然结束时会自行调用 Response.aclose()：
    它先置 is_closed=True，再 await stream.aclose()。若在 await 期间请求被
    cancel，Response 已经被标记 closed，后续 resp.aclose() 是 no-op，物理
    stream 永远没关。因此必须在第一次读取前把 stream 换成这个 owner：

    - owner 创建唯一的 inner.aclose task；
    - 调用者取消只取消 waiter，不取消 close task；
    - 只有 task 真正完成才发布 closed；抛出的 close 异常保留可诊断；
    - 完成物理关闭后，如果 waiter 被取消过，重抛 CancelledError。
    """

    def __init__(self, inner) -> None:
        self._inner = inner
        self._task: asyncio.Task | None = None
        self._closed = False
        self._error: BaseException | None = None

    def __aiter__(self):
        return self._inner.__aiter__()

    def _ensure_task(self) -> asyncio.Task:
        if self._task is None:
            self._task = asyncio.create_task(self._close_inner())
        return self._task

    async def _close_inner(self) -> None:
        try:
            await self._inner.aclose()
        except BaseException as exc:
            self._error = exc
            logger.warning("上游物理 stream 关闭失败: %s: %s",
                           type(exc).__name__, exc)
            raise
        else:
            self._closed = True

    async def aclose(self) -> None:
        if self._closed:
            return
        task = self._ensure_task()
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                # 只取消当前 waiter；close task 必须活到物理关闭完成。
                cancelled = True
                continue
            except BaseException:
                break
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            exc = asyncio.CancelledError("上游物理 stream close task 被取消")
        if exc is not None:
            self._error = exc
            raise exc
        self._closed = True
        if cancelled:
            raise asyncio.CancelledError


def build_llama_router(get_sched) -> APIRouter:
    router = APIRouter()

    def busy_response(exc: GpuBusy, state: str) -> JSONResponse:
        """503 + Retry-After。body 用 OpenAI 错误格式，客户端 能正常解析。"""
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": str(exc.retry_after), "X-Gpu-Gate-State": state},
            content={
                "error": {
                    "message": exc.reason,
                    "type": "server_overloaded",
                    "code": "gpu_busy",
                    "param": None,
                },
                "gpu_gate": {
                    "busy_reason": exc.reason,
                    "state": state,
                    "retry_after_sec": exc.retry_after,
                },
            },
        )

    def unavailable(msg: str, state: str,
                    extra: dict[str, str] | None = None) -> JSONResponse:
        headers = {"Retry-After": "30", "X-Gpu-Gate-State": state}
        if extra:
            headers.update(extra)
        return JSONResponse(
            status_code=503,
            headers=headers,
            content={"error": {"message": msg, "type": "server_error",
                               "code": "llama_unavailable"}},
        )

    def _error_response(
        sched: Scheduler, status_code: int, message: str, code: str, *,
        param: str | None = None, error_type: str = "invalid_request_error",
        extra_headers: dict[str, str] | None = None,
    ) -> JSONResponse:
        headers = {"X-Gpu-Gate-State": sched.lease.state.value}
        if extra_headers:
            headers.update(extra_headers)
        return JSONResponse(
            status_code=status_code,
            headers=headers,
            content={"error": {
                "message": message,
                "type": error_type,
                "code": code,
                "param": param,
            }},
        )

    def _merge_gate_headers(
        base: list[tuple[str, str]], extra: dict[str, str]
    ) -> list[tuple[str, str]]:
        keys = {k.lower() for k in extra}
        return [(k, v) for k, v in base if k.lower() not in keys] + list(extra.items())

    async def _proxy_plain(
        request: Request, sched: Scheduler, body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> Response:
        url = upstream_url(sched.cfg.llama_upstream, request)
        headers = forward_request_headers(request, sched.cfg.llama_upstream)
        assert sched.client is not None
        client = sched.client
        req = client.build_request(
            request.method, url, headers=headers, content=body,
            timeout=httpx.Timeout(connect=10.0, read=1800.0, write=60.0, pool=10.0),
        )
        try:
            # 即使客户端请求是非流式，HTTPX 也会在 aread 自然结束时自行
            # aclose；必须在读取前安装物理 stream owner，否则取消 aread
            # 的隐式关闭会让 pin/slot 先于物理关闭释放。
            resp = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            return unavailable(f"llama 上游不可达: {type(exc).__name__}: {exc}",
                               sched.lease.state.value, extra_headers)
        owned = _OwnedResponseStream(resp.stream)
        resp.stream = owned
        try:
            content = await resp.aread()
        except httpx.HTTPError as exc:
            return unavailable(f"llama 上游读取失败: {type(exc).__name__}: {exc}",
                               sched.lease.state.value, extra_headers)
        finally:
            await owned.aclose()
        # 用 raw_response 保留重复 header（dict() 会把多个 Set-Cookie 压成一个）
        hdrs = response_headers(resp)
        if extra_headers:
            hdrs = _merge_gate_headers(hdrs, extra_headers)
        return raw_response(content, resp.status_code, hdrs)

    async def _proxy_stream(
        request: Request, sched: Scheduler, body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> Response:
        """流式转发。body 已在调用前 drain（防 TCP RST 丢尾部）。"""
        url = upstream_url(sched.cfg.llama_upstream, request)
        headers = forward_request_headers(request, sched.cfg.llama_upstream)
        assert sched.client is not None
        client = sched.client

        req = client.build_request(
            request.method, url, headers=headers, content=body,
            timeout=httpx.Timeout(connect=10.0, read=1800.0, write=60.0, pool=10.0),
        )
        try:
            resp = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            return unavailable(f"llama 上游不可达: {type(exc).__name__}: {exc}",
                               sched.lease.state.value, extra_headers)

        # 在读取第一个字节前建立物理 stream owner；HTTPX 自然结束时的内部
        # aclose 和下面显式 finally 都必须经过它，不能再以 resp.is_closed
        # 或“已调用过 aclose”当物理完成证据。
        owned = _OwnedResponseStream(resp.stream)
        resp.stream = owned

        async def close_upstream_once() -> None:
            """所有路径共用的幂等关闭；只有物理 inner close 完成才返回/释放 pin。

            owner 自己保证跨取消存续与 exactly-once；这里不再创建第二套
            close task，也不吞 CancelledError/close 异常。
            """
            await owned.aclose()

        if resp.status_code >= 400:
            try:
                content = await resp.aread()
            finally:
                # aread 失败/取消也不能漏掉上游 stream 的 close。
                await close_upstream_once()
            hdrs = response_headers(resp)
            if extra_headers:
                hdrs = _merge_gate_headers(hdrs, extra_headers)
            return raw_response(content, resp.status_code, hdrs)

        async def body_iter():
            try:
                async for chunk in resp.aiter_raw():
                    if chunk:
                        yield chunk
            except httpx.HTTPError as exc:
                # 流中断：发一个 SSE 错误事件，别让客户端等到超时
                payload = json.dumps({
                    "error": {"message": f"上游流中断: {type(exc).__name__}: {exc}",
                              "type": "server_error", "code": "upstream_stream_error"}
                })
                yield f"data: {payload}\n\n".encode()
            finally:
                await close_upstream_once()

        hdrs = response_headers(resp)
        if extra_headers:
            hdrs = _merge_gate_headers(hdrs, extra_headers)
        # 关键：ASGI send(headers) 在 body_iter 启动前失败时，生成器 finally 不会执行；
        # 必须让响应对象自身在 __call__ finally 里关闭上游流。
        return raw_streaming_response(
            body_iter(), resp.status_code, hdrs, on_close=close_upstream_once)

    async def _ui_stream_response(
        request: Request, sched: Scheduler, path: str,
    ) -> Response:
        """Basalt UI 状态流：单条上游流 + 多客户端广播。

        为什么两条现成路径都不能走：
        - `_proxy_plain` 会 `aread()` 等完整响应体，而 SSE 永不结束
          → 浏览器拿到 200 却一个字节也收不到，页面永远 Connecting。
        - `_proxy_stream` 是每客户端一条上游流，而 Basalt v0.7.2 的槽位
          断开不释放 → 刷新 8 次就 `Too many UI streams`。
        """
        stream = UI_STREAMS[path]
        url = upstream_url(sched.cfg.llama_upstream, request)
        headers = forward_request_headers(request, sched.cfg.llama_upstream)
        client = sched.client
        assert client is not None

        def reopen() -> Awaitable[httpx.Response]:
            req = client.build_request(
                "GET", url, headers=headers,
                # read=None：SSE 没有"响应结束"这回事，绝不能让读超时掐流
                timeout=httpx.Timeout(connect=10.0, read=None,
                                      write=60.0, pool=10.0),
            )
            return client.send(req, stream=True)

        if not stream.running:
            # 冷启动（或泵已死）：先自己连一次，把上游错误原样透传给
            # 第一个订阅者 —— 槽位满时要让前端看到 503 去重试，不能假装 200。
            try:
                first = await reopen()
            except httpx.HTTPError as exc:
                return unavailable(
                    f"llama 上游不可达: {type(exc).__name__}: {exc}",
                    sched.lease.state.value)
            if first.status_code >= 400:
                try:
                    body = await first.aread()
                finally:
                    await first.aclose()
                return raw_response(body, first.status_code, response_headers(first))
            stream.start(first, reopen)

        hdrs = [
            ("content-type", "text/event-stream; charset=utf-8"),
            ("cache-control", "no-cache, no-transform"),
            ("x-accel-buffering", "no"),
            ("connection", "keep-alive"),
        ]
        return raw_streaming_response(stream.subscribe(), 200, hdrs)

    def self_current_route(registry, sched) -> ModelRoute | None:
        """缺省 model 的当前身份：只认 lease 明确登记的活动配方，猜不到才用默认。"""
        active = sched.lease.active_recipe
        if not active:
            return None
        route = registry.route_for_recipe(active)
        if route is not None:
            return route
        try:
            return registry.resolve(active)
        except ModelRouteError:
            return None

    @router.get("/v1/models")
    async def list_models() -> Response:
        """列注册表里的全部正式模型/别名；绝不因当前没加载而 503。"""
        sched: Scheduler = get_sched()
        if not sched.registry.ok:
            return JSONResponse(
                status_code=503,
                headers={"X-Gpu-Gate-State": sched.lease.state.value},
                content=registry_error_payload(
                    ModelRouteError(sched.registry.error or "注册表为空")),
            )
        return JSONResponse(
            headers={"X-Gpu-Gate-State": sched.lease.state.value},
            content=sched.registry.models_payload(),
        )

    @router.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    )
    async def llama_proxy(request: Request, full_path: str) -> Response:
        sched: Scheduler = get_sched()
        path = "/" + full_path if not full_path.startswith("/") else full_path

        # 安全边界：catch-all 绝不能把 `..` 透传给上游管理端点。
        # 公网 ingress 只看原始 URI，gate 是唯一能兜住这一层的地方。
        if has_dot_segment(path):
            sched.lease.log("invalid_path", f"拒绝穿越路径: {path[:200]}")
            return _error_response(
                sched, 400, "路径不允许包含 .. 段", "invalid_path", param="path")

        # 关键：任何情况下都先 drain 请求体。
        # 流式响应前不读 body → 关连接时 TCP RST → mitm 丢响应尾部。
        body = await request.body()

        needs_model = any(path.startswith(p) for p in INFERENCE_PREFIXES)

        if not needs_model:
            # WebUI 静态资源、/health、/props 等：不抢卡直接透传。
            # llama 容器不在时给个可读的提示，而不是干巴巴 502。
            if not sched.probe.llama_container_running:
                if path in SAFE_PATHS or path.startswith("/v1/models"):
                    return JSONResponse(
                        status_code=503,
                        headers={"X-Gpu-Gate-State": sched.lease.state.value},
                        content={"error": {
                            "message": f"llama 当前未运行（{sched._busy_reason()}）",
                            "type": "server_error", "code": "llama_down"}},
                    )
                return Response(
                    content=_offline_page(sched).encode("utf-8"),
                    status_code=503, media_type="text/html; charset=utf-8",
                    headers={"X-Gpu-Gate-State": sched.lease.state.value},
                )
            if path.rstrip("/") in UI_STREAMS:
                return await _ui_stream_response(request, sched, path.rstrip("/"))
            return await _proxy_plain(request, sched, body)

        # ---- 推理/模型绑定端点：先精确解析 model，再做任何 GPU/Docker 动作 ----
        if not body:
            return _error_response(
                sched, 400, f"{path} 需要 JSON 请求体（含 model）",
                "invalid_json", param="body")
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return _error_response(
                sched, 400, f"请求体不是合法 JSON: {exc}", "invalid_json",
                param="body")
        if not isinstance(payload, dict):
            return _error_response(
                sched, 400, "请求体顶层必须是 JSON object", "invalid_payload",
                param="body")

        registry = sched.registry
        if not registry.ok:
            return JSONResponse(
                status_code=503,
                headers={"X-Gpu-Gate-State": sched.lease.state.value},
                content=registry_error_payload(
                    ModelRouteError(registry.error or "注册表为空")),
            )

        has_model = "model" in payload
        requested = payload.get("model") if has_model else None
        # 缺 model 与显式 null 必须严格区分：显式 null/空/错类型 400，且零副作用；
        # 缺 model 才沿当前已明确匹配的活动模型，避免把已运行的 客户端 切回默认 Qwen。
        if has_model and (requested is None or not isinstance(requested, str)
                          or not requested):
            return _error_response(
                sched, 400, "model 必须是非空字符串；显式 null/空值不会被当成缺省",
                "invalid_model", param="model")
        try:
            if has_model:
                route: ModelRoute = registry.resolve(requested)
            else:
                route = self_current_route(registry, sched) or registry.resolve(None)
        except UnknownModelError as exc:
            # 必须先于任何 Docker/上游动作返回；不能拿旧模型代答。
            sched.lease.log("model_404", f"{path} model={requested!r} → {exc}")
            return _error_response(
                sched, 404, str(exc), "model_not_found", param="model",
                error_type="invalid_request_error")
        except InvalidModelError as exc:
            return _error_response(
                sched, 400, str(exc), "invalid_model", param="model")
        except ModelRouteError as exc:
            return JSONResponse(
                status_code=503,
                headers={"X-Gpu-Gate-State": sched.lease.state.value},
                content=registry_error_payload(exc),
            )

        try:
            effective, payload = apply_reasoning(path, payload, route)
        except ReasoningError as exc:
            sched.lease.log("reasoning_400", f"{path} → {exc.message}")
            return _error_response(
                sched, 400, exc.message, exc.code,
                param="reasoning_effort" if "reasoning" in exc.code
                or "effort" in exc.message else "model")

        # 官方推荐采样参数：只补客户端没给的键，显式值优先。
        sampling_applied = apply_sampling(path, payload, route)
        # 路由级人设：缺 system 时插一条（或 always 模式前置），OpenAI/Anthropic/Responses 三套协议都处理。
        system_applied = apply_system_prompt(path, payload, route)
        # 下游传了、当前引擎不支持的参数（典型：多槽下的 logit_bias）：非空就删，
        # 否则整条请求会被上游 400 掉。删了什么由 X-Gpu-Gate-Dropped 告诉下游。
        dropped = strip_unsupported(payload, sched.cfg.strip_params)
        if dropped:
            sched.lease.log("param_dropped", f"{path} dropped={','.join(dropped)}")

        # 上游只认该配方自己的 alias；把公开模型名稳定改写成 upstream_model。
        payload["model"] = route.upstream_model
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        model_hdr = route.name
        applied = "true" if reasoning_applied(path) else "false"
        gate_headers = {
            "X-Gpu-Gate-Model": model_hdr,
            "X-Gpu-Gate-Recipe": route.recipe,
            "X-Gpu-Gate-Reasoning": effective,
            "X-Gpu-Gate-Reasoning-Applied": applied,
            "X-Gpu-Gate-Sampling": ",".join(sampling_applied) or "none",
            "X-Gpu-Gate-System-Prompt": system_applied,
            "X-Gpu-Gate-Dropped": ",".join(dropped) or "none",
        }
        if isinstance(requested, str) and requested and requested != route.name:
            gate_headers["X-Gpu-Gate-Requested-Model"] = requested

        pin = sched.begin_request_pin(route)
        try:
            await sched.ensure_model_for_request(route, pin)
        except GpuBusy as exc:
            pin.release()
            sched.lease.log("llm_503", f"{path} → 503: {exc.reason}")
            return busy_response(exc, sched.lease.state.value)
        except ModelUnavailable as exc:
            pin.release()
            sched.lease.log("model_503", f"{path} model={route.name!r} → {exc.message}")
            return JSONResponse(
                status_code=503,
                headers={
                    "Retry-After": str(exc.retry_after),
                    "X-Gpu-Gate-State": sched.lease.state.value,
                    "X-Gpu-Gate-Model": model_hdr,
                    "X-Gpu-Gate-Recipe": route.recipe,
                    "X-Gpu-Gate-Reasoning": effective,
                    "X-Gpu-Gate-Reasoning-Applied": (
                        "true" if reasoning_applied(path) else "false"),
                },
                content={"error": {
                    "message": exc.message,
                    "type": "server_error",
                    "code": "model_unavailable",
                    "param": "model",
                }},
            )
        except asyncio.CancelledError:
            pin.release()
            sched.settle_cancelled_wait()
            raise
        except Exception as exc:  # noqa: BLE001
            pin.release()
            sched.lease.log("llm_error", f"{path} 就绪失败: {type(exc).__name__}: {exc}")
            return _error_response(
                sched, 503, f"模型就绪失败: {exc}", "model_unavailable",
                error_type="server_error")

        sched.lease.last_llm_activity = time.monotonic()
        wants_stream = bool(payload.get("stream"))
        try:
            if wants_stream:
                response = await _proxy_stream(request, sched, body, gate_headers)
            else:
                response = await _proxy_plain(request, sched, body, gate_headers)
        except BaseException:
            pin.release()
            raise
        # 非流式/错误响应也要等 ASGI 完整发送后才释放；流式则在整个响应生命周期后释放。
        return _PinnedResponse(response, pin)

    return router


class _PinnedResponse(Response):
    """把响应生命周期和 request pin 绑死：完整发送/断开/异常都 exactly-once 释放。

    必须继承 Response：FastAPI 只把 Response 实例直接交给 ASGI，否则会尝试
    jsonable_encoder 一个自定义对象并报错。
    """

    def __init__(self, inner: Response, pin) -> None:
        super().__init__(content=b"", status_code=inner.status_code)
        self.inner = inner
        self.pin = pin

    async def __call__(self, scope, receive, send) -> None:
        try:
            await self.inner(scope, receive, send)
        finally:
            self.pin.release()


def _offline_page(sched: Scheduler) -> str:
    reason = sched._busy_reason()
    state = sched.lease.state.value
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>llama 暂不可用 · gpu-gate</title>
<style>
body{{background:#0d1117;color:#c9d1d9;font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
display:flex;align-items:center;justify-content:center;height:100vh;margin:0}}
.box{{max-width:560px;padding:32px;border:1px solid #30363d;border-radius:12px;background:#161b22}}
h1{{margin:0 0 12px;font-size:20px;color:#e6edf3}}
code{{background:#0d1117;padding:2px 6px;border-radius:4px;color:#79c0ff}}
.s{{color:#d29922}}
</style></head>
<body><div class="box">
<h1>llama 当前不可用</h1>
<p>调度器状态：<code class="s">{state}</code></p>
<p>{reason}</p>
<p style="color:#8b949e;font-size:13px">
GPU 由 gpu-gate 在 ComfyUI 与 llama 之间互斥调度。
运行中的长任务不会被打断；GPU 归还后本页自动可用。</p>
<p><a href="javascript:location.reload()" style="color:#58a6ff">重新加载</a></p>
</div></body></html>"""
