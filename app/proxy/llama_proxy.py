"""llama 侧代理：OpenAI 兼容 API + llama 自带 WebUI 透传。

两个关键处理：

1. **流式前必须 drain 请求体**（mitmproxy 官方点名的 FastAPI 陷阱）
   不读请求体就开始流式响应 → 关连接时内核发 TCP RST → mitm 侧丢响应尾部。
   表现为偶发丢最后一个 SSE chunk，一周一次，极难查。
   → 所有流式路径先 `await request.body()`。

2. **GPU 忙时快速 503 而非傻等**
   客户端 的 fallback 只在 429/500/502/503 且重试耗尽后触发。
   宁可 45 秒后 503 让它走云端，也不要阻塞到 stale_timeout 被判死链。
   注意：客户端 侧务必配 retry_count: 0，否则等待时间会被重试乘几倍。
"""
from __future__ import annotations

import asyncio
import json
import time

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from ..scheduler import GpuBusy, Scheduler
from .core import forward_request_headers, response_headers, upstream_url
from .responses import raw_response, raw_streaming_response

# llama.cpp 官方保证这些端点不重置 idle 计时、不触发模型重载，
# 因此不需要争抢 GPU，可直接透传（WebUI 轮询它们）
SAFE_PATHS = {"/health", "/props", "/models", "/v1/models", "/metrics", "/slots"}

# 需要 GPU 的推理端点
INFERENCE_PREFIXES = (
    "/v1/chat/completions", "/v1/completions", "/v1/embeddings",
    "/v1/messages", "/completion", "/completions", "/infill",
    "/embedding", "/embeddings", "/rerank", "/v1/rerank", "/apply-template",
)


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

    def unavailable(msg: str, state: str) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": "30", "X-Gpu-Gate-State": state},
            content={"error": {"message": msg, "type": "server_error",
                               "code": "llama_unavailable"}},
        )

    async def _proxy_plain(request: Request, sched: Scheduler, body: bytes) -> Response:
        url = upstream_url(sched.cfg.llama_upstream, request)
        headers = forward_request_headers(request, sched.cfg.llama_upstream)
        assert sched.client is not None
        try:
            resp = await sched.client.request(
                request.method, url, headers=headers, content=body,
                timeout=httpx.Timeout(connect=10.0, read=1800.0, write=60.0, pool=10.0),
            )
        except httpx.HTTPError as exc:
            return unavailable(f"llama 上游不可达: {type(exc).__name__}: {exc}",
                               sched.lease.state.value)
        # 用 raw_response 保留重复 header（dict() 会把多个 Set-Cookie 压成一个）
        return raw_response(resp.content, resp.status_code, response_headers(resp))

    async def _proxy_stream(request: Request, sched: Scheduler, body: bytes) -> Response:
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
                               sched.lease.state.value)

        if resp.status_code >= 400:
            content = await resp.aread()
            await resp.aclose()
            return raw_response(content, resp.status_code, response_headers(resp))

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
                await resp.aclose()

        return raw_streaming_response(
            body_iter(), resp.status_code, response_headers(resp))

    @router.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    )
    async def llama_proxy(request: Request, full_path: str) -> Response:
        sched: Scheduler = get_sched()
        path = "/" + full_path if not full_path.startswith("/") else full_path

        # 关键：任何情况下都先 drain 请求体。
        # 流式响应前不读 body → 关连接时 TCP RST → mitm 丢响应尾部。
        body = await request.body()

        needs_gpu = any(path.startswith(p) for p in INFERENCE_PREFIXES)

        if not needs_gpu:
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
            return await _proxy_plain(request, sched, body)

        # 推理请求：要争 GPU
        try:
            await sched.acquire_for_llm()
        except GpuBusy as exc:
            sched.lease.log("llm_503", f"{path} → 503: {exc.reason}")
            return busy_response(exc, sched.lease.state.value)

        wants_stream = False
        if body:
            try:
                wants_stream = bool(json.loads(body).get("stream"))
            except (json.JSONDecodeError, AttributeError, ValueError):
                wants_stream = False

        sched.lease.last_llm_activity = time.monotonic()
        if wants_stream:
            return await _proxy_stream(request, sched, body)
        return await _proxy_plain(request, sched, body)

    return router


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
