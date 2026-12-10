"""ComfyUI 侧代理：HTTP（含 /prompt 切卡）+ WebSocket 实时预览。

设计决定（与原方案文档不同，理由见下）：
  原方案想让 gate 自己 mint prompt_id、先回 200 再异步转发。**不采用。**
  1. gate 代转发时若用自己的凭证，会污染 Account-Manager 的进程级 user
     fallback（只有 /prompt 会 set_fallback），导致不同账号的产出串号。
  2. ComfyUI 的 /prompt 本就是入队即返回（毫秒级），浏览器不会因等 GPU 超时。
  改为：需要切卡时**先同步切卡再带原始凭证转发**。切卡通常十几秒，浏览器扛得住，
  且凭证归属绝对正确。

凭证铁律：转发 /prompt 必须用**客户端原始** Cookie/Authorization，
绝不能替换成 gate 的 admin token。

响应构造铁律：一律用 raw_response/raw_streaming_response，
不要 `Response(headers=dict(...))` —— dict 会把多个 Set-Cookie 压成一个。
"""
from __future__ import annotations

import asyncio
import contextlib

import httpx
import websockets
from fastapi import APIRouter, Request, Response, WebSocket
from fastapi.responses import JSONResponse
from starlette.websockets import WebSocketDisconnect

from ..scheduler import Scheduler
from .core import (
    forward_request_headers, has_dot_segment, response_headers, upstream_url,
    websocket_headers,
)
from .responses import raw_response, raw_streaming_response

# 提交任务的端点：需要 GPU 归 Comfy
SUBMIT_PATHS = {"/prompt", "/api/prompt"}


def build_comfy_router(get_sched) -> APIRouter:
    router = APIRouter()

    @router.websocket("/ws")
    @router.websocket("/api/ws")
    async def ws_proxy(ws: WebSocket) -> None:
        """双向透传 WS。必须带客户端 Cookie —— 实测无凭证访问 /ws 直接 401。"""
        sched: Scheduler = get_sched()
        await ws.accept()

        qs = ws.scope.get("query_string", b"").decode("latin-1")
        path = ws.scope.get("path", "/ws")
        base = sched.cfg.comfy_upstream.rstrip("/")
        up = base.replace("https://", "wss://").replace("http://", "ws://")
        up_url = f"{up}{path}?{qs}" if qs else f"{up}{path}"

        hdrs = websocket_headers(ws.headers, sched.cfg.comfy_upstream)
        try:
            async with websockets.connect(
                up_url,
                additional_headers=hdrs,
                open_timeout=20,
                ping_interval=25,     # 长视频期间保活，避免中间设备掐断
                ping_timeout=25,
                max_size=None,        # 预览图二进制帧可能很大
            ) as upstream:
                await _pump_both(ws, upstream)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except Exception as exc:  # noqa: BLE001
            sched.lease.log("ws_error", f"WS 代理失败: {type(exc).__name__}: {exc}")
            with contextlib.suppress(Exception):
                await ws.close(code=1011)

    @router.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"],
    )
    async def comfy_proxy(request: Request, full_path: str) -> Response:
        sched: Scheduler = get_sched()
        path = "/" + full_path if not full_path.startswith("/") else full_path

        # 同 llama 侧：catch-all 不允许 `..` 段（ComfyUI 的 /view 等端点
        # 只做相对 output 目录的校验，不能指望它兜住任意穿越）。
        if has_dot_segment(path):
            sched.lease.log("invalid_path", f"拒绝穿越路径(comfy): {path[:200]}")
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_path",
                                   "message": "路径不允许包含 .. 段"}},
            )

        # 先 drain 请求体：流式响应前不读 body 会触发 TCP RST 丢尾部
        body = await request.body()

        reserved = False
        if path in SUBMIT_PATHS and request.method == "POST":
            ok, msg = await _ensure_comfy_owns_gpu(sched)
            if not ok:
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": "30", "X-Gpu-Gate-State": sched.lease.state.value},
                    content={"error": {
                        "type": "gpu_gate_busy",
                        "message": f"GPU 尚未就绪: {msg}",
                        "details": "运行中的任务不会被打断，请稍后重试提交"}},
                )
            # 原子 reservation 必须覆盖「切卡成功 → 上游 /prompt 返回」的窗口：
            # 与 switch_to_llama 共用切换锁；若 return 已先进入还卡，本次提交
            # 必须失败，不能在上游提交后才发现 GPU 已被收回。
            if not await sched.try_reserve_comfy():
                return JSONResponse(
                    status_code=503,
                    headers={"Retry-After": "30",
                             "X-Gpu-Gate-State": sched.lease.state.value},
                    content={"error": {
                        "type": "gpu_gate_busy",
                        "message": "GPU 所有权正在变化，Comfy 提交未登记，请重试"}},
                )
            reserved = True
            sched.lease.last_comfy_activity = asyncio.get_running_loop().time()

        try:
            # GET 与大响应走流式，避免 /object_info(1.5MB)、图片视频全量进内存
            if request.method in ("GET", "HEAD"):
                return await _proxy_stream(request, sched, body)
            return await _proxy_plain(request, sched, body)
        finally:
            if reserved:
                sched.release_comfy()

    return router


async def _ensure_comfy_owns_gpu(sched: Scheduler) -> tuple[bool, str]:
    """确保 GPU 在 Comfy 手上。必要时同步切卡（不打断 llama 正在跑的这一轮）。

    用 comfy_acquire_timeout_sec（默认 600s）而非 switch_timeout_sec：
    这里等的是「llama 结束当前推理」，长回答可能几分钟；
    switch_timeout_sec 只管切换动作本身（停容器→等显存→拉起）。
    """
    await sched.refresh()
    if sched.lease.comfy_owns_gpu:
        return True, "comfy 已持卡"

    # 从 Comfy 开始等待起就登记，新的 LLM 请求让行；否则长回答期间 LLM
    # 一个接一个会让 Comfy 永远排不上队（饿死）。
    sched._comfy_waiters += 1
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + sched.cfg.comfy_acquire_timeout_sec
        while loop.time() < deadline:
            if sched.lease.comfy_owns_gpu:
                return True, "comfy 已持卡"
            if sched.lease.is_switching:
                await asyncio.sleep(1.0)
                await sched.refresh()
                continue
            llama = sched.probe.llama
            if llama and (llama.inferring or not llama.busy_known):
                # 推理中不能打断；忙闲未知也不能拆。等这一轮结束/探测恢复。
                await asyncio.sleep(1.0)
                await sched.refresh()
                continue
            ok, msg = await sched.switch_to_comfy("comfy 提交任务")
            if ok:
                # 切换完成即 reservation 转为 COMFY_BUSY；转发前 LLM 不会再抢到卡。
                return True, msg
            await asyncio.sleep(1.0)
            await sched.refresh()
        return False, (f"{sched.cfg.comfy_acquire_timeout_sec}s 内未能取得 GPU"
                       f"（{sched._busy_reason()}）")
    finally:
        sched._comfy_waiters -= 1


def _upstream_error(exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content={"error": {"type": "upstream_error",
                           "message": f"ComfyUI 不可达: {type(exc).__name__}: {exc}"}},
    )


async def _proxy_plain(request: Request, sched: Scheduler, body: bytes) -> Response:
    url = upstream_url(sched.cfg.comfy_upstream, request)
    headers = forward_request_headers(request, sched.cfg.comfy_upstream)
    assert sched.client is not None
    try:
        resp = await sched.client.request(
            request.method, url, headers=headers, content=body,
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=300.0, pool=10.0),
        )
    except httpx.HTTPError as exc:
        return _upstream_error(exc)
    # 用 raw_response 保留重复 Set-Cookie
    return raw_response(resp.content, resp.status_code, response_headers(resp))


async def _proxy_stream(request: Request, sched: Scheduler, body: bytes) -> Response:
    """边读边转，避免大响应全量进内存。"""
    url = upstream_url(sched.cfg.comfy_upstream, request)
    headers = forward_request_headers(request, sched.cfg.comfy_upstream)
    assert sched.client is not None
    client = sched.client
    req = client.build_request(
        request.method, url, headers=headers, content=body,
        timeout=httpx.Timeout(connect=10.0, read=600.0, write=300.0, pool=10.0),
    )
    try:
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        return _upstream_error(exc)

    async def body_iter():
        try:
            async for chunk in resp.aiter_raw():
                if chunk:
                    yield chunk
        finally:
            await resp.aclose()

    return raw_streaming_response(body_iter(), resp.status_code, response_headers(resp))


async def _pump_both(client_ws: WebSocket, upstream) -> None:
    """双向搬运，任一侧断开就整体收尾。二进制帧原样转发（预览图依赖）。"""

    async def c2u() -> None:
        while True:
            msg = await client_ws.receive()
            if msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect(msg.get("code", 1000))
            if (data := msg.get("bytes")) is not None:
                await upstream.send(data)
            elif (text := msg.get("text")) is not None:
                await upstream.send(text)

    async def u2c() -> None:
        async for message in upstream:
            if isinstance(message, bytes):
                await client_ws.send_bytes(message)
            else:
                await client_ws.send_text(message)

    tasks = [asyncio.create_task(c2u()), asyncio.create_task(u2c())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for t in pending:
            t.cancel()
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                raise exc
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*tasks, return_exceptions=True)
