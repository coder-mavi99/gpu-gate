"""Basalt UI SSE 单流广播。

为什么需要这一层（两条独立原因，缺一不可）：

1) gate 的 catch-all 会把 ``/api/state/stream``、``/api/logs/stream`` 归到
   ``needs_model=False`` 分支，交给 ``_proxy_plain`` —— 那条路径
   ``await resp.aread()`` 等完整响应体，而 SSE 永不结束。结果是浏览器拿到
   200 却一个字节也收不到，状态页永远停在 Connecting。

2) Basalt v0.7.2 的 UI 流槽位（每类 8 条）在客户端断开后不释放：实测
   8 条 ESTAB 全部归零后，新连接仍 503 ``Too many UI streams``。浏览器每
   刷新一次就漏一个槽位，刷 8 次该类流彻底不可用。

所以这里做两件事：把 SSE 真正流式送出去，并且**全进程只向上游开 1 条流**
广播给所有订阅者 —— 浏览器刷新多少次，上游都只占 1 个槽位。

改之前先读这三条约束：

- 客户端断开只摘订阅者，绝不动上游。关上游 = 漏一个槽位，拿不回来。
- 上游断开/503 时退避重连，期间订阅者静默（保留最后状态），不主动断。
- gate 进程重启会漏 1 个槽位（旧流断开、Basalt 不释放）。8 次重启后只能
  重启 llama 容器清计数 —— 所以别频繁重启 gate。
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import AsyncIterator, Awaitable, Callable

import httpx

logger = logging.getLogger(__name__)

RECONNECT_DELAY_SEC = 2.0
BUSY_RETRY_DELAY_SEC = 5.0
SUBSCRIBER_QUEUE = 256
# 与前端 createLogParser 的 8 MiB 上限对齐：超了就整块推出去，别憋着
MAX_PENDING_BYTES = 8 * 1024 * 1024
HEARTBEAT_SEC = 15.0


class SharedSSEStream:
    """一条上游 SSE 流，广播给任意多个浏览器连接。"""

    def __init__(self, name: str, *, history: int = 1) -> None:
        self.name = name
        # history 只决定"新订阅者能补到多少条旧事件"：
        # state 每条都是完整快照，1 条足够；logs 是增量，多留一点
        self._history: deque[bytes] = deque(maxlen=max(1, history))
        self._subs: set[asyncio.Queue[bytes]] = set()
        self._task: asyncio.Task[None] | None = None
        self.upstream_status: int | None = None
        self.upstream_error: str | None = None
        self.events_published = 0

    # ---- 观测 ----
    @property
    def subscribers(self) -> int:
        return len(self._subs)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def snapshot(self) -> dict:
        return {
            "name": self.name,
            "running": self.running,
            "subscribers": self.subscribers,
            "upstream_status": self.upstream_status,
            "upstream_error": self.upstream_error,
            "events_published": self.events_published,
        }

    # ---- 生命周期 ----
    def start(
        self,
        first: httpx.Response,
        reopen: Callable[[], Awaitable[httpx.Response]],
    ) -> None:
        """把已经拿到的 first 交给后台泵，后续断线由 reopen 负责重连。"""
        if self.running:
            return
        self._task = asyncio.create_task(
            self._pump(first, reopen), name=f"ui-stream:{self.name}")

    async def _pump(
        self,
        resp: httpx.Response,
        reopen: Callable[[], Awaitable[httpx.Response]],
    ) -> None:
        while True:
            delay = RECONNECT_DELAY_SEC
            try:
                self.upstream_status = resp.status_code
                if resp.status_code >= 400:
                    body = await resp.aread()
                    self.upstream_error = body[:300].decode("utf-8", "replace")
                    delay = BUSY_RETRY_DELAY_SEC
                else:
                    self.upstream_error = None
                    await self._consume(resp)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.upstream_error = f"{type(exc).__name__}: {exc}"
                logger.warning("[%s] 上游 UI 流异常，%.0fs 后重连: %s",
                               self.name, delay, self.upstream_error)
            finally:
                try:
                    await resp.aclose()
                except Exception:  # noqa: BLE001
                    pass

            await asyncio.sleep(delay)

            while True:
                try:
                    resp = await reopen()
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    self.upstream_status = None
                    self.upstream_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("[%s] 重连失败: %s", self.name, self.upstream_error)
                    await asyncio.sleep(RECONNECT_DELAY_SEC)

    async def _consume(self, resp: httpx.Response) -> None:
        buf = bytearray()
        async for chunk in resp.aiter_bytes():
            if not chunk:
                continue
            buf.extend(chunk)
            while True:
                idx = buf.find(b"\n\n")
                if idx < 0:
                    break
                self._publish(bytes(buf[: idx + 2]))
                del buf[: idx + 2]
            if len(buf) > MAX_PENDING_BYTES:
                # 上游吐了一条没有边界的超长帧：整块推出去，别把内存憋爆
                self._publish(bytes(buf))
                buf.clear()
        if buf:
            self._publish(bytes(buf))

    def _publish(self, event: bytes) -> None:
        self._history.append(event)
        self.events_published += 1
        for q in list(self._subs):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                # 慢客户端：丢它最旧的一条，保住最新状态；绝不阻塞上游
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    pass

    async def subscribe(self) -> AsyncIterator[bytes]:
        """浏览器侧：先补历史，再实时；断开时只摘自己。"""
        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=SUBSCRIBER_QUEUE)
        for ev in self._history:
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                break
        self._subs.add(q)
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=HEARTBEAT_SEC)
                except TimeoutError:
                    # 注释帧：前端 createLogParser 只认 "data: "，会静默忽略
                    yield b": ping\n\n"
                    continue
                yield ev
        finally:
            self._subs.discard(q)
