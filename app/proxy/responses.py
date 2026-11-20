"""构造响应时保留重复 header（尤其 Set-Cookie）的辅助。

血泪教训：`response_headers()` 返回 list[tuple] 是对的，但只要在
`Response(headers=dict(...))` 里包一层 dict，重复头就被压成一个 —— 
Account-Manager 的多个 Set-Cookie 会只剩最后一个，登录态坏掉。
单元测试测函数本身会通过，只有端到端测试才抓得到。

Starlette 的 Response.raw_headers 接受 list[tuple[bytes, bytes]]，
直接写它才能真正保留重复头。
"""
from __future__ import annotations

from typing import Awaitable, Callable

from starlette.responses import Response, StreamingResponse


def _encode(pairs: list[tuple[str, str]]) -> list[tuple[bytes, bytes]]:
    return [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in pairs]


def raw_response(
    content: bytes,
    status_code: int,
    headers: list[tuple[str, str]],
) -> Response:
    """普通响应，保留重复 header。"""
    resp = Response(content=content, status_code=status_code)
    resp.raw_headers = _encode(headers)
    return resp


class _ClosingStreamingResponse(StreamingResponse):
    """在 ASGI 生命周期 finally 关闭上游，即使 headers 前就断连。"""

    def __init__(self, body_iter, status_code: int,
                 headers: list[tuple[str, str]],
                 on_close: Callable[[], Awaitable[None]]) -> None:
        super().__init__(body_iter, status_code=status_code)
        self._on_close = on_close
        self.raw_headers = _encode(headers)

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._on_close()


def raw_streaming_response(
    body_iter,
    status_code: int,
    headers: list[tuple[str, str]],
    on_close: Callable[[], Awaitable[None]] | None = None,
) -> StreamingResponse:
    """流式响应，保留重复 header；可选在完整生命周期后关闭上游。"""
    if on_close is not None:
        return _ClosingStreamingResponse(body_iter, status_code, headers, on_close)
    resp = StreamingResponse(body_iter, status_code=status_code)
    resp.raw_headers = _encode(headers)
    return resp
