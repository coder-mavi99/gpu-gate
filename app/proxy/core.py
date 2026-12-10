"""HTTP/WS 反向代理原语。

三个用户明确点出的坑，全部在这里解决：

1. **%2F 被提前解码**（用户第 3 条）
   FastAPI 的 {path:path} 在到达代码前就把 %2F 解成真斜杠，转发给 ComfyUI 的
   URL 从"带编码斜杠的文件名"变成"两级路径"，ComfyUI 路由认不出来直接 404。
   → raw_path_and_query() 从 ASGI scope 里取未解码的 raw_path 字节拼 URL。

2. **header 透传**（用户第 7 条）
   响应方向：除连接层专属头（Connection/Transfer-Encoding/Content-Encoding/
   Content-Length）外全部原样转发，**包括 Set-Cookie**，且必须用 multi_items()
   而非 dict —— 否则多个 Set-Cookie 只剩一个，Account-Manager 登录态会坏。
   请求方向：除 Host 必须重写外全部原样转发（Cookie、Authorization、API token）。

3. **流式前必须 drain 请求体**
   mitmproxy 官方点名 FastAPI/uvicorn：流式响应前不读请求体，关连接时内核发
   TCP RST，响应尾部在应用层之前就丢了 → 偶发丢最后一个 SSE chunk。
   → stream_upstream() 强制先 await request.body()。
"""
from __future__ import annotations

from urllib.parse import urlsplit

import httpx
from starlette.requests import Request

# 连接层专属：必须让 httpx/uvicorn 自己管，照抄会导致 body 解码错乱或长度不符
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
    "content-encoding", "content-length",
}


def raw_path_and_query(request: Request) -> str:
    """从 ASGI scope 取**未解码**的路径 + query。

    这是用户第 3 条 bug 的修复：直接用 request.url.path 会拿到已解码的斜杠。
    ComfyUI 的 /view?filename=sub%2Ffile.png 及路径里带 %2F 的场景依赖这个。
    """
    scope = request.scope
    raw: bytes = scope.get("raw_path") or b""
    if raw:
        # raw_path 可能已含 query（取决于服务器实现），先切掉
        path_bytes = raw.split(b"?", 1)[0]
        path = path_bytes.decode("latin-1")
    else:
        path = scope.get("path", "/")
    qs: bytes = scope.get("query_string") or b""
    query = qs.decode("latin-1")
    return f"{path}?{query}" if query else path


def upstream_url(upstream_base: str, request: Request) -> str:
    return upstream_base.rstrip("/") + raw_path_and_query(request)


def has_dot_segment(path: str) -> bool:
    """路径里出现 `..` 段即判定为穿越尝试。

    catch-all 会把 /v1/../slots 这类路径透传给上游的非 /v1 管理端点：
    Cloudflare ingress 只按**原始 URI** 匹配前缀，而 httpx 会规范化 `..`，
    结果是「边缘看着像 /v1，源站收到 /slots」。
    这里在 Starlette 解码后的 path 上判断，并把编码残留（%2e / %2f / %5c）
    与矩阵参数（`..;`）一起归一，避免换个写法就绕过。
    """
    p = path.lower().replace("%2e", ".").replace("%2f", "/").replace("%5c", "/")
    p = p.replace("\\", "/")
    return any(seg.split(";", 1)[0] == ".." for seg in p.split("/"))


def forward_request_headers(request: Request, upstream_base: str) -> list[tuple[str, str]]:
    """请求方向：只重写 Host，其余原样转发。

    必须保留：Cookie（浏览器登录态）、Authorization（Account-Manager API token）。
    """
    up_host = urlsplit(upstream_base).netloc
    out: list[tuple[str, str]] = []
    for k, v in request.headers.items():
        lk = k.lower()
        if lk in HOP_BY_HOP:
            continue
        if lk == "host":
            continue
        out.append((k, v))
    out.append(("host", up_host))
    # 代理链路信息（不覆盖已有的）
    if not request.headers.get("x-forwarded-for"):
        client = request.client
        if client:
            out.append(("x-forwarded-for", client.host))
    return out


def response_headers(resp: httpx.Response) -> list[tuple[str, str]]:
    """响应方向：用 multi_items() 保留重复头（尤其 Set-Cookie）。

    普通 dict(resp.headers) 会让多个 Set-Cookie 只剩最后一个，
    Account-Manager 的登录/会话就会坏 —— 这是用户第 7 条明确要求的。
    """
    return [
        (k, v) for k, v in resp.headers.multi_items()
        if k.lower() not in HOP_BY_HOP
    ]


def websocket_headers(headers, upstream_base: str) -> list[tuple[str, str]]:
    """WS 握手要带上客户端 Cookie/Authorization。

    用户第 7 条：之前 /ws 完全没带认证信息，插件对 WS 单独校验登录时会判未登录。
    实测未带凭证访问 ComfyUI /ws 直接 401。
    WS 专属头由 websockets 库自己生成，这里必须剔除。
    """
    skip = HOP_BY_HOP | {
        "host", "sec-websocket-key", "sec-websocket-version",
        "sec-websocket-extensions", "sec-websocket-protocol",
    }
    out: list[tuple[str, str]] = []
    for k, v in headers.items():
        if k.lower() in skip:
            continue
        out.append((k, v))
    return out
