"""llama.cpp（及 vLLM/SGLang 兼容）后端探测。

忙闲判断按 recipe.busy_probe 分派，不把 /slots 硬编码进状态机 ——
用户后期可能换 vLLM/SGLang（见 ../AGENTS.md）。

llama.cpp 事实（已核实官方 README）：
- GET /health 加载中返回 503，就绪 200
- GET /slots 有 processing 项表示正在推理；端点可能被禁用（501）
- GET /props 含 is_sleeping（仅在启用 --sleep-idle-seconds 时有意义）
- /health /props /models /metrics 官方保证**不重置 idle 计时、不触发模型重载**，
  gate 可安全高频轮询
- POST /models/unload 只存在于 router 模式（启动时不指定模型）。
  用户是单模型模式（-m <gguf>），**该端点不存在** —— 原始方案文档此处有误。
  → 腾卡只能靠 --sleep-idle-seconds 或停容器。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx


@dataclass
class LlamaStatus:
    container_running: bool = False
    reachable: bool = False
    healthy: bool = False
    loading: bool = False        # /health 503 = 正在加载
    inferring: bool = False      # 有请求正在跑
    sleeping: bool = False
    slots_available: bool | None = None
    alias: str = ""
    error: str = ""
    checked_at: float = 0.0

    @property
    def idle_and_known(self) -> bool:
        """确实空闲：可达、健康、没在推理。探测失败不算空闲。"""
        return self.reachable and self.healthy and not self.inferring

    def to_json(self) -> dict:
        return {
            "container_running": self.container_running,
            "reachable": self.reachable,
            "healthy": self.healthy,
            "loading": self.loading,
            "inferring": self.inferring,
            "sleeping": self.sleeping,
            "alias": self.alias,
            "error": self.error,
            "age_sec": round(time.monotonic() - self.checked_at, 1) if self.checked_at else None,
        }


class LlamaBackend:
    def __init__(self, base_url: str, timeout: float = 8.0) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    async def status(
        self,
        client: httpx.AsyncClient,
        busy_probe: str = "llamacpp_slots",
        container_running: bool = True,
    ) -> LlamaStatus:
        st = LlamaStatus(container_running=container_running, checked_at=time.monotonic())
        if not container_running:
            st.error = "容器未运行"
            return st

        # /health：503 = 加载中（模型可能要 30-90 秒），200 = 就绪
        try:
            resp = await client.get(f"{self.base}/health", timeout=self.timeout)
            st.reachable = True
            if resp.status_code == 503:
                st.loading = True
            elif resp.status_code == 200:
                st.healthy = True
            else:
                st.error = f"/health HTTP {resp.status_code}"
        except httpx.HTTPError as exc:
            st.error = f"/health {type(exc).__name__}: {exc}"
            return st

        # /props：is_sleeping + 模型别名（官方保证不重置 idle 计时）
        try:
            resp = await client.get(f"{self.base}/props", timeout=self.timeout)
            if resp.status_code == 200:
                props = resp.json()
                st.sleeping = bool(props.get("is_sleeping", False))
                mi = props.get("model_info") or {}
                st.alias = (
                    props.get("model_alias")
                    or props.get("model_path", "")
                    or mi.get("alias", "")
                )
        except (httpx.HTTPError, ValueError):
            pass

        if busy_probe == "vllm_metrics":
            st.inferring = await self._vllm_busy(client)
        else:
            st.inferring = await self._llamacpp_busy(client, st)
        return st

    async def _llamacpp_busy(self, client: httpx.AsyncClient, st: LlamaStatus) -> bool:
        """/slots 有 processing 就是在推理。端点可能被禁用（501）。"""
        try:
            resp = await client.get(f"{self.base}/slots", timeout=self.timeout)
            if resp.status_code == 501:
                st.slots_available = False
                return False   # 无法判断，保守当不忙（真忙时切换会等 /health 变化）
            if resp.status_code != 200:
                st.slots_available = False
                return False
            st.slots_available = True
            slots = resp.json()
            if isinstance(slots, list):
                for s in slots:
                    if not isinstance(s, dict):
                        continue
                    # 不同版本字段名不一致，全都兼容
                    if s.get("is_processing") is True:
                        return True
                    if s.get("state") in (1, 2, "processing"):
                        return True
                    if s.get("processing") is True:
                        return True
            return False
        except (httpx.HTTPError, ValueError):
            st.slots_available = False
            return False

    async def _vllm_busy(self, client: httpx.AsyncClient) -> bool:
        """vLLM: /metrics 的 vllm:num_requests_running > 0。"""
        try:
            resp = await client.get(f"{self.base}/metrics", timeout=self.timeout)
            if resp.status_code != 200:
                return False
            for line in resp.text.splitlines():
                if line.startswith("#"):
                    continue
                if "num_requests_running" in line:
                    try:
                        if float(line.rsplit(None, 1)[-1]) > 0:
                            return True
                    except (ValueError, IndexError):
                        continue
            return False
        except httpx.HTTPError:
            return False

    async def try_sleep(self, client: httpx.AsyncClient) -> tuple[bool, str]:
        """尝试让 llama 进 sleep（仅配方带 --sleep-idle-seconds 时有意义）。

        官方：sleep 会把模型和 KV cache 从 **RAM** 卸掉（不只是显存）。
        但用户配方极特殊（--override-tensor 推 22 层到 CPU + UNIFIED_MEMORY），
        sleep/wake 后权重落位是否与首次加载一致没有保证 →
        主路径仍是停容器重建，sleep 只作为可选优化。
        """
        try:
            resp = await client.get(f"{self.base}/props", timeout=self.timeout)
            if resp.status_code == 200 and bool(resp.json().get("is_sleeping")):
                return True, "已处于 sleep"
        except (httpx.HTTPError, ValueError):
            pass
        return False, "sleep 需靠 --sleep-idle-seconds 空闲自动触发，无主动端点"

    async def wait_healthy(
        self,
        client: httpx.AsyncClient,
        timeout_sec: float,
        poll_sec: float = 2.0,
        on_progress=None,
    ) -> tuple[bool, str]:
        """等 llama 加载完成。27B 冷启动可能 30-90 秒。"""
        import asyncio
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec
        last = ""
        while loop.time() < deadline:
            try:
                resp = await client.get(f"{self.base}/health", timeout=self.timeout)
                if resp.status_code == 200:
                    return True, "healthy"
                last = f"/health HTTP {resp.status_code}"
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
            if on_progress:
                on_progress(last)
            await asyncio.sleep(poll_sec)
        return False, f"{timeout_sec}s 内未就绪，最后状态: {last}"
