"""ComfyUI 后端适配。

铁律（见 ../AGENTS.md）：
1. ComfyUI 已开 Account-Manager 强制鉴权。gate 的管理调用（/queue /free
   /system_stats）必须带 admin JWT，**401 要硬失败并告警，绝不静默** ——
   上一版"卸载不掉"极可能就是被 401 挡住而无人发现。
2. **绝不用 admin token 代打 /prompt**。插件的 get_current_user_id() 有进程级
   全局 fallback，只有 /prompt 会写它（set_fallback=True）。用 admin token 代打
   会把任务归属串到 admin 名下，导致不同账号的产出混在一起。
   → 代理 /prompt 必须透传客户端原始凭证。
3. /free 是异步的：返回 200 不等于显存已释放。ComfyUI 的 gc.collect() +
   soft_empty_cache() 被 gc_collect_interval=10.0 门控，最坏 10 秒后才掉。
   → 必须配合 GpuMonitor.wait_until_freed(window >= 15s) 判定。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import httpx


class ComfyAuthError(RuntimeError):
    """管理 token 无效/缺失。必须让运维看见，不能吞。"""


@dataclass
class ComfyStatus:
    reachable: bool = False
    authorized: bool = False
    running: int = 0
    pending: int = 0
    running_ids: list[str] = field(default_factory=list)
    error: str = ""
    checked_at: float = 0.0
    # 只有两个队列字段和必要 item 结构全部校验通过后才为真。
    # authorized 只表示管理鉴权成功；queue_known 才表示忙闲事实可用。
    queue_known: bool = False

    @property
    def busy(self) -> bool:
        return self.running > 0 or self.pending > 0

    @property
    def idle_and_known(self) -> bool:
        """确实空闲（而不是"探测失败所以看起来空闲"）。"""
        return (self.reachable and self.authorized
                and self.queue_known and not self.busy)

    def to_json(self) -> dict:
        return {
            "reachable": self.reachable,
            "authorized": self.authorized,
            "running": self.running,
            "pending": self.pending,
            "queue_known": self.queue_known,
            "running_ids": self.running_ids[:5],
            "busy": self.busy,
            "error": self.error,
            "age_sec": round(time.monotonic() - self.checked_at, 1) if self.checked_at else None,
        }


class ComfyBackend:
    def __init__(self, base_url: str, admin_token: str, timeout: float = 10.0) -> None:
        self.base = base_url.rstrip("/")
        self.token = admin_token.strip()
        self.timeout = timeout
        self._last_free_at = 0.0
        self.auth_failures = 0
        self.last_auth_error = ""

    def _admin_headers(self) -> dict[str, str]:
        """仅用于 gate 自身的管理调用。不要用在 /prompt 代理上。"""
        if not self.token:
            raise ComfyAuthError(
                "COMFY_ADMIN_TOKEN 未配置。ComfyUI 已开强制鉴权，"
                "/queue /free /system_stats 会全部 401，调度器无法判断忙闲")
        return {"Authorization": f"Bearer {self.token}"}

    def _check_auth(self, resp: httpx.Response) -> None:
        if resp.status_code in (401, 403):
            self.auth_failures += 1
            body = (resp.text or "")[:200]
            self.last_auth_error = f"HTTP {resp.status_code}: {body}"
            raise ComfyAuthError(
                f"ComfyUI 拒绝了 gate 的管理调用（{resp.status_code}）：{body}。"
                "检查 COMFY_ADMIN_TOKEN 是否有效/过期")

    async def status(self, client: httpx.AsyncClient) -> ComfyStatus:
        st = ComfyStatus(checked_at=time.monotonic())
        try:
            resp = await client.get(
                f"{self.base}/queue", headers=self._admin_headers(), timeout=self.timeout)
            st.reachable = True
            self._check_auth(resp)
            # 鉴权成功是独立事实；但它绝不等于队列忙闲已知。
            st.authorized = True
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError(f"/queue 顶层不是 object: {type(data).__name__}")
            if "queue_running" not in data or "queue_pending" not in data:
                raise ValueError("/queue 缺少 queue_running 或 queue_pending 字段")
            running = data["queue_running"]
            pending = data["queue_pending"]
            if not isinstance(running, list):
                raise ValueError(
                    f"queue_running 必须是 list，收到 {type(running).__name__}")
            if not isinstance(pending, list):
                raise ValueError(
                    f"queue_pending 必须是 list，收到 {type(pending).__name__}")
            for label, queue in (("queue_running", running),
                                 ("queue_pending", pending)):
                for index, item in enumerate(queue):
                    # Comfy 实测队列项：[number, prompt_id, prompt, extra_data, outputs]
                    # 只发布能确认的最小结构；不猜、不把坏项当空闲。
                    if not isinstance(item, (list, tuple)) or len(item) < 2:
                        raise ValueError(f"{label}[{index}] 不是合法队列项")
                    if not isinstance(item[1], str) or not item[1]:
                        raise ValueError(f"{label}[{index}] prompt id 非法")
            # 到这里才同时发布 running/pending/queue_known。
            st.running = len(running)
            st.pending = len(pending)
            st.queue_known = True
            st.running_ids = [
                item[1] for item in running
                if isinstance(item[1], str)
            ]
        except ComfyAuthError as exc:
            st.authorized = False
            st.error = str(exc)
        except httpx.HTTPError as exc:
            st.error = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            # 200 + 坏 shape 也走这里：保留 authorized 事实，但 queue_known=False，
            # 默认 0 计数不是“已知空闲”。
            st.error = f"{type(exc).__name__}: {exc}"
        return st

    async def system_stats(self, client: httpx.AsyncClient) -> dict:
        resp = await client.get(
            f"{self.base}/system_stats", headers=self._admin_headers(), timeout=self.timeout)
        self._check_auth(resp)
        resp.raise_for_status()
        return resp.json()

    async def free(
        self,
        client: httpx.AsyncClient,
        unload_models: bool,
        free_memory: bool,
        debounce_sec: float = 0.0,
    ) -> tuple[bool, str]:
        """请求 ComfyUI 释放。返回 (是否已发出请求, 说明)。

        注意：200 不代表显存已释放，调用方必须再用 GpuMonitor 确认。
        debounce 参考自 vram_manager.py（防止反复 free 抖动）。
        """
        now = time.monotonic()
        if debounce_sec > 0 and (now - self._last_free_at) < debounce_sec:
            wait = round(debounce_sec - (now - self._last_free_at), 1)
            return False, f"debounce 中，{wait}s 后才允许再次 /free"
        resp = await client.post(
            f"{self.base}/free",
            headers={**self._admin_headers(), "Content-Type": "application/json"},
            json={"unload_models": unload_models, "free_memory": free_memory},
            timeout=self.timeout,
        )
        self._check_auth(resp)
        resp.raise_for_status()
        self._last_free_at = now
        return True, f"/free 已发出 (unload_models={unload_models}, free_memory={free_memory})"

    async def free_two_stage(
        self,
        client: httpx.AsyncClient,
        aggressive: bool = True,
    ) -> list[str]:
        """两段式释放（参考 vram_manager.py）：先软清缓存，再硬卸模型。

        切卡给 llama 时要 aggressive=True —— 只清缓存不卸模型腾不出 16G。
        """
        notes: list[str] = []
        ok, msg = await self.free(client, unload_models=False, free_memory=True)
        notes.append(f"soft: {msg}")
        if aggressive:
            ok2, msg2 = await self.free(client, unload_models=True, free_memory=True)
            notes.append(f"hard: {msg2}")
        return notes
