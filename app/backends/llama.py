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

import math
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
    # 忙闲探测是否成功。探测失败/端点禁用/指标缺失时不能把"看起来不忙"当成空闲。
    busy_known: bool = False
    # /health 200 的原始 loaded/loading 字段（Basalt 才有；llama.cpp 没有这两个键时保持 None）。
    # 用来区分「还在加载」和「引擎进程已死但 HTTP wrapper 还在」：后者 loaded=false 且
    # loading=false，/props 同时 503。
    health_loaded: bool | None = None
    health_loading: bool | None = None
    props_ok: bool = False
    alias: str = ""
    error: str = ""
    checked_at: float = 0.0

    @property
    def idle_and_known(self) -> bool:
        """确实空闲：可达、健康、没在推理。探测失败不算空闲。"""
        return self.reachable and self.healthy and self.busy_known and not self.inferring

    def to_json(self) -> dict:
        return {
            "container_running": self.container_running,
            "reachable": self.reachable,
            "healthy": self.healthy,
            "loading": self.loading,
            "inferring": self.inferring,
            "busy_known": self.busy_known,
            "slots_available": self.slots_available,
            "sleeping": self.sleeping,
            "health_loaded": self.health_loaded,
            "health_loading": self.health_loading,
            "props_ok": self.props_ok,
            "alias": self.alias,
            "error": self.error,
            "age_sec": round(time.monotonic() - self.checked_at, 1) if self.checked_at else None,
        }


class LlamaBackend:
    def __init__(self, base_url: str, timeout: float = 8.0) -> None:
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _health_says_loading(resp: httpx.Response) -> bool:
        """200 也可能没就绪：Basalt 在加载模型时同样回 200。

        它把真实状态放在 JSON 的 loaded/loading/percent 里
        （llama.cpp 没有这些字段，保持「200 = 就绪」的老语义）。
        """
        try:
            data = resp.json()
        except (ValueError, TypeError):
            return False
        if not isinstance(data, dict):
            return False
        if "loaded" not in data and "loading" not in data:
            return False
        return (not data.get("loaded")) or bool(data.get("loading"))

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
        # 注意：llama.cpp 用 503 表达「加载中」，但 Basalt 在模型加载期间
        # 同样返回 200，只把真实状态放在 JSON 的 loaded/loading/percent 里。
        # 只看状态码会把「进程起来了但模型还没加载完」当成就绪，随后 /props
        # 的 model_alias 是空串，身份校验判「不符」→ 整轮切换失败 → FAULT。
        try:
            resp = await client.get(f"{self.base}/health", timeout=self.timeout)
            st.reachable = True
            if resp.status_code == 503:
                st.loading = True
                st.health_loading = True
            elif resp.status_code == 200:
                st.healthy = True
                try:
                    h = resp.json()
                except (ValueError, TypeError):
                    h = None
                if isinstance(h, dict):
                    if isinstance(h.get("loaded"), bool):
                        st.health_loaded = h["loaded"]
                    if isinstance(h.get("loading"), bool):
                        st.health_loading = h["loading"]
                if self._health_says_loading(resp):
                    st.healthy = False
                    st.loading = True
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
                st.props_ok = True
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
            st.inferring = await self._vllm_busy(client, st)
        elif busy_probe in ("llamacpp_metrics", "llama_cpp_metrics", "llama_metrics"):
            st.inferring = await self._llamacpp_metrics_busy(client, st)
        else:
            st.inferring = await self._llamacpp_busy(client, st)
        return st

    @staticmethod
    def _parse_slot(slot: object) -> tuple[str, str]:
        """解析一个 slot 的忙闲证据。

        返回 (kind, detail)：kind 为 idle/busy/unknown。仅有 id、未知 state
        枚举、非法字段类型、多个字段互相冲突时都返回 unknown；绝不能因为
        “有 id” 或 “state 是 str/int” 就当成已知空闲。
        """
        if not isinstance(slot, dict):
            return "unknown", "slot 不是对象"
        if "id" in slot and (
                isinstance(slot["id"], bool)
                or not isinstance(slot["id"], (int, str))):
            return "unknown", "id 字段类型非法"

        evidence: list[tuple[str, str]] = []
        for key in ("is_processing", "processing"):
            if key not in slot:
                continue
            value = slot[key]
            if not isinstance(value, bool):
                return "unknown", f"{key} 不是 bool"
            evidence.append(("busy" if value else "idle", key))

        if "state" in slot:
            value = slot["state"]
            if isinstance(value, bool):
                return "unknown", "state 是 bool"
            if isinstance(value, int):
                # llama.cpp 当前版本：0 idle，1/2 表示处理中/加载；其余未知。
                if value == 0:
                    evidence.append(("idle", "state=0"))
                elif value in (1, 2):
                    evidence.append(("busy", f"state={value}"))
                else:
                    return "unknown", f"state 枚举未知: {value!r}"
            elif isinstance(value, str):
                token = value.strip().lower()
                if token in ("idle", "unloaded", "sleeping", "ready"):
                    evidence.append(("idle", f"state={value!r}"))
                elif token in ("processing", "busy", "running", "loading",
                               "prefill", "decoding", "preempted"):
                    # Basalt 的 /slots 用 prefill/decoding/preempted 表示忙；
                    # preempted 是请求的 KV 暂存 RAM 等待空间，仍不能拆模型。
                    evidence.append(("busy", f"state={value!r}"))
                else:
                    return "unknown", f"state 枚举未知: {value!r}"
            else:
                return "unknown", f"state 类型非法: {type(value).__name__}"

        if not evidence:
            return "unknown", "只有 id，缺少可解释的 processing/state"
        kinds = {kind for kind, _ in evidence}
        if len(kinds) != 1:
            return "unknown", "processing/state 互相冲突: " + ", ".join(
                detail for _, detail in evidence)
        return next(iter(kinds)), ""

    async def _llamacpp_busy(self, client: httpx.AsyncClient, st: LlamaStatus) -> bool:
        """/slots 有 processing 就是在推理。端点可能被禁用（501）。"""
        try:
            resp = await client.get(f"{self.base}/slots", timeout=self.timeout)
            if resp.status_code == 501:
                st.slots_available = False
                st.busy_known = False
                return False   # 端点被禁用：忙闲未知，破坏性切换必须保守
            if resp.status_code != 200:
                st.slots_available = False
                st.busy_known = False
                return False
            slots = resp.json()
            if not isinstance(slots, list):
                st.slots_available = False
                st.busy_known = False
                return False
            # 空 [] 在 NInfer/llama.cpp 是合法的空闲；非空项必须有可解释的
            # processing/state 证据，否则宁可 unknown，也不能把坏数据当空闲。
            parsed: list[tuple[str, str]] = []
            for slot in slots:
                kind, detail = self._parse_slot(slot)
                if kind == "unknown":
                    st.slots_available = True
                    st.busy_known = False
                    st.error = detail
                    return False
                parsed.append((kind, detail))
            st.slots_available = True
            st.busy_known = True
            return any(kind == "busy" for kind, _ in parsed)
        except (httpx.HTTPError, ValueError):
            st.slots_available = False
            st.busy_known = False
            return False

    async def _vllm_busy(self, client: httpx.AsyncClient, st: LlamaStatus) -> bool:
        """vLLM: /metrics 的 vllm:num_requests_running > 0。缺失即未知。"""
        try:
            resp = await client.get(f"{self.base}/metrics", timeout=self.timeout)
            if resp.status_code != 200:
                st.busy_known = False
                return False
            found = False
            busy = False
            for line in resp.text.splitlines():
                if line.startswith("#"):
                    continue
                if "num_requests_running" in line:
                    try:
                        found = True
                        value = float(line.rsplit(None, 1)[-1])
                    except (ValueError, IndexError):
                        st.busy_known = False
                        return False
                    if not math.isfinite(value) or value < 0:
                        st.busy_known = False
                        return False
                    if value > 0:
                        busy = True
            st.busy_known = found
            return busy if found else False
        except httpx.HTTPError:
            st.busy_known = False
            return False

    async def _llamacpp_metrics_busy(self, client: httpx.AsyncClient,
                                     st: LlamaStatus) -> bool:
        """NInfer/新版 llama.cpp：/metrics 的 requests_processing/deferred。

        指标缺失或解析失败一律 busy_known=False（忙闲未知），不得放行破坏性切换。
        """
        try:
            resp = await client.get(f"{self.base}/metrics", timeout=self.timeout)
            if resp.status_code != 200:
                st.busy_known = False
                return False
            required = {"llamacpp:requests_processing", "llamacpp:requests_deferred"}
            values: dict[str, list[float]] = {name: [] for name in required}
            for line in resp.text.splitlines():
                if not line or line.startswith("#"):
                    continue
                name = line.split("{", 1)[0].split(None, 1)[0]
                if name not in required:
                    continue
                try:
                    value = float(line.rsplit(None, 1)[-1])
                except (ValueError, IndexError):
                    st.busy_known = False
                    return False
                if not math.isfinite(value) or value < 0:
                    st.busy_known = False
                    return False
                values[name].append(value)
            # 必须两个计数都出现；只有 processing 无法排除 deferred 排队。
            if any(not values[name] for name in required):
                st.busy_known = False
                return False
            st.busy_known = True
            return sum(sum(v) for v in values.values()) > 0
        except httpx.HTTPError:
            st.busy_known = False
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
                    if not self._health_says_loading(resp):
                        return True, "healthy"
                    try:
                        h = resp.json()
                    except (ValueError, TypeError):
                        h = {}
                    last = (f"/health 200 但模型未就绪 "
                            f"loaded={h.get('loaded')} loading={h.get('loading')} "
                            f"percent={h.get('percent')}")
                else:
                    last = f"/health HTTP {resp.status_code}"
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
            if on_progress:
                on_progress(last)
            await asyncio.sleep(poll_sec)
        return False, f"{timeout_sec}s 内未就绪，最后状态: {last}"
