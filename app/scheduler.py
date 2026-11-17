"""GPU 调度器：租约状态机的驱动者，唯一的状态写者。

策略（用户定稿）：
- 默认 GPU 归 llama，权重常驻，不主动清空。
- Comfy 有任务且 llama 此刻没在推理 → 切给 Comfy。
- Comfy 任务结束后不立刻还卡，再等 COMFY_GRACE_SEC（默认 1800）；期间新任务续租。
- 宽限期内只要 LLM 有请求 → 等当前 Comfy 任务跑完（不打断半小时视频）再还卡。
- llama 正在生成时，Comfy 只入队不抢卡。
- 不插队、不区分人，FIFO。

并发保证：所有状态变更集中在本类，且由 _switch_lock 串行化。
状态机的非法迁移会抛异常（见 state.py），不会静默走到不一致状态。
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx

from .backends.comfy import ComfyAuthError, ComfyBackend, ComfyStatus
from .backends.llama import LlamaBackend, LlamaStatus
from .config import Config
from .docker_mgr import DockerManager
from .gpu import GpuMonitor, GpuSnapshot
from .recipes import Recipe, RecipeStore, build_docker_args


class GpuBusy(RuntimeError):
    """GPU 被对方占用且等待超时。调用方应回 503 让 客户端 fallback。"""

    def __init__(self, reason: str, retry_after: int = 60) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


@dataclass
class Probe:
    """一次探测快照，供状态页和调度决策共用。"""
    gpu: GpuSnapshot | None = None
    comfy: ComfyStatus | None = None
    llama: LlamaStatus | None = None
    llama_container_running: bool = False
    at: float = 0.0


from .state import Lease, State  # noqa: E402  (放在此处避免循环导入困扰)


class Scheduler:
    def __init__(
        self,
        cfg: Config,
        lease: Lease,
        comfy: ComfyBackend,
        llama: LlamaBackend,
        docker: DockerManager,
        gpu: GpuMonitor,
        recipes: RecipeStore,
    ) -> None:
        self.cfg = cfg
        self.lease = lease
        self.comfy = comfy
        self.llama = llama
        self.docker = docker
        self.gpu = gpu
        self.recipes = recipes

        self.lease.set_grace_sec(cfg.comfy_grace_sec)
        self._switch_lock = asyncio.Lock()
        self._llm_waiters = 0
        self.probe = Probe()
        self.client: httpx.AsyncClient | None = None
        self.switch_history: list[dict] = []

    # ---------------- 探测 ----------------

    async def refresh(self) -> Probe:
        assert self.client is not None
        info = await self.docker.inspect(self.cfg.llama_container)
        rec = self._active_recipe()
        probe = Probe(at=time.monotonic(), llama_container_running=info.running)
        probe.gpu = await self.gpu.read()
        probe.comfy = await self.comfy.status(self.client)
        probe.llama = await self.llama.status(
            self.client,
            busy_probe=rec.busy_probe if rec else "llamacpp_slots",
            container_running=info.running,
        )
        self.probe = probe

        if probe.comfy and probe.comfy.authorized is False and probe.comfy.reachable:
            self.lease.log("auth_error",
                           f"ComfyUI 管理调用被拒: {probe.comfy.error[:160]}")
        return probe

    def _active_recipe(self) -> Recipe | None:
        name = self.lease.active_recipe or self.cfg.default_recipe
        try:
            return self.recipes.load(name)
        except Exception:  # noqa: BLE001
            return None

    # ---------------- 对外：LLM 请求准入 ----------------

    async def acquire_for_llm(self) -> None:
        """LLM 请求要用卡。等待上限按「对方在干什么」动态选择。

        两种等待性质完全不同：
        - Comfy 真在跑任务（COMFY_BUSY）：400s 图 / 30min 视频，等多久都没用
          → 短超时（llm_wait_busy_sec，默认 20s）立刻 503 让 客户端 fallback。
        - Comfy 宽限期空转（COMFY_GRACE）：还卡只需 45-120s（含 27B 冷加载）
          → 长超时（llm_wait_grace_sec，默认 120s），等一下就有本地模型，比走云端划算。

        绝不阻塞到 客户端 的 stale 超时：宁可 503 也不要被判死链。
        """
        if self.lease.state is State.LLAMA_HOME and self.probe.llama_container_running:
            self.lease.last_llm_activity = time.monotonic()
            return

        self.lease.llama_return_requested = True   # 立即作废宽限期，触发还卡
        self.lease.last_llm_activity = time.monotonic()

        wait_sec = self._llm_wait_budget()
        self.lease.log("llm_wait",
                       f"LLM 请求等卡，状态 {self.lease.state.value}，最多等 {wait_sec}s")

        self._llm_waiters += 1
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + wait_sec
            while loop.time() < deadline:
                if (self.lease.state is State.LLAMA_HOME
                        and self.probe.llama_container_running
                        and self.probe.llama and self.probe.llama.healthy):
                    return
                # 等待期间若 Comfy 又开始跑新任务，等下去已无意义 → 提前放弃
                if (self.lease.state is State.COMFY_BUSY
                        and wait_sec > self.cfg.llm_wait_busy_sec):
                    deadline = min(
                        deadline, loop.time() + self.cfg.llm_wait_busy_sec)
                    wait_sec = self.cfg.llm_wait_busy_sec
                    self.lease.log("llm_wait",
                                   "Comfy 开始新任务，等待预算下调为 "
                                   f"{self.cfg.llm_wait_busy_sec}s")
                await asyncio.sleep(0.5)

            raise GpuBusy(self._busy_reason(), retry_after=self._retry_after())
        finally:
            self._llm_waiters -= 1

    def _llm_wait_budget(self) -> int:
        """按当前状态选等待预算。"""
        st = self.lease.state
        if st is State.COMFY_BUSY:
            return self.cfg.llm_wait_busy_sec
        if st in (State.COMFY_GRACE, State.SWITCH_TO_LLAMA):
            # 宽限空转 / 正在还卡：值得等（还卡含 27B 冷加载）
            return self.cfg.llm_wait_grace_sec
        if st is State.SWITCH_TO_COMFY:
            # 刚把卡交出去，马上要拿回来不现实
            return self.cfg.llm_wait_busy_sec
        # LLAMA_HOME 但容器没起来（首启/被外部干掉）：等它拉起
        return self.cfg.llm_wait_grace_sec

    def _busy_reason(self) -> str:
        st = self.lease.state
        c = self.probe.comfy
        if st is State.COMFY_BUSY and c:
            return (f"GPU 正被 ComfyUI 占用（running={c.running}, pending={c.pending}）；"
                    "长任务不会被打断，请本轮走云端")
        if st is State.COMFY_GRACE:
            return "GPU 在 ComfyUI 宽限期，正在收回，请稍后重试"
        if st is State.SWITCH_TO_LLAMA:
            return "正在把 GPU 还给 llama（模型加载中，27B 冷启动可能需 30-90 秒）"
        if st is State.SWITCH_TO_COMFY:
            return "正在把 GPU 交给 ComfyUI"
        if st is State.FAULT:
            return f"调度器处于故障状态: {self.lease.fault_reason}"
        if not self.probe.llama_container_running:
            return "llama 容器未运行，正在拉起"
        return f"GPU 暂不可用（状态 {st.value}）"

    def _retry_after(self) -> int:
        if self.lease.state is State.SWITCH_TO_LLAMA:
            return 30
        if self.lease.state is State.COMFY_BUSY:
            return 120
        return 60

    # ---------------- 对外：Comfy 任务准入 ----------------

    async def comfy_can_execute(self) -> tuple[bool, str]:
        """Comfy 是否可以立刻执行任务。不可以时任务留在 gate 队列。"""
        if self.lease.comfy_owns_gpu:
            return True, "comfy 已持卡"
        if self.lease.is_switching:
            return False, f"切换中（{self.lease.state.value}）"
        if self.probe.llama and self.probe.llama.inferring:
            return False, "llama 正在推理，等本轮结束"
        return False, "需要先切卡"

    # ---------------- 切换：llama → comfy ----------------

    async def switch_to_comfy(self, reason: str) -> tuple[bool, str]:
        if self._switch_lock.locked():
            return False, "已有切换在进行中"
        async with self._switch_lock:
            if self.lease.comfy_owns_gpu:
                return True, "comfy 已持卡"
            if self.lease.state is not State.LLAMA_HOME:
                return False, f"当前状态 {self.lease.state.value} 不能切给 comfy"

            t0 = time.monotonic()
            baseline = self.probe.gpu.used_mb if self.probe.gpu and self.probe.gpu.ok else 0
            self.lease.transition(State.SWITCH_TO_COMFY, reason)
            notes: list[str] = []

            try:
                # 停容器（不是只卸权重）：用户配方开了 UNIFIED_MEMORY 且推 22 层到 CPU，
                # 只卸权重腾不出 RAM，视频峰值 60G+ 会 OOM
                ok, msg = await self.docker.stop_and_remove(
                    self.cfg.llama_container, grace_sec=20)
                notes.append(msg)
                if not ok:
                    self.lease.transition(State.FAULT, f"停 llama 失败: {msg}")
                    self._record_switch("to_comfy", t0, False, notes)
                    return False, msg

                freed, snap, why = await self.gpu.wait_until_freed(
                    baseline_mb=baseline,
                    window_sec=self.cfg.comfy_unload_window_sec,
                    target_free_mb=self.cfg.vram_free_mb,
                    drop_ratio=self.cfg.vram_drop_ratio,
                    poll_sec=self.cfg.poll_interval_sec,
                )
                notes.append(f"显存释放: {'ok' if freed else why}")
                if not freed:
                    # 容器都删了显存还没掉 → 可能是别的进程，记录但放行
                    self.lease.log("warn", f"停容器后显存未达阈值: {why}")

                self.lease.transition(State.COMFY_BUSY, "llama 已让出 GPU")
                self.lease.last_comfy_activity = time.monotonic()
                self._record_switch("to_comfy", t0, True, notes)
                return True, "; ".join(notes)
            except Exception as exc:  # noqa: BLE001
                self.lease.transition(State.FAULT, f"切给 comfy 异常: {exc}")
                self._record_switch("to_comfy", t0, False, notes + [str(exc)])
                return False, str(exc)

    # ---------------- 切换：comfy → llama ----------------

    async def switch_to_llama(self, reason: str) -> tuple[bool, str]:
        if self._switch_lock.locked():
            return False, "已有切换在进行中"
        async with self._switch_lock:
            if self.lease.state is State.LLAMA_HOME:
                return True, "llama 已持卡"
            if not self.lease.comfy_owns_gpu and self.lease.state is not State.FAULT:
                return False, f"当前状态 {self.lease.state.value} 不能还卡"

            t0 = time.monotonic()
            baseline = self.probe.gpu.used_mb if self.probe.gpu and self.probe.gpu.ok else 0
            self.lease.transition(State.SWITCH_TO_LLAMA, reason)
            notes: list[str] = []
            assert self.client is not None

            try:
                # 两段式释放 Comfy 显存
                try:
                    notes += await self.comfy.free_two_stage(self.client, aggressive=True)
                except ComfyAuthError as exc:
                    # 硬失败：token 无效意味着调度器整个瞎掉，必须让人看见
                    self.lease.transition(State.FAULT, f"ComfyUI 鉴权失败: {exc}")
                    self._record_switch("to_llama", t0, False, notes + [str(exc)])
                    return False, f"ComfyUI 鉴权失败（检查 COMFY_ADMIN_TOKEN）: {exc}"

                freed, snap, why = await self.gpu.wait_until_freed(
                    baseline_mb=baseline,
                    window_sec=self.cfg.comfy_unload_window_sec,
                    target_free_mb=self.cfg.vram_free_mb,
                    drop_ratio=self.cfg.vram_drop_ratio,
                    poll_sec=self.cfg.poll_interval_sec,
                )
                notes.append(f"显存释放: {'ok' if freed else why}")

                if not freed and self.cfg.allow_docker_restart:
                    ok, msg = await self.docker.restart(self.cfg.comfy_container)
                    notes.append(f"兜底重启 comfy: {msg}")
                    freed, _, why2 = await self.gpu.wait_until_freed(
                        baseline_mb=baseline,
                        window_sec=self.cfg.comfy_unload_window_sec,
                        target_free_mb=self.cfg.vram_free_mb,
                        drop_ratio=self.cfg.vram_drop_ratio,
                        poll_sec=self.cfg.poll_interval_sec,
                    )
                    notes.append(f"重启后显存: {'ok' if freed else why2}")

                if not freed:
                    self.lease.transition(State.FAULT, f"comfy 显存未释放: {why}")
                    self._record_switch("to_llama", t0, False, notes)
                    return False, why

                ok, msg = await self._start_llama()
                notes.append(msg)
                if not ok:
                    self.lease.transition(State.FAULT, f"拉起 llama 失败: {msg}")
                    self._record_switch("to_llama", t0, False, notes)
                    return False, msg

                self.lease.llama_return_requested = False
                self.lease.transition(State.LLAMA_HOME, "llama 已就绪")
                self._record_switch("to_llama", t0, True, notes)
                return True, "; ".join(notes)
            except Exception as exc:  # noqa: BLE001
                self.lease.transition(State.FAULT, f"还卡异常: {exc}")
                self._record_switch("to_llama", t0, False, notes + [str(exc)])
                return False, str(exc)

    async def _start_llama(self) -> tuple[bool, str]:
        """按配方拉起 llama。requested_recipe 优先（用户第 8 条 Activate 语义）。"""
        name = self.lease.requested_recipe or self.lease.active_recipe or self.cfg.default_recipe
        try:
            rec = self.recipes.load(name)
        except Exception as exc:  # noqa: BLE001
            return False, f"配方 {name!r} 不可用: {exc}"

        await self.docker.stop_and_remove(self.cfg.llama_container, grace_sec=10)
        argv = build_docker_args(
            rec, self.cfg.managed_label,
            debug_port=0,
            container_name_override=self.cfg.llama_container,
        )
        ok, msg = await self.docker.run(argv)
        if not ok:
            return False, msg

        assert self.client is not None
        healthy, hmsg = await self.llama.wait_healthy(
            self.client, timeout_sec=self.cfg.llama_load_timeout_sec, poll_sec=2.0)
        if not healthy:
            tail = await self.docker.logs_tail(self.cfg.llama_container, 40)
            return False, f"{hmsg}；容器日志尾部: {tail[-600:]}"

        self.lease.active_recipe = name
        if self.lease.requested_recipe == name:
            self.lease.requested_recipe = ""
        return True, f"llama 已按配方 {name!r} 就绪"

    def _record_switch(self, kind: str, t0: float, ok: bool, notes: list[str]) -> None:
        entry = {
            "kind": kind,
            "ok": ok,
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "notes": notes,
            "at": time.time(),
        }
        self.switch_history.append(entry)
        del self.switch_history[:-30]
        self.lease.log("switch", f"{kind} {'成功' if ok else '失败'} "
                                 f"({entry['elapsed_sec']}s): {'; '.join(notes)[:300]}")

    # ---------------- 后台主循环 ----------------

    async def tick(self) -> None:
        """一次调度决策。由后台循环periodic调用，也可在测试里手工调。"""
        await self.refresh()
        st = self.lease.state
        comfy = self.probe.comfy
        llama = self.probe.llama

        if self.lease.is_switching:
            if self.lease.switch_elapsed() > self.cfg.switch_timeout_sec:
                self.lease.log("warn",
                               f"切换超时 {round(self.lease.switch_elapsed())}s，"
                               f"进入 FAULT 等人工介入")
                self.lease.transition(State.FAULT, "切换超时")
            return

        if st is State.FAULT:
            return   # 需要人工或显式恢复动作

        if st is State.LLAMA_HOME:
            # llama 容器不在（首次启动或被外部干掉）→ 拉起
            if not self.probe.llama_container_running and self.cfg.autostart_llama:
                await self._autostart()
                return
            # Comfy 有活且 llama 不忙 → 借卡
            if comfy and comfy.busy and llama and not llama.inferring:
                await self.switch_to_comfy(
                    f"comfy 有任务 running={comfy.running} pending={comfy.pending}")
            return

        if st is State.COMFY_BUSY:
            if comfy and comfy.idle_and_known:
                self.lease.transition(State.COMFY_GRACE, "comfy 队列已空")
                self.lease.last_comfy_activity = time.monotonic()
            return

        if st is State.COMFY_GRACE:
            if comfy and comfy.busy:
                self.lease.transition(State.COMFY_BUSY, "宽限期内又有新任务，续租")
                self.lease.last_comfy_activity = time.monotonic()
                return
            # LLM 在等 或 宽限到期 → 还卡
            if self.lease.llama_return_requested or self._llm_waiters > 0:
                await self.switch_to_llama("LLM 请求在等卡")
            elif self.lease.grace_remaining() <= 0:
                await self.switch_to_llama("宽限期到期")
            return

    async def _autostart(self) -> None:
        async with self._switch_lock:
            if self.probe.llama_container_running:
                return
            self.lease.log("autostart", "llama 容器不在，按默认配方拉起")
            t0 = time.monotonic()
            ok, msg = await self._start_llama()
            self._record_switch("autostart", t0, ok, [msg])
            if not ok:
                self.lease.transition(State.FAULT, f"自动拉起 llama 失败: {msg}")

    async def run_forever(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001
                self.lease.log("error", f"tick 异常: {type(exc).__name__}: {exc}")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
