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
import uuid
from dataclasses import dataclass

import httpx

from .backends.comfy import ComfyAuthError, ComfyBackend, ComfyStatus
from .backends.llama import LlamaBackend, LlamaStatus
from .config import Config
from .docker_mgr import DockerManager
from .gpu import GpuMonitor, GpuSnapshot
from .model_routes import (
    ModelRegistry, ModelRoute, ModelRouteError, ReasoningError, canonical_reasoning,
)
from .recipes import Recipe, RecipeStore, build_docker_args


# Basalt 的 Python HTTP wrapper 在引擎子进程死亡后不会退出：
# /health 仍 200 但 loaded=false/loading=false，/props 503。gate 只看到
# “容器在跑”就会一直判它“正在推理”，永远拒绝拆模型。连续确认这个签名
# 达到该秒数且当前没有在途 pin，就重启 llama 容器恢复。
LLAMA_DEAD_RECOVER_SEC = 20.0
LLAMA_DEAD_RECOVER_COOLDOWN_SEC = 120.0


class GpuBusy(RuntimeError):
    """GPU 被对方占用且等待超时。调用方应回 503 让 客户端 fallback。"""

    def __init__(self, reason: str, retry_after: int = 60) -> None:
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


class ModelUnavailable(RuntimeError):
    """目标模型无法安全就绪（切换失败/身份不符/未健康）。绝不能拿旧模型代答。"""

    def __init__(self, message: str, retry_after: int = 30) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after


class RequestPin:
    """一次推理请求的 pin。释放必须 exactly-once，且可挂多个释放动作。"""

    def __init__(self, sched: "Scheduler", model: str, recipe: str) -> None:
        self.sched = sched
        self.model = model
        self.recipe = recipe
        self.released = False
        # 只有真正拿到单 slot、可能已经进入推理/响应生命周期的 pin 才算
        # “已执行”；排队中的 pin 不得成为其它路由破坏性切换的死锁源。
        self.holds_slot = False
        self._releases: list = []
        self._seq = id(self)

    def add_release(self, fn) -> None:
        if self.released:
            fn()
        else:
            self._releases.append(fn)

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.holds_slot = False
        actions, self._releases = self._releases, []
        for fn in reversed(actions):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self.sched.lease.log("pin_error", f"pin 释放失败: {exc}")
        self.sched._pins.pop(self._seq, None)
        self.sched.lease.log("pin", f"release model={self.model} recipe={self.recipe}")


@dataclass(frozen=True)
class ObservationToken:
    """一次事实观察的归属；epoch/owner 必须先于裸 seq 检查。"""
    seq: int
    resource_epoch: int
    owner_id: str
    in_lifecycle: bool


@dataclass
class StageCandidate:
    """root 私有候选；只在最终同步提交时发布。"""
    recipe: str
    status: LlamaStatus | None = None
    alias: str = ""
    actual_recipe: str = ""
    alias_consistent: bool = True
    docker_known: bool = True
    running: bool = True
    set_active: bool = True
    clear_requested: bool = True


@dataclass
class LifecycleState:
    """一个 root 的 canonical 状态；内层 owner 共享同一对象。"""
    owner_id: str
    resource_epoch: int
    revoked: bool = False
    revoke_reason: str = ""
    candidate: StageCandidate | None = None
    child: asyncio.Task | None = None


@dataclass
class LifecycleOwner:
    """root 生命周期所有者；内层只持有同一对象，不另建 root。"""
    owner_id: str
    resource_epoch: int
    root: bool = True
    state: LifecycleState | None = None


@dataclass
class IdentityEvidence:
    """身份/profile 采集结果；complete 表示可用于破坏性动作的完整事实。"""
    status: LlamaStatus | None = None
    alias: str = ""
    recipe: str = ""
    profile_recipe: str = ""
    alias_consistent: bool = True
    complete: bool = False
    error: str = ""


@dataclass
class Probe:
    """一次探测快照，供状态页和调度决策共用。"""
    gpu: GpuSnapshot | None = None
    comfy: ComfyStatus | None = None
    llama: LlamaStatus | None = None
    llama_container_running: bool = False
    at: float = 0.0
    # Docker inspect 是否得到可判定事实；unknown 时不把旧 running/idle 当许可。
    docker_known: bool = True
    docker_error: str = ""
    # 完整事实（不等于 idle）；partial 只由局部 recover 成功发布。
    fact_complete: bool = False
    partial_recover: bool = False
    fact_epoch: int = 0
    fact_seq: int = 0
    actual_alias: str = ""
    actual_recipe: str = ""
    alias_consistent: bool = True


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
        self._llm_slot_lock = asyncio.Lock()
        self._slot_owner: asyncio.Task | None = None
        # 并行闸门：模型已就绪时允许 N 路同时在途（LLM_MAX_INFLIGHT）。
        # 需要切换模型时先排空（_serial_waiters > 0 期间不再放新请求进并行区）。
        self._inflight = 0
        self._serial_waiters = 0
        self._registry_lock = asyncio.Lock()
        self._llm_waiters = 0
        self._llm_wait_cancelled = False
        self._pins: dict[int, RequestPin] = {}
        self._comfy_waiters = 0
        self._comfy_reservations = 0
        self._model_switch_task: asyncio.Task | None = None
        self._switch_target: str = ""
        self._llama_dead_since: float | None = None
        self._llama_dead_cooldown_until: float = 0.0
        self.probe = Probe()
        # 事实观察代际：每次 refresh/recover 开始先占一个序号；只有最新序号
        # 才有权发布事实/身份。旧观察无论成功、unknown、异常或取消，迟到时
        # 都不能覆盖较新的完整观察。
        self._observation_seq: int = 0
        self._latest_observation_seq: int = 0
        self._observation_owner_id: str = ""
        self._resource_epoch: int = 0
        self._lifecycle_owner: LifecycleOwner | None = None
        self.client: httpx.AsyncClient | None = None
        self.switch_history: list[dict] = []
        self.registry = ModelRegistry.load_safe(cfg, recipes)

    # ---------------- 探测 ----------------

    def _begin_observation(self, reason: str) -> ObservationToken:
        """开始一次事实观察；生命周期内的观察只诊断，不发布事实。"""
        owner = self._lifecycle_owner
        if owner is not None:
            return ObservationToken(
                seq=self._latest_observation_seq,
                resource_epoch=self._resource_epoch,
                owner_id=owner.owner_id,
                in_lifecycle=True,
            )
        self._observation_seq += 1
        seq = self._observation_seq
        self._latest_observation_seq = seq
        self._observation_owner_id = f"obs-{seq}-{uuid.uuid4().hex[:8]}"
        # 同步撤销旧许可：inspect 尚未返回前，旧 idle/ready 不能当授权。
        self.probe.docker_known = False
        self.probe.docker_error = f"Docker 容器事实观察未完成（{reason}）"[:300]
        self.probe.llama_container_running = False
        self.probe.llama = LlamaStatus(
            container_running=False, checked_at=time.monotonic(),
            error=f"事实观察未完成（{reason}）"[:200],
        )
        self.probe.fact_complete = False
        self.probe.partial_recover = False
        self.probe.alias_consistent = True
        self.probe.actual_alias = ""
        self.probe.actual_recipe = ""
        self.probe.at = time.monotonic()
        return ObservationToken(
            seq=seq,
            resource_epoch=self._resource_epoch,
            owner_id=self._observation_owner_id,
            in_lifecycle=False,
        )

    def _observation_current(self, token: ObservationToken) -> bool:
        if token.in_lifecycle:
            return False
        if token.resource_epoch != self._resource_epoch:
            return False
        if token.owner_id != self._observation_owner_id:
            return False
        return token.seq == self._latest_observation_seq

    def _invalidate_observation(self, token: ObservationToken, reason: str) -> None:
        """只允许 token 自己把失败/取消收口为 unknown。"""
        if not self._observation_current(token):
            return
        self.probe.docker_known = False
        self.probe.docker_error = reason[:300]
        self.probe.llama_container_running = False
        self.probe.llama = LlamaStatus(
            container_running=False, checked_at=time.monotonic(),
            error=reason[:200],
        )
        self.probe.fact_complete = False
        self.probe.partial_recover = False
        self.probe.alias_consistent = False
        self.probe.actual_alias = ""
        self.probe.actual_recipe = ""
        self.probe.at = time.monotonic()

    # ---------------- root lifecycle ----------------

    def _begin_lifecycle_root(self, reason: str) -> tuple[LifecycleOwner, bool]:
        """root 创建：已有 root 时只返回 non-root 引用，调用方不得借用。"""
        current = self._lifecycle_owner
        if current is not None:
            return LifecycleOwner(
                owner_id=current.owner_id,
                resource_epoch=current.resource_epoch,
                root=False,
                state=current.state,
            ), False
        self._resource_epoch += 1
        self._observation_seq += 1
        self._latest_observation_seq = self._observation_seq
        self._observation_owner_id = ""
        state = LifecycleState(
            owner_id=f"lc-{self._resource_epoch}-{uuid.uuid4().hex[:8]}",
            resource_epoch=self._resource_epoch,
        )
        owner = LifecycleOwner(
            owner_id=state.owner_id,
            resource_epoch=state.resource_epoch,
            root=True,
            state=state,
        )
        self._lifecycle_owner = owner
        self._invalidate_lifecycle_facts(
            f"生命周期事实未完成（{reason}）")
        return owner, True

    def _begin_lifecycle(self, reason: str) -> LifecycleOwner:
        """兼容入口；已有 root 时返回 non-root owner，不嵌套推进 epoch。"""
        owner, _ = self._begin_lifecycle_root(reason)
        return owner

    def _owner_state(self, owner: LifecycleOwner | None) -> LifecycleState | None:
        """只有仍为 current 的同 owner/epoch/state 才能取得 canonical 状态。"""
        if owner is None or owner.state is None:
            return None
        current = self._lifecycle_owner
        if current is None:
            return None
        if (current.owner_id != owner.owner_id
                or current.resource_epoch != owner.resource_epoch):
            return None
        if current.state is not owner.state:
            return None
        return owner.state

    def _stage_owned(self, owner: LifecycleOwner) -> bool:
        """成功提交/发起下一阶段的权利；失去 revoked 后立即为 False。"""
        state = self._owner_state(owner)
        return state is not None and not state.revoked

    def _invalidate_lifecycle_facts(self, reason: str) -> None:
        """只失效当前 root 的公开事实，不动 Lease/active/requested/history。"""
        self.probe.docker_known = False
        self.probe.docker_error = reason[:300]
        self.probe.llama_container_running = False
        self.probe.llama = LlamaStatus(
            container_running=False, checked_at=time.monotonic(),
            error=reason[:200],
        )
        self.probe.fact_complete = False
        self.probe.partial_recover = False
        self.probe.alias_consistent = False
        self.probe.actual_alias = ""
        self.probe.actual_recipe = ""
        self.probe.at = time.monotonic()

    def _revoke_lifecycle(self, owner: LifecycleOwner | None, reason: str) -> str:
        """持久撤销 canonical 提交权；旧 state 只标记，不污染新 owner。"""
        if owner is None or owner.state is None:
            return ""
        owner.state.revoked = True
        owner.state.revoke_reason = reason
        if self._owner_state(owner) is not None:
            self._invalidate_lifecycle_facts(reason)
            self.lease.log("lifecycle_revoke", reason)
        return reason

    def _fail_lifecycle(self, owner: LifecycleOwner, expected_from: State,
                        reason: str) -> bool:
        """失败收口与成功权限分离：revoked 不妨碍同一 root 收 FAULT。"""
        state = self._owner_state(owner)
        if state is None:
            return False
        if expected_from is not None and self.lease.state is expected_from:
            try:
                self.lease.transition(State.FAULT, reason)
            except Exception:
                pass
        self._revoke_lifecycle(owner, reason)
        return True

    def _commit_lifecycle_success(
        self,
        owner: LifecycleOwner,
        expected_from: State | None,
        target_state: State | None,
        kind: str,
        t0: float,
        notes: list[str],
    ) -> bool:
        """同步最终提交；不得在发布过程中插入 await 或外部 I/O。"""
        state = self._owner_state(owner)
        if state is None or state.revoked or state.candidate is None:
            return False
        if expected_from is not None and self.lease.state is not expected_from:
            return False
        candidate = state.candidate
        if target_state is not None:
            try:
                self.lease.transition(
                    target_state, f"root 最终提交: {candidate.recipe}")
            except Exception:
                return False
        try:
            self.probe.docker_known = candidate.docker_known
            self.probe.docker_error = ""
            self.probe.llama_container_running = candidate.running
            self.probe.llama = candidate.status
            self.probe.fact_complete = False
            self.probe.partial_recover = False
            self.probe.alias_consistent = candidate.alias_consistent
            self.probe.actual_alias = candidate.alias
            self.probe.actual_recipe = candidate.actual_recipe
            self.probe.at = time.monotonic()
            if candidate.set_active:
                self.lease.active_recipe = candidate.recipe
            if (candidate.clear_requested
                    and self.lease.requested_recipe == candidate.recipe):
                self.lease.requested_recipe = ""
            if kind:
                self._record_switch(kind, t0, True, notes)
        except Exception:
            return False
        return True

    def _end_lifecycle(self, owner: LifecycleOwner, committed: bool,
                       reason: str) -> None:
        """root 唯一、同步、幂等地结束；内层 owner 不会结束 root。"""
        current = self._lifecycle_owner
        if (current is None or not owner.root
                or current.owner_id != owner.owner_id):
            return
        state = self._owner_state(owner)
        if state is None:
            return
        if committed and state.revoked:
            committed = False
            reason = state.revoke_reason or reason
        if not committed:
            self._invalidate_lifecycle_facts(reason)
        else:
            self.probe.fact_complete = False
            self.probe.partial_recover = False
        state.candidate = None
        state.child = None
        self._lifecycle_owner = None
        self._resource_epoch += 1
        self._observation_seq += 1
        self._latest_observation_seq = self._observation_seq
        self._observation_owner_id = ""
        self.lease.log("lifecycle_end", reason)

    async def _drain_child(self, child: asyncio.Task | None) -> bool:
        """等 child 实际 done；额外 caller cancel 不再次打断 child。"""
        if child is None:
            return False
        current = asyncio.current_task()
        before = current.cancelling() if current is not None else 0
        interrupted = False
        while not child.done():
            try:
                await asyncio.shield(child)
            except asyncio.CancelledError:
                if child.done():
                    if current is not None and current.cancelling() > before:
                        interrupted = True
                    break
                # 第二次/后续 caller cancel 只记住，不重复 child.cancel()。
                interrupted = True
                continue
            except BaseException:
                break
        try:
            child.result()
        except BaseException:
            pass
        if current is not None and current.cancelling() > before:
            interrupted = True
        return interrupted

    # ---------------- 身份/profile 采集 ----------------

    def _recipe_for_alias(self, alias: str) -> str:
        if not alias:
            return ""
        for route in self.registry.routes():
            if alias in self._route_identity_names(route):
                return route.recipe
        try:
            return self.recipes.load(alias).name
        except Exception:  # noqa: BLE001
            return ""

    def _route_for_recipe(self, name: str) -> ModelRoute:
        for route in self.registry.routes():
            if route.recipe == name:
                return route
        rec = self.recipes.load(name)
        return ModelRoute(
            name=rec.name, recipe=rec.name,
            upstream_model=rec.alias or rec.name,
        )

    def _busy_probe_for(self, name: str) -> str:
        try:
            rec = self.recipes.load(name)
            return rec.busy_probe or "llamacpp_slots"
        except Exception:  # noqa: BLE001
            return "llamacpp_slots"

    async def _collect_identity(
        self,
        info,
        diagnostic_recipe: str,
        *,
        full: bool,
    ) -> IdentityEvidence:
        """先取实际 alias，再按实际配方 probe；第二次 alias 漂移不授权 idle。"""
        assert self.client is not None
        first_probe = (self._busy_probe_for(diagnostic_recipe)
                       if diagnostic_recipe else "llamacpp_slots")
        st = await self.llama.status(
            self.client,
            busy_probe=first_probe,
            container_running=True,
        )
        actual = st.alias or ""
        actual_recipe = self._recipe_for_alias(actual)
        need_second = bool(actual_recipe) and (
            full or not diagnostic_recipe or actual_recipe != diagnostic_recipe)
        if not need_second:
            return IdentityEvidence(
                status=st, alias=actual, recipe=actual_recipe,
                profile_recipe=actual_recipe or diagnostic_recipe,
                alias_consistent=True, complete=bool(actual_recipe),
            )
        second = await self.llama.status(
            self.client,
            busy_probe=self._busy_probe_for(actual_recipe),
            container_running=True,
        )
        consistent = (second.alias or "") == actual
        return IdentityEvidence(
            status=second,
            alias=second.alias or "",
            recipe=actual_recipe,
            profile_recipe=actual_recipe,
            alias_consistent=consistent,
            complete=consistent and bool(actual_recipe),
        )

    async def _collect_full(self, token: ObservationToken, info) -> Probe:
        assert self.client is not None
        probe = Probe(
            at=time.monotonic(),
            llama_container_running=info.running,
            docker_known=info.known,
            docker_error=info.error,
            fact_epoch=self._resource_epoch,
            fact_seq=token.seq,
        )
        probe.gpu = await self.gpu.read()
        probe.comfy = await self.comfy.status(self.client)
        if not info.known:
            probe.llama = LlamaStatus(
                container_running=False, checked_at=time.monotonic(),
                error=f"Docker 容器事实未知: {info.error}"[:200],
            )
            probe.fact_complete = False
            probe.alias_consistent = False
            return probe
        if not info.running:
            probe.llama = LlamaStatus(
                container_running=False, checked_at=time.monotonic(),
                error="容器未运行",
            )
            probe.fact_complete = True
            probe.alias_consistent = True
            return probe
        diagnostic = ""
        label = info.recipe or ""
        if label:
            try:
                self.recipes.load(label)
                diagnostic = label
            except Exception:  # noqa: BLE001
                diagnostic = ""
        if not diagnostic:
            active = self.lease.active_recipe or ""
            if active:
                try:
                    self.recipes.load(active)
                    diagnostic = active
                except Exception:  # noqa: BLE001
                    diagnostic = ""
        evidence = await self._collect_identity(info, diagnostic, full=True)
        probe.llama = evidence.status
        probe.actual_alias = evidence.alias
        probe.actual_recipe = evidence.recipe
        probe.alias_consistent = evidence.alias_consistent
        probe.fact_complete = bool(
            evidence.complete and evidence.status is not None
            and evidence.status.reachable and evidence.status.healthy)
        return probe

    async def refresh(self) -> Probe:
        assert self.client is not None
        token = self._begin_observation("refresh")
        try:
            info = await self.docker.inspect(self.cfg.llama_container)
            if not self._observation_current(token) and not token.in_lifecycle:
                return self.probe
            probe = await self._collect_full(token, info)
            if not self._observation_current(token):
                return self.probe
            self.probe = probe
            if probe.comfy and probe.comfy.authorized is False and probe.comfy.reachable:
                self.lease.log("auth_error",
                               f"ComfyUI 管理调用被拒: {probe.comfy.error[:160]}")
            return probe
        except asyncio.CancelledError:
            self._invalidate_observation(token, "Docker 事实观察被取消")
            raise
        except Exception as exc:  # noqa: BLE001
            self._invalidate_observation(
                token, f"Docker 事实观察失败: {type(exc).__name__}: {exc}")
            return self.probe

    async def _refresh_for_action(self) -> None:
        """动作边界最多两次完整 refresh；只补被较新局部成功替代的旧观察。"""
        await self.refresh()
        if self.probe.partial_recover:
            await self.refresh()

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
        if self.lease.state is State.FAULT:
            raise GpuBusy(self._busy_reason(), retry_after=60)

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
                if self.lease.state is State.FAULT:
                    raise GpuBusy(self._busy_reason(), retry_after=60)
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
        except asyncio.CancelledError:
            # pin 由路由层 finally 释放；此时当前 pin 仍在，不能直接看 has_active_pins。
            # 无 pin 的直接调用可立即清；有 pin 时先登记，路由释放 pin 后再结算。
            if self._llm_waiters <= 1 and not self.has_active_pins:
                self.lease.llama_return_requested = False
                self.lease.log("llm_wait", "最后一个等待者取消，撤销幽灵还卡请求")
            else:
                self._llm_wait_cancelled = True
            raise
        finally:
            self._llm_waiters -= 1

    def settle_cancelled_wait(self) -> None:
        """路由释放取消请求的 pin 后调用；无等待者/在途 pin 时撤销幽灵意图。

        只由取消路径调用；正常 GpuBusy 503 仍需保留还卡意图供 tick 使用。
        """
        if self._llm_waiters > 0 or self.has_active_pins:
            return
        if self._llm_wait_cancelled or self.lease.llama_return_requested:
            self._llm_wait_cancelled = False
            self.lease.llama_return_requested = False
            self.lease.log("llm_wait", "最后一个等待者取消，撤销幽灵还卡请求")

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
        if st is State.SWITCHING_MODEL:
            return "正在切换 llama 模型配方（不打断在途请求）"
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

    # ---------------- 模型路由 + request pin ----------------

    def begin_request_pin(self, route: ModelRoute) -> RequestPin:
        pin = RequestPin(self, route.name, route.recipe)
        self._pins[pin._seq] = pin
        self.lease.log("pin", f"acquire model={route.name} recipe={route.recipe}")
        return pin

    @property
    def has_active_pins(self) -> bool:
        return any(not p.released for p in self._pins.values())

    def reserve_comfy(self) -> None:
        """取卡成功 → /prompt 上游返回之间占住 reservation，防 tick 误判空队列。"""
        self._comfy_reservations += 1

    def release_comfy(self) -> None:
        self._comfy_reservations = max(0, self._comfy_reservations - 1)
    async def try_reserve_comfy(self) -> bool:
        """原子登记 Comfy /prompt 提交窗口。

        必须与 switch_to_llama 共用 _switch_lock：若 return 先拿到锁并进入
        SWITCH_TO_LLAMA，则本次 reservation 失败；若 reservation 先登记，
        switch_to_llama 在动作边界看到它并拒绝。这样“检查后的 await 窗口”
        不会被新 Comfy 提交突破。
        """
        timeout = max(1.0, min(float(self.cfg.switch_timeout_sec), 10.0))
        try:
            await asyncio.wait_for(self._switch_lock.acquire(), timeout=timeout)
        except asyncio.TimeoutError:
            return False
        try:
            if not self.lease.comfy_owns_gpu or self.lease.is_switching:
                return False
            self._comfy_reservations += 1
            return True
        finally:
            self._switch_lock.release()


    def protected_recipes(self) -> set[str]:
        """当前/排队/在途/路由引用/默认配方都不允许删除或原地改身份。"""
        out = set(self.lease.protected_recipes())
        out |= self.registry.protected_recipes()
        out |= {p.recipe for p in self._pins.values() if not p.released}
        if self._switch_target:
            out.add(self._switch_target)
        return {r for r in out if r}

    def _route_identity_names(self, route: ModelRoute) -> set[str]:
        names = {route.name, route.recipe, route.upstream_model}
        try:
            rec = self.recipes.load(route.recipe)
            if rec.alias:
                names.add(rec.alias)
        except Exception:  # noqa: BLE001
            pass
        names.discard("")
        return names

    def _model_ready(self, route: ModelRoute) -> bool:
        """当前活动后端是否确实是请求的目标模型且健康。

        不发起网络探测：probe 是调度器的唯一事实来源；探测未知（alias 空/不健康）
        一律不 ready，绝不拿旧模型代答。
        """
        if self.lease.active_recipe != route.recipe:
            return False
        if not self.probe.llama_container_running:
            return False
        llama = self.probe.llama
        if not llama or not llama.healthy or not llama.reachable:
            return False
        if not self.probe.alias_consistent:
            return False
        if not llama.alias:
            return False
        # 必须是该路由声明的 upstream 身份，不能因为同 recipe 的另一个别名
        # 就认为目标模型已就绪（否则会把 A 的响应当 B）。
        return llama.alias == route.upstream_model

    def _llama_engine_dead(self) -> bool:
        """容器还在跑，但 Basalt 引擎子进程已经退出（wrapper 仍在应答）。

        判据来自 wrapper 自己的字段：/health 200 且 loaded=false、loading=false
        （加载中 loading=true，不算），同时 /props 503（引擎未运行）。
        不能只看 /health 状态码：Basalt 加载期间和引擎死亡后都回 200。
        """
        llama = self.probe.llama
        return bool(
            self.probe.docker_known
            and self.probe.llama_container_running
            and llama is not None
            and llama.reachable
            and not llama.healthy
            and llama.health_loaded is False
            and llama.health_loading is False
            and not llama.props_ok
        )

    def _pins_allow_destructive_switch(
        self, route: ModelRoute | None = None, *,
        allow_route_pins: bool = False,
        allow_queued_pins: bool = False,
    ) -> tuple[bool, str]:
        """只有目标路由自己的 pin 可以授权拆旧模型；其它在途请求一律不能。"""
        for pin in self._pins.values():
            if pin.released:
                continue
            if (allow_route_pins and route is not None
                    and pin.recipe == route.recipe):
                continue
            if allow_queued_pins and not pin.holds_slot:
                # 自动路由：尚未取得 slot 的 pin 只是排队请求，不能把当前
                # 路由卡死；它会在前一个请求释放 slot 后按自己的目标重新评估。
                continue
            return False, (f"有其它已执行 LLM 请求 pin 在途（model={pin.model}, "
                           f"recipe={pin.recipe}），不能拆模型/切换")
        return True, ""

    def _llama_switch_safe(self) -> tuple[bool, str]:
        """完整事实且健康、忙闲已知空闲 才允许拆模型；局部 recover 不授权。"""
        if not self.probe.docker_known:
            return False, f"Docker 容器事实未知，拒绝拆模型: {self.probe.docker_error}"
        if not self.probe.fact_complete:
            return False, "事实不完整（局部/未完成观察），拒绝拆模型"
        if not self.probe.llama_container_running:
            return True, ""
        if not self.probe.alias_consistent:
            return False, "profile 探测期间 alias 漂移，拒绝拆模型"
        llama = self.probe.llama
        if llama is None:
            return False, "llama 当前探测缺失，忙闲未知，拒绝拆模型"
        if not llama.reachable or not llama.healthy:
            return False, f"llama 不健康（reachable={llama.reachable}, healthy={llama.healthy}），拒绝拆模型"
        if not llama.idle_and_known:
            detail = "忙闲未知" if not llama.busy_known else "正在推理"
            return False, f"llama {detail}，拒绝拆模型"
        if not self.probe.actual_recipe:
            return False, "实际 alias 无对应配方/profile，拒绝拆模型"
        return True, ""

    def _destructive_switch_guard(
        self,
        route: ModelRoute | None = None,
        *,
        allow_route_pins: bool = False,
        allow_queued_pins: bool = False,
        require_comfy_idle: bool = True,
    ) -> tuple[bool, str]:
        """所有拆 llama/启动竞争模型的动作边界共享的只读守卫。

        必须在持有 _switch_lock 且刚完成 refresh 后调用；本函数不发 IO。
        Comfy 可达/鉴权/真实任务/提交 reservation、其它在途 pin、llama 健康
        和忙闲未知都在此统一拒绝，避免各入口各自漏一条。
        """
        if not self.probe.docker_known:
            return False, (f"Docker 容器事实未知，拒绝拆 llama/启动竞争模型: "
                           f"{self.probe.docker_error}")
        if self.lease.state is not State.LLAMA_HOME:
            return False, f"当前状态 {self.lease.state.value} 不是 llama 空闲持卡"
        ok, msg = self._pins_allow_destructive_switch(
            route, allow_route_pins=allow_route_pins,
            allow_queued_pins=allow_queued_pins)
        if not ok:
            return ok, msg
        if self._comfy_reservations > 0:
            return False, "Comfy /prompt 正在上游提交（reservation），拒绝拆模型"
        comfy = self.probe.comfy
        if comfy is None or not comfy.reachable:
            return False, "ComfyUI 忙闲探测失败/不可达，拒绝拆 llama"
        if not comfy.authorized:
            return False, "ComfyUI 管理鉴权失败，拒绝拆 llama"
        if not comfy.queue_known:
            return False, (f"ComfyUI 队列事实未知（{comfy.error[:160]}），"
                           "拒绝拆 llama/启动竞争模型")
        if require_comfy_idle and comfy.busy:
            return False, (f"ComfyUI 仍有 running={comfy.running}/pending={comfy.pending}，"
                           "拒绝拆 llama/启动竞争模型")
        if require_comfy_idle and self._comfy_waiters > 0:
            return False, "Comfy 正在等待 GPU，LLM 不得抢先拆模型"
        return self._llama_switch_safe()

    def _release_slot_lock(self) -> None:
        if self._llm_slot_lock.locked():
            self._llm_slot_lock.release()
            self._slot_owner = None
        else:
            self._slot_owner = None

    # ---------------- 并行闸门（LLM_MAX_INFLIGHT） ----------------

    def _release_inflight(self) -> None:
        self._inflight = max(0, self._inflight - 1)

    def _pins_same_recipe(self, route: ModelRoute) -> bool:
        """其它在途请求是否都属于同一配方（跨配方的请求必须先排空再切换）。"""
        for pin in self._pins.values():
            if pin.released or not pin.holds_slot:
                continue
            if pin.recipe != route.recipe:
                return False
        return True

    async def _enter_parallel(self, route: ModelRoute, pin: RequestPin) -> bool:
        """模型已就绪时占一个并行槽；不满足并行条件返回 False 交给慢路径。

        asyncio 单线程：检查与自增之间没有 await，不存在竞态。
        """
        limit = max(1, int(self.cfg.llm_max_inflight))
        if limit <= 1 or self._serial_waiters > 0 or self._comfy_waiters > 0:
            return False
        if not self._pins_same_recipe(route):
            return False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1, self.cfg.llm_queue_timeout_sec)
        while self._inflight >= limit:
            if loop.time() >= deadline:
                raise GpuBusy(
                    f"LLM 并行槽位已满（{limit} 路），排队超过 "
                    f"{self.cfg.llm_queue_timeout_sec}s", retry_after=30)
            await asyncio.sleep(0.05)
        self._inflight += 1
        pin.holds_slot = True
        pin.add_release(self._release_inflight)
        self.lease.last_llm_activity = time.monotonic()
        return True

    async def _drain_inflight(self, timeout: int) -> None:
        """切换模型前等在途请求自然结束；超时则 503，绝不拆正在生成的连接。"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(1, timeout)
        while self._inflight > 0:
            if loop.time() >= deadline:
                raise GpuBusy(
                    f"等待 {self._inflight} 路在途请求结束超过 {timeout}s，"
                    "拒绝在生成中拆模型", retry_after=30)
            await asyncio.sleep(0.05)

    async def ensure_model_for_request(self, route: ModelRoute, pin: RequestPin) -> None:
        """为一次推理请求排队并确保目标模型就绪。调用方已持有 pin。

        两条路径：
        - 快路径（LLM_MAX_INFLIGHT>1 且模型已就绪、在途 pin 同配方）：只占一个并行槽，
          不碰 _llm_slot_lock —— Basalt 的 --max-running 槽位就是这样被喂满的。
        - 慢路径：需要切换/等卡 → 先排空在途请求，再拿 _llm_slot_lock 串行完成切换。
          锁只保护「确保就绪」这一段，拿到就绪后立即释放，后续请求可继续并行。
        在途 pin 的 holds_slot=True 会继续阻止破坏性切换。
        """
        # Comfy 已经有等待者时，新 LLM 让行，避免 LLM 持续来请求饿死 Comfy。
        if self._comfy_waiters > 0:
            raise GpuBusy(
                "Comfy 正在等待 GPU，本轮 LLM 请求让行，请稍后重试", retry_after=30)
        if self._model_ready(route) and await self._enter_parallel(route, pin):
            return

        self._serial_waiters += 1
        try:
            await self._drain_inflight(self.cfg.llm_queue_timeout_sec)
            try:
                await asyncio.wait_for(
                    self._llm_slot_lock.acquire(),
                    timeout=self.cfg.llm_queue_timeout_sec,
                )
                self._slot_owner = asyncio.current_task()
                pin.holds_slot = True
            except asyncio.TimeoutError as exc:
                raise GpuBusy(
                    f"LLM 单 slot 排队超过 {self.cfg.llm_queue_timeout_sec}s",
                    retry_after=60,
                ) from exc
            except asyncio.CancelledError:
                # wait_for 在 acquire 刚成功、还没返回的边界被取消时，锁可能已被拿走；
                # 若没有别的 owner 记录，说明是本次 acquire，必须释放，避免幽灵锁。
                if self._llm_slot_lock.locked() and self._slot_owner is None:
                    self._llm_slot_lock.release()
                raise
            try:
                if not (self.lease.state is State.LLAMA_HOME
                        and not self.probe.llama_container_running
                        and self.docker is not None):
                    await self.acquire_for_llm()
                # 上一个响应刚结束/外部状态变化时，旧 probe 可能仍显示 inferring，
                # 会让 A→B 的第一次切换被误拒。有 Docker 管理能力时在 slot 内刷新一次。
                if self.docker is not None:
                    await self._refresh_for_action()
                    if not self.probe.docker_known:
                        raise ModelUnavailable(
                            "Docker 容器事实未知，拒绝自动模型切换: "
                            f"{self.probe.docker_error}")
                if not self._model_ready(route):
                    await self.switch_model(route)
                if not self._model_ready(route):
                    raise ModelUnavailable(
                        f"模型 {route.name!r} 未就绪（活动配方={self.lease.active_recipe!r}, "
                        f"状态={self.lease.state.value}）")
            finally:
                # 只保护「确保就绪」：立即放锁，让后续请求能并行进来（pin 仍挡切换）。
                self._release_slot_lock()
        finally:
            self._serial_waiters = max(0, self._serial_waiters - 1)

    async def switch_model(self, route: ModelRoute) -> None:
        """把单 slot 后端切到目标配方。请求取消不打断已开始的切换。"""
        if self._model_ready(route):
            return
        if self.docker is None:
            raise ModelUnavailable(
                f"模型 {route.name!r} 需要切换，但没有 Docker 管理能力")
        if not self.probe.docker_known:
            raise ModelUnavailable(
                f"模型 {route.name!r} 需要切换，但 Docker 容器事实未知，拒绝拆模型")
        if self.lease.state is not State.LLAMA_HOME:
            raise ModelUnavailable(
                f"模型 {route.name!r} 需要切换，但当前状态 {self.lease.state.value} 不能拆模型")
        # 正在推理 / 忙闲探测失败（501、metrics 缺失、超时）时绝不能拆模型。
        if self.probe.llama_container_running:
            llama = self.probe.llama
            if not llama or not llama.idle_and_known:
                raise ModelUnavailable(
                    f"模型 {route.name!r} 需要切换，但当前 llama "
                    f"{'忙闲未知' if not llama or not llama.busy_known else '正在推理'}，"
                    "拒绝拆模型")
        task = asyncio.create_task(self._switch_model_guarded(route))
        self._model_switch_task = task
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            self.lease.log("model_switch", "请求取消；切换任务继续受跟踪，不产生半状态")
            raise

    async def _switch_model_guarded(self, route: ModelRoute) -> None:
        t0 = time.monotonic()
        notes: list[str] = []
        lock_timeout = max(self.cfg.switch_timeout_sec, self.cfg.llama_load_timeout_sec)
        try:
            await asyncio.wait_for(self._switch_lock.acquire(), timeout=lock_timeout)
        except asyncio.TimeoutError as exc:
            raise ModelUnavailable(
                f"等待调度切换锁超过 {lock_timeout}s，模型 {route.name!r} 未切换") from exc
        owner: LifecycleOwner | None = None
        committed = False
        failed_recorded = False
        reason = ""
        try:
            if self._model_ready(route):
                return
            if self.lease.state is not State.LLAMA_HOME:
                raise ModelUnavailable(
                    f"模型 {route.name!r} 切换前状态变为 {self.lease.state.value}")
            await self._refresh_for_action()
            if self._model_ready(route):
                return
            ok, why = self._destructive_switch_guard(
                route, allow_route_pins=True, allow_queued_pins=True,
                require_comfy_idle=True)
            if not ok:
                raise ModelUnavailable(f"模型 {route.name!r} 切换被拒绝: {why}")
            owner, created = self._begin_lifecycle_root("switch_model")
            if not created:
                raise ModelUnavailable("已有 root，拒绝开始第二个模型切换")
            self._switch_target = route.recipe
            self.lease.transition(
                State.SWITCHING_MODEL, f"模型路由 {route.name} → 配方 {route.recipe}")
            ok, msg = await self._start_llama_bounded(
                route.recipe, expected_route=route, owner=owner)
            notes.append(msg)
            if not ok:
                reason = msg
                self._fail_lifecycle(owner, State.SWITCHING_MODEL, msg)
                self._record_switch("model", t0, False, notes)
                failed_recorded = True
                raise ModelUnavailable(msg)
            if not self._stage_owned(owner):
                reason = "bounded 成功后 root 已撤销"
                self._fail_lifecycle(owner, State.SWITCHING_MODEL, reason)
                self._record_switch("model", t0, False, notes + [reason])
                failed_recorded = True
                raise ModelUnavailable(reason)
            committed = self._commit_lifecycle_success(
                owner, State.SWITCHING_MODEL, State.LLAMA_HOME,
                "model", t0, notes)
            if not committed:
                reason = "模型切换最终提交失败"
                self._fail_lifecycle(owner, State.SWITCHING_MODEL, reason)
                self._record_switch("model", t0, False, notes + [reason])
                failed_recorded = True
                raise ModelUnavailable(reason)
            self.lease.llama_return_requested = False
        except asyncio.CancelledError:
            reason = reason or "模型切换任务被取消"
            if owner is not None and not committed:
                self._fail_lifecycle(owner, State.SWITCHING_MODEL, reason)
                if not failed_recorded:
                    self._record_switch("model", t0, False, notes + [reason])
                    failed_recorded = True
            raise
        except ModelUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            reason = f"模型切换异常: {type(exc).__name__}: {exc}"
            if owner is not None and not committed:
                self._fail_lifecycle(owner, State.SWITCHING_MODEL, reason)
                if not failed_recorded:
                    self._record_switch("model", t0, False, notes + [reason])
                    failed_recorded = True
            raise ModelUnavailable(str(exc)) from exc
        finally:
            if owner is not None:
                self._end_lifecycle(owner, committed, reason or "switch_model 未完成")
            self._switch_target = ""
            self._switch_lock.release()

    async def recover_active_recipe(self) -> str:
        """启动恢复：有效 label 保留诊断身份；无有效 label 才用当前 alias。"""
        if self.docker is None:
            return self.lease.active_recipe
        token = self._begin_observation("recover")
        try:
            info = await self.docker.inspect(self.cfg.llama_container)
        except asyncio.CancelledError:
            self._invalidate_observation(token, "Docker 恢复观察被取消")
            raise
        except Exception as exc:  # noqa: BLE001
            self._invalidate_observation(
                token, f"Docker 恢复观察失败: {type(exc).__name__}: {exc}")
            self.lease.log(
                "recover", f"Docker 恢复观察失败，保留 active_recipe: {exc}")
            return self.lease.active_recipe

        if not self._observation_current(token):
            return self.lease.active_recipe

        label = info.recipe or ""
        diagnostic = ""
        if label:
            try:
                self.recipes.load(label)
                diagnostic = label
            except Exception:  # noqa: BLE001
                diagnostic = ""
        self.probe.llama_container_running = info.running
        self.probe.docker_known = info.known
        self.probe.docker_error = info.error
        self.probe.fact_complete = False
        self.probe.partial_recover = False
        self.probe.alias_consistent = True
        self.probe.actual_alias = ""
        self.probe.actual_recipe = ""
        self.probe.at = time.monotonic()
        if not info.known:
            self.probe.llama = LlamaStatus(
                container_running=False, checked_at=time.monotonic(),
                error=f"Docker 容器事实未知: {info.error}"[:200],
            )
            self.lease.log(
                "recover", f"Docker 事实未知，保留 active_recipe: {info.error}")
            return self.lease.active_recipe
        # 只有得到可判定 Docker 事实后，才允许清除/替换诊断身份。
        # 无有效 label：不得保留旧 active/default，只能等当前 alias。
        self.lease.active_recipe = diagnostic
        if not info.running:
            self.lease.active_recipe = ""
            self.probe.llama = LlamaStatus(
                container_running=False, checked_at=time.monotonic(),
                error="容器未运行",
            )
            self.probe.partial_recover = True
            self.lease.log("recover", "llama 容器未运行，active_recipe 留空")
            return ""

        try:
            evidence = await self._collect_identity(
                info, diagnostic, full=False)
        except asyncio.CancelledError:
            self._invalidate_observation(token, "身份观察被取消")
            raise
        except Exception as exc:  # noqa: BLE001
            self._invalidate_observation(
                token, f"身份观察失败: {type(exc).__name__}: {exc}")
            self.lease.log("recover", f"身份观察失败，保留诊断身份: {exc}")
            return self.lease.active_recipe

        if not self._observation_current(token):
            return self.lease.active_recipe
        status = evidence.status
        self.probe.llama = status
        self.probe.llama_container_running = True
        self.probe.docker_known = True
        self.probe.actual_alias = evidence.alias
        self.probe.actual_recipe = evidence.recipe
        self.probe.alias_consistent = evidence.alias_consistent
        self.probe.partial_recover = bool(
            status is not None and status.reachable and status.healthy
            and evidence.alias_consistent)
        self.probe.fact_complete = False
        if diagnostic:
            self.lease.active_recipe = diagnostic
        elif evidence.recipe:
            self.lease.active_recipe = evidence.recipe
        else:
            self.lease.active_recipe = ""
        self.lease.log(
            "recover",
            f"局部恢复 label={diagnostic!r} actual={evidence.alias!r} "
            f"active={self.lease.active_recipe!r}")
        return self.lease.active_recipe

    def startup_recipe(self) -> str:
        return self.registry.default_recipe() or self.cfg.default_recipe

    async def activate_recipe(self, name: str, reason: str = "手动 Activate") -> tuple[bool, str]:
        """手动 Activate 统一走排他切换路径；在途 pin/推理时只登记下次使用。"""
        try:
            self.recipes.load(name)
        except Exception as exc:  # noqa: BLE001
            return False, f"配方 {name!r} 不可用: {exc}"
        if name == self.lease.active_recipe and self.probe.llama_container_running:
            return True, f"{name} 已是当前激活配方"
        if self.docker is None:
            return False, "没有 Docker 管理能力，不能切换配方"

        def defer(why: str) -> tuple[bool, str]:
            self.lease.requested_recipe = name
            self.lease.log("manual", f"{reason}: {name} 记为 REQUESTED NEXT（{why}）")
            return True, (f"{why}，{name} 已记为下次使用；不会打断正在跑的任务")

        if self.lease.state is not State.LLAMA_HOME or self.has_active_pins:
            return defer("GPU 当前不在 llama 空闲手上")
        if self._switch_lock.locked():
            return defer("已有切换在进行")

        async with self._switch_lock:
            if name == self.lease.active_recipe and self.probe.llama_container_running:
                return True, f"{name} 已是当前激活配方"
            if self.lease.state is not State.LLAMA_HOME or self.has_active_pins:
                return defer("进入切换锁后状态变化")
            try:
                await self._refresh_for_action()
            except Exception as exc:  # noqa: BLE001
                return defer(f"动作前探测失败: {type(exc).__name__}: {exc}")
            if name == self.lease.active_recipe and self.probe.llama_container_running:
                return True, f"{name} 已是当前激活配方"
            if self.lease.state is not State.LLAMA_HOME or self.has_active_pins:
                return defer("刷新后状态变化")
            ok, why = self._destructive_switch_guard(require_comfy_idle=True)
            if not ok:
                return defer(why)

            owner: LifecycleOwner | None = None
            committed = False
            failed_recorded = False
            t0 = time.monotonic()
            history: list[str] = []
            end_reason = ""
            try:
                owner, created = self._begin_lifecycle_root("activate_recipe")
                if not created:
                    return False, "已有 root，拒绝开始第二个手动切换"
                self._switch_target = name
                self.lease.transition(State.SWITCHING_MODEL, f"{reason}: {name}")
                ok, msg = await self._start_llama_bounded(name, owner=owner)
                history.append(msg)
                if not ok:
                    end_reason = msg
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, msg)
                    self._record_switch("manual", t0, False, history)
                    failed_recorded = True
                    return False, msg
                if not self._stage_owned(owner):
                    end_reason = "bounded 成功后 root 已撤销"
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                    self._record_switch("manual", t0, False, history + [end_reason])
                    failed_recorded = True
                    return False, end_reason
                committed = self._commit_lifecycle_success(
                    owner, State.SWITCHING_MODEL, State.LLAMA_HOME,
                    "manual", t0, history)
                if not committed:
                    end_reason = "手动切换最终提交失败"
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                    self._record_switch("manual", t0, False, history + [end_reason])
                    failed_recorded = True
                    return False, end_reason
                end_reason = f"已切换到 {name}：{msg}"
                return True, end_reason
            except asyncio.CancelledError:
                end_reason = "手动切换被取消"
                if owner is not None and not committed:
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                    if not failed_recorded:
                        self._record_switch("manual", t0, False, history + [end_reason])
                        failed_recorded = True
                raise
            except Exception as exc:  # noqa: BLE001
                end_reason = f"手动切换异常: {type(exc).__name__}: {exc}"
                if owner is not None and not committed:
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                    if not failed_recorded:
                        self._record_switch("manual", t0, False, history + [end_reason])
                        failed_recorded = True
                return False, end_reason
            finally:
                if owner is not None:
                    self._end_lifecycle(
                        owner, committed, end_reason or "activate 未完成")
                self._switch_target = ""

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
        if self.has_active_pins:
            return False, "有 LLM 请求在途（pin），不能切卡"
        if self._comfy_reservations > 0:
            return False, "Comfy /prompt 正在上游提交（reservation），不能重复切卡"
        if self._switch_lock.locked():
            return False, "已有切换在进行中"
        async with self._switch_lock:
            if self.lease.comfy_owns_gpu:
                return True, "comfy 已持卡"
            if self.lease.state is not State.LLAMA_HOME:
                return False, f"当前状态 {self.lease.state.value} 不能切给 comfy"
            if self.has_active_pins:
                return False, "有 LLM 请求在途（pin），不能切卡"
            if self._comfy_reservations > 0:
                return False, "Comfy /prompt 正在上游提交（reservation），不能重复切卡"
            if self.docker is None:
                return False, "没有 Docker 管理能力，不能切卡"
            await self._refresh_for_action()
            if self.has_active_pins:
                return False, "有 LLM 请求在途（pin），不能切卡"
            ok, why = self._destructive_switch_guard(
                require_comfy_idle=False)
            if not ok:
                return False, why

            owner, created = self._begin_lifecycle_root("switch_to_comfy")
            if not created:
                return False, "已有 root，拒绝开始第二个借卡动作"
            committed = False
            t0 = time.monotonic()
            baseline = self.probe.gpu.used_mb if self.probe.gpu and self.probe.gpu.ok else 0
            notes: list[str] = []
            end_reason = ""
            try:
                self.lease.transition(State.SWITCH_TO_COMFY, reason)
                ok, msg = await self.docker.stop_and_remove(
                    self.cfg.llama_container, grace_sec=20)
                notes.append(msg)
                if not self._stage_owned(owner):
                    end_reason = "停 llama 后 root 已撤销"
                    self._fail_lifecycle(owner, State.SWITCH_TO_COMFY, end_reason)
                    self._record_switch("to_comfy", t0, False, notes + [end_reason])
                    return False, end_reason
                if not ok:
                    end_reason = f"停 llama 失败: {msg}"
                    self._fail_lifecycle(owner, State.SWITCH_TO_COMFY, end_reason)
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
                if not self._stage_owned(owner):
                    end_reason = "GPU 等待后 root 已撤销"
                    self._fail_lifecycle(owner, State.SWITCH_TO_COMFY, end_reason)
                    self._record_switch("to_comfy", t0, False, notes + [end_reason])
                    return False, end_reason
                if not freed:
                    self.lease.log("warn", f"停容器后显存未达阈值: {why}")

                state = self._owner_state(owner)
                if state is None:
                    end_reason = "候选发布前 root 已失效"
                    self._fail_lifecycle(owner, State.SWITCH_TO_COMFY, end_reason)
                    self._record_switch("to_comfy", t0, False, notes + [end_reason])
                    return False, end_reason
                state.candidate = StageCandidate(
                    recipe=self.lease.active_recipe or self.cfg.default_recipe,
                    status=LlamaStatus(
                        container_running=False, checked_at=time.monotonic(),
                        error="llama 已让出 GPU"),
                    alias="", actual_recipe="", alias_consistent=True,
                    docker_known=True, running=False,
                    set_active=False, clear_requested=False,
                )
                committed = self._commit_lifecycle_success(
                    owner, State.SWITCH_TO_COMFY, State.COMFY_BUSY,
                    "to_comfy", t0, notes)
                if not committed:
                    end_reason = "借卡最终提交失败"
                    self._fail_lifecycle(owner, State.SWITCH_TO_COMFY, end_reason)
                    self._record_switch("to_comfy", t0, False, notes + [end_reason])
                    return False, end_reason
                self.lease.last_comfy_activity = time.monotonic()
                end_reason = "; ".join(notes)
                return True, end_reason
            except asyncio.CancelledError:
                end_reason = "切给 comfy 被取消，停在可诊断状态"
                self._fail_lifecycle(owner, State.SWITCH_TO_COMFY, end_reason)
                if not committed:
                    self._record_switch("to_comfy", t0, False, notes + ["cancelled"])
                raise
            except Exception as exc:  # noqa: BLE001
                end_reason = f"切给 comfy 异常: {exc}"
                self._fail_lifecycle(owner, State.SWITCH_TO_COMFY, end_reason)
                if not committed:
                    self._record_switch("to_comfy", t0, False, notes + [str(exc)])
                return False, str(exc)
            finally:
                self._end_lifecycle(owner, committed, end_reason or "switch_to_comfy 未完成")

    # ---------------- 切换：comfy → llama ----------------

    async def switch_to_llama(self, reason: str) -> tuple[bool, str]:
        if self._switch_lock.locked():
            return False, "已有切换在进行中"
        async with self._switch_lock:
            if self.lease.state is State.LLAMA_HOME:
                return True, "llama 已持卡"
            if not self.lease.comfy_owns_gpu and self.lease.state is not State.FAULT:
                return False, f"当前状态 {self.lease.state.value} 不能还卡"
            if self._comfy_reservations > 0:
                return False, "Comfy /prompt 还在上游提交中（reservation），拒绝提前收回"
            if self.docker is None:
                return False, "没有 Docker 管理能力，不能还卡"
            await self._refresh_for_action()
            if self._comfy_reservations > 0:
                return False, "Comfy /prompt 在探测期间进入提交窗口（reservation），拒绝提前收回"
            comfy = self.probe.comfy
            if comfy is None or not comfy.reachable:
                return False, "ComfyUI 忙闲探测失败，拒绝释放显存/重启 Comfy"
            if not comfy.authorized:
                if self.lease.state is not State.FAULT:
                    self.lease.transition(
                        State.FAULT, f"ComfyUI 鉴权失败，拒绝释放显存: {comfy.error[:200]}")
                self._record_switch("to_llama", time.monotonic(), False, [comfy.error])
                return False, f"ComfyUI 鉴权失败（检查 COMFY_ADMIN_TOKEN）: {comfy.error}"
            if not comfy.queue_known:
                self._record_switch("to_llama", time.monotonic(), False, [comfy.error])
                return False, (f"ComfyUI 队列事实未知（{comfy.error[:160]}），"
                               "拒绝释放显存/重启 Comfy")
            if comfy.busy:
                return False, (f"ComfyUI 仍有 running={comfy.running}/pending={comfy.pending}，"
                               "不打断任务、不释放显存")
            ok, why = self._llama_switch_safe()
            if not ok:
                return False, why

            owner, created = self._begin_lifecycle_root("switch_to_llama")
            if not created:
                return False, "已有 root，拒绝开始第二个还卡动作"
            committed = False
            t0 = time.monotonic()
            baseline = self.probe.gpu.used_mb if self.probe.gpu and self.probe.gpu.ok else 0
            notes: list[str] = []
            end_reason = ""
            assert self.client is not None
            try:
                self.lease.transition(State.SWITCH_TO_LLAMA, reason)
                try:
                    notes += await self.comfy.free_two_stage(self.client, aggressive=True)
                except ComfyAuthError as exc:
                    end_reason = f"ComfyUI 鉴权失败: {exc}"
                    self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                    self._record_switch("to_llama", t0, False, notes + [str(exc)])
                    return False, f"ComfyUI 鉴权失败（检查 COMFY_ADMIN_TOKEN）: {exc}"
                if not self._stage_owned(owner):
                    end_reason = "Comfy 释放后 root 已撤销"
                    self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                    self._record_switch("to_llama", t0, False, notes + [end_reason])
                    return False, end_reason

                freed, snap, why = await self.gpu.wait_until_freed(
                    baseline_mb=baseline,
                    window_sec=self.cfg.comfy_unload_window_sec,
                    target_free_mb=self.cfg.vram_free_mb,
                    drop_ratio=self.cfg.vram_drop_ratio,
                    poll_sec=self.cfg.poll_interval_sec,
                )
                notes.append(f"显存释放: {'ok' if freed else why}")
                if not self._stage_owned(owner):
                    end_reason = "GPU 等待后 root 已撤销"
                    self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                    self._record_switch("to_llama", t0, False, notes + [end_reason])
                    return False, end_reason

                if not freed and self.cfg.allow_docker_restart:
                    ok, msg = await self.docker.restart(self.cfg.comfy_container)
                    notes.append(f"兜底重启 comfy: {msg}")
                    if not self._stage_owned(owner):
                        end_reason = "重启 comfy 后 root 已撤销"
                        self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                        self._record_switch("to_llama", t0, False, notes + [end_reason])
                        return False, end_reason
                    freed, _, why2 = await self.gpu.wait_until_freed(
                        baseline_mb=baseline,
                        window_sec=self.cfg.comfy_unload_window_sec,
                        target_free_mb=self.cfg.vram_free_mb,
                        drop_ratio=self.cfg.vram_drop_ratio,
                        poll_sec=self.cfg.poll_interval_sec,
                    )
                    notes.append(f"重启后显存: {'ok' if freed else why2}")
                    if not self._stage_owned(owner):
                        end_reason = "重启后 GPU 等待 root 已撤销"
                        self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                        self._record_switch("to_llama", t0, False, notes + [end_reason])
                        return False, end_reason

                if not freed:
                    end_reason = f"comfy 显存未释放: {why}"
                    self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                    self._record_switch("to_llama", t0, False, notes)
                    return False, why

                ok, msg = await self._start_llama_bounded(owner=owner)
                notes.append(msg)
                if not ok:
                    end_reason = msg
                    self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                    self._record_switch("to_llama", t0, False, notes)
                    return False, msg
                if not self._stage_owned(owner):
                    end_reason = "bounded 成功后 root 已撤销"
                    self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                    self._record_switch("to_llama", t0, False, notes + [end_reason])
                    return False, end_reason

                committed = self._commit_lifecycle_success(
                    owner, State.SWITCH_TO_LLAMA, State.LLAMA_HOME,
                    "to_llama", t0, notes)
                if not committed:
                    end_reason = "还卡最终提交失败"
                    self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                    self._record_switch("to_llama", t0, False, notes + [end_reason])
                    return False, end_reason
                self.lease.llama_return_requested = False
                end_reason = "llama 已就绪"
                return True, "; ".join(notes)
            except asyncio.CancelledError:
                end_reason = "还卡被取消，停在可诊断状态"
                self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                if not committed:
                    self._record_switch("to_llama", t0, False, notes + ["cancelled"])
                raise
            except Exception as exc:  # noqa: BLE001
                end_reason = f"还卡异常: {exc}"
                self._fail_lifecycle(owner, State.SWITCH_TO_LLAMA, end_reason)
                if not committed:
                    self._record_switch("to_llama", t0, False, notes + [str(exc)])
                return False, str(exc)
            finally:
                self._end_lifecycle(owner, committed, end_reason or "switch_to_llama 未完成")

    async def _start_llama(
        self,
        recipe_name: str | None = None,
        expected_route: ModelRoute | None = None,
        *,
        owner: LifecycleOwner | None = None,
    ) -> tuple[bool, str]:
        """stage：只形成私有候选；direct root 在最后同步提交。"""
        own_root = owner is None
        if own_root:
            owner, created = self._begin_lifecycle_root("start_llama")
            if not created:
                return False, "已有 root，拒绝无 owner 的直接启动"
        ok = False
        reason = ""
        try:
            if not self._stage_owned(owner):
                return False, "root 已撤销或不属于当前 owner"
            name = (recipe_name or self.lease.requested_recipe
                    or self.lease.active_recipe or self.cfg.default_recipe)
            try:
                rec = self.recipes.load(name)
            except Exception as exc:  # noqa: BLE001
                reason = f"配方 {name!r} 不可用: {exc}"
                return False, reason
            enforce_alias = expected_route is not None
            route = expected_route or self._route_for_recipe(name)

            stop_ok, msg = await self.docker.stop_and_remove(
                self.cfg.llama_container, grace_sec=10)
            if not self._stage_owned(owner):
                reason = "停止旧 llama 后 root 已撤销"
                return False, reason
            if not stop_ok:
                reason = f"停止旧 llama 失败: {msg}"
                return False, reason

            argv = build_docker_args(
                rec, self.cfg.managed_label,
                debug_port=0,
                container_name_override=self.cfg.llama_container,
            )
            run_ok, msg = await self.docker.run(argv)
            if not self._stage_owned(owner):
                reason = "run 后 root 已撤销"
                return False, reason
            if not run_ok:
                reason = msg
                return False, reason

            assert self.client is not None
            healthy, hmsg = await self.llama.wait_healthy(
                self.client, timeout_sec=self.cfg.llama_load_timeout_sec,
                poll_sec=2.0)
            if not self._stage_owned(owner):
                reason = "wait_healthy 后 root 已撤销"
                return False, reason
            if not healthy:
                tail = await self.docker.logs_tail(
                    self.cfg.llama_container, 40)
                reason = f"{hmsg}；容器日志尾部: {tail[-600:]}"
                return False, reason

            st = await self.llama.status(
                self.client,
                busy_probe=rec.busy_probe,
                container_running=True,
            )
            if not self._stage_owned(owner):
                reason = "status 后 root 已撤销"
                return False, reason
            if not st.reachable or not st.healthy:
                reason = f"模型 {name!r} 未健康: {st.error or 'health not ok'}"
                return False, reason
            expected_alias = route.upstream_model
            if enforce_alias and (not st.alias or st.alias != expected_alias):
                reason = (
                    f"模型身份不符: 模型 {route.name!r} 期望上游 alias "
                    f"{expected_alias!r}，实际 {st.alias!r}；拒绝把旧模型当新模型")
                return False, reason

            state = self._owner_state(owner)
            if state is None:
                reason = "候选提交前 root 已失效"
                return False, reason
            state.candidate = StageCandidate(
                recipe=name,
                status=st,
                alias=st.alias or "",
                actual_recipe=name,
                alias_consistent=True,
                docker_known=True,
                running=True,
                set_active=True,
                clear_requested=True,
            )
            if own_root:
                if not self._commit_lifecycle_success(
                        owner, None, None, "", 0.0, []):
                    reason = "direct root 最终提交失败"
                    return False, reason
            ok = True
            return True, f"llama 已按配方 {name!r} 就绪"
        except asyncio.CancelledError:
            reason = "模型启动被取消"
            raise
        finally:
            if own_root:
                self._end_lifecycle(
                    owner, ok, reason or "start_llama 未完成")
            elif not ok:
                state = self._owner_state(owner)
                if state is not None:
                    state.candidate = None

    async def _start_llama_bounded(
        self,
        recipe_name: str | None = None,
        expected_route: ModelRoute | None = None,
        *,
        owner: LifecycleOwner | None = None,
    ) -> tuple[bool, str]:
        """bounded stage：一次 child cancel，真实 drain 后才释放 root。"""
        own_root = owner is None
        if own_root:
            owner, created = self._begin_lifecycle_root("start_llama_bounded")
            if not created:
                return False, "已有 root，拒绝无 owner 的有界启动"
        ok = False
        reason = ""
        child: asyncio.Task | None = None
        ended = False
        try:
            if not self._stage_owned(owner):
                return False, "root 已撤销或不属于当前 owner"
            child = asyncio.create_task(
                self._start_llama(
                    recipe_name, expected_route=expected_route, owner=owner))
            state = self._owner_state(owner)
            if state is None:
                child.cancel()
                await self._drain_child(child)
                reason = "child 创建后 root 已失效"
                if own_root:
                    self._end_lifecycle(owner, False, reason)
                    ended = True
                return False, reason
            state.child = child
            done, pending = await asyncio.wait(
                {child}, timeout=max(0.0, float(self.cfg.switch_timeout_sec)))
            if pending:
                reason = (f"模型切换超过 {self.cfg.switch_timeout_sec}s 未完成")
                self._revoke_lifecycle(owner, reason)
                child.cancel()
                interrupted = await self._drain_child(child)
                state = self._owner_state(owner)
                if state is not None:
                    state.child = None
                if own_root:
                    self._end_lifecycle(owner, False, reason)
                    ended = True
                if interrupted:
                    raise asyncio.CancelledError()
                return False, reason
            try:
                result = child.result()
            except asyncio.CancelledError:
                reason = "模型切换子任务被取消"
                self._revoke_lifecycle(owner, reason)
                if own_root:
                    self._end_lifecycle(owner, False, reason)
                    ended = True
                raise
            except BaseException:
                if own_root:
                    self._end_lifecycle(owner, False, reason or "child 异常")
                    ended = True
                raise
            state = self._owner_state(owner)
            if state is not None:
                state.child = None
            ok, reason = bool(result[0]), result[1]
            if not ok:
                if own_root:
                    self._end_lifecycle(owner, False, reason)
                    ended = True
                return False, reason
            if not self._stage_owned(owner):
                reason = "bounded 成功后 root 已撤销"
                self._revoke_lifecycle(owner, reason)
                if own_root:
                    self._end_lifecycle(owner, False, reason)
                    ended = True
                return False, reason
            if own_root:
                if not self._commit_lifecycle_success(
                        owner, None, None, "", 0.0, []):
                    reason = "bounded root 最终提交失败"
                    self._revoke_lifecycle(owner, reason)
                    self._end_lifecycle(owner, False, reason)
                    ended = True
                    return False, reason
                self._end_lifecycle(owner, True, reason)
                ended = True
            return True, reason
        except asyncio.CancelledError:
            reason = reason or "模型切换被取消"
            self._revoke_lifecycle(owner, reason)
            if child is not None and not child.done():
                child.cancel()
            if child is not None:
                await self._drain_child(child)
            state = self._owner_state(owner)
            if state is not None:
                state.child = None
            if own_root and not ended:
                self._end_lifecycle(owner, False, reason)
                ended = True
            raise
        finally:
            if own_root and not ended:
                self._end_lifecycle(owner, False, reason or "bounded 未完成")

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

    async def _recover_dead_llama(self) -> None:
        """死引擎自动恢复：容器仍在运行但引擎子进程已退出 → 重启容器。

        不迁租约状态（重启后仍是 LLAMA_HOME / 同一 active_recipe），失败也只记日志，
        冷却期后重试；不在 Comfy 持卡阶段运行（调用方限定 LLAMA_HOME）。
        """
        if self.docker is None:
            return
        async with self._switch_lock:
            if self.lease.state is not State.LLAMA_HOME or self.has_active_pins:
                return
            await self._refresh_for_action()
            if self.lease.state is not State.LLAMA_HOME or self.has_active_pins:
                return
            if not self._llama_engine_dead():
                self._llama_dead_since = None
                return
            self.lease.log("llama_dead", "自动 docker restart llama-internal 恢复死引擎")
            ok, msg = await self.docker.restart(self.cfg.llama_container, grace_sec=10)
            self.lease.log(
                "llama_dead",
                f"重启 {self.cfg.llama_container}: {'成功' if ok else '失败'}: {msg}")
            self._llama_dead_since = None
            self._llama_dead_cooldown_until = (
                time.monotonic() + LLAMA_DEAD_RECOVER_COOLDOWN_SEC)

    # ---------------- 后台主循环 ----------------

    async def tick(self) -> None:
        """一次调度决策。由后台循环periodic调用，也可在测试里手工调。"""
        await self.refresh()
        st = self.lease.state
        comfy = self.probe.comfy
        llama = self.probe.llama

        if self.lease.is_switching:
            if self.lease.switch_elapsed() > self.cfg.switch_timeout_sec:
                owner = self._lifecycle_owner
                self._revoke_lifecycle(owner, "watchdog switch timeout")
                self.lease.log("warn",
                               f"切换超时 {round(self.lease.switch_elapsed())}s，"
                               f"进入 FAULT 等人工介入")
                self.lease.transition(State.FAULT, "切换超时")
            return

        if st is State.FAULT:
            return   # 需要人工或显式恢复动作

        if st is not State.LLAMA_HOME:
            self._llama_dead_since = None

        if st is State.LLAMA_HOME:
            # 手动 Activate 在忙时只登记 requested；空闲后由 tick 落地，不能
            # 让“下次使用”永远躺在字段里。
            requested = self.lease.requested_recipe
            if requested and not self.has_active_pins:
                if (requested == self.lease.active_recipe
                        and self.probe.llama_container_running):
                    self.lease.requested_recipe = ""
                elif self.docker is not None and (
                        not self.probe.llama_container_running
                        or (self.probe.llama and self.probe.llama.idle_and_known)):
                    await self.activate_recipe(requested, "排队中的手动 Activate")
                    return
            # llama 容器不在（首次启动或被外部干掉）→ 拉起；有 pin 时让
            # 在途请求自己按目标模型拉起，tick 不能抢先启动默认模型。
            if (not self.probe.llama_container_running and self.cfg.autostart_llama
                    and not self.has_active_pins):
                await self._autostart()
                return
            # 容器在跑但引擎子进程已死（OOM/kill）：wrapper 不退，/props 503，
            # 光靠“容器运行中”会让请求路径永远报“正在推理”而拒绝拆模型。
            # 连续确认后自行重启容器；加载中的 loading=true 不会命中。
            if self._llama_engine_dead():
                now = time.monotonic()
                if self._llama_dead_since is None:
                    self._llama_dead_since = now
                    self.lease.log(
                        "llama_dead",
                        "检测到引擎子进程已退出但容器仍在运行"
                        "（loaded=false, loading=false, /props 503）")
                elif (now - self._llama_dead_since >= LLAMA_DEAD_RECOVER_SEC
                      and now >= self._llama_dead_cooldown_until
                      and not self.has_active_pins):
                    await self._recover_dead_llama()
                    return
            elif self._llama_dead_since is not None:
                self._llama_dead_since = None
            # Comfy 有活且 llama 忙闲已知且空闲 → 借卡；有 LLM pin 不拆模型。
            if (comfy and comfy.busy and llama and llama.idle_and_known
                    and not self.has_active_pins):
                await self.switch_to_comfy(
                    f"comfy 有任务 running={comfy.running} pending={comfy.pending}")
            return

        if st is State.COMFY_BUSY:
            if self._comfy_reservations > 0:
                return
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
        if self.docker is None or not self.registry.ok:
            return
        async with self._switch_lock:
            if self.lease.state is not State.LLAMA_HOME:
                return
            if self.probe.llama_container_running:
                return
            await self._refresh_for_action()
            if self.lease.state is not State.LLAMA_HOME or self.probe.llama_container_running:
                return
            if self.has_active_pins:
                self.lease.log("autostart", "有 LLM pin，跳过自动启动")
                return
            ok, why = self._destructive_switch_guard(require_comfy_idle=True)
            if not ok:
                self.lease.log("autostart", f"拒绝自动启动: {why}")
                return
            name = self.startup_recipe()
            route = self.registry.route_for_recipe(name)
            self.lease.log("autostart", f"llama 容器不在，按启动默认配方 {name} 拉起")
            owner, created = self._begin_lifecycle_root("autostart")
            if not created:
                self.lease.log("autostart", "已有 root，拒绝开始第二个自动启动")
                return
            committed = False
            failed_recorded = False
            t0 = time.monotonic()
            notes: list[str] = []
            end_reason = ""
            try:
                self._switch_target = name
                self.lease.transition(
                    State.SWITCHING_MODEL, f"自动拉起 llama: {name}")
                ok, msg = await self._start_llama_bounded(
                    name, expected_route=route, owner=owner)
                notes.append(msg)
                if not ok:
                    end_reason = msg
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, msg)
                    self._record_switch("autostart", t0, False, notes)
                    failed_recorded = True
                    return
                if not self._stage_owned(owner):
                    end_reason = "bounded 成功后 root 已撤销"
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                    self._record_switch("autostart", t0, False, notes + [end_reason])
                    failed_recorded = True
                    return
                committed = self._commit_lifecycle_success(
                    owner, State.SWITCHING_MODEL, State.LLAMA_HOME,
                    "autostart", t0, notes)
                if not committed:
                    end_reason = "自动启动最终提交失败"
                    self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                    self._record_switch("autostart", t0, False, notes + [end_reason])
                    failed_recorded = True
                    return
                # 自动拉起没有 route 侧 pin，candidate.set_active 往往是 False；
                # 不显式回填就会 active_recipe='' + 容器在跑 → 身份不一致 → FAULT。
                if self.lease.active_recipe != name:
                    self.lease.active_recipe = name
                    self.lease.log("autostart", f"active_recipe 回填为 {name}")
                end_reason = "自动拉起 llama 已就绪"
            except asyncio.CancelledError:
                end_reason = "自动拉起 llama 被取消"
                self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                if not failed_recorded and not committed:
                    self._record_switch("autostart", t0, False, notes + [end_reason])
                    failed_recorded = True
                raise
            except Exception as exc:  # noqa: BLE001
                end_reason = f"自动拉起 llama 异常: {type(exc).__name__}: {exc}"
                self._fail_lifecycle(owner, State.SWITCHING_MODEL, end_reason)
                if not failed_recorded and not committed:
                    self._record_switch("autostart", t0, False, notes + [end_reason])
                    failed_recorded = True
            finally:
                self._end_lifecycle(
                    owner, committed, end_reason or "autostart 未完成")
                self._switch_target = ""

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
