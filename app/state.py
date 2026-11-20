"""GPU 租约状态机：显式状态 + 合法迁移表 + 单一写者，用于防竞态。

设计要点（用户第 1 条需求）：
- 所有状态变更必须走 transition()，非法迁移直接抛异常而不是静默修正。
- SWITCHING_* 是排他状态：切换途中任何新的切换请求只能排队，不能并发发起。
  这就是"切换过程做成显式状态机防竞态"的落点。
- 状态机本身不做 IO，可在单元测试里以假时钟全量验证。

状态语义：
  LLAMA_HOME        默认。llama 持卡（可能正在推理，也可能只是权重驻留）
  SWITCH_TO_COMFY   正在把卡从 llama 交给 comfy（停容器 → 等显存/内存释放）
  COMFY_BUSY        comfy 持卡且有任务在跑或待跑
  COMFY_GRACE       comfy 持卡但队列已空，宽限倒计时中（新任务可续租）
  SWITCH_TO_LLAMA   正在把卡还给 llama（/free → 等显存 → 拉起容器 → 等 health）
  FAULT             切换失败且已超出兜底手段，需要人工介入
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class State(str, Enum):
    LLAMA_HOME = "LLAMA_HOME"
    SWITCHING_MODEL = "SWITCHING_MODEL"
    SWITCH_TO_COMFY = "SWITCH_TO_COMFY"
    COMFY_BUSY = "COMFY_BUSY"
    COMFY_GRACE = "COMFY_GRACE"
    SWITCH_TO_LLAMA = "SWITCH_TO_LLAMA"
    FAULT = "FAULT"


# 合法迁移表：任何表外迁移都是 bug，直接抛异常暴露出来
_ALLOWED: dict[State, set[State]] = {
    State.LLAMA_HOME: {State.SWITCH_TO_COMFY, State.SWITCHING_MODEL, State.FAULT},
    State.SWITCHING_MODEL: {State.LLAMA_HOME, State.FAULT},
    State.SWITCH_TO_COMFY: {State.COMFY_BUSY, State.LLAMA_HOME, State.FAULT},
    State.COMFY_BUSY: {State.COMFY_GRACE, State.SWITCH_TO_LLAMA, State.FAULT},
    State.COMFY_GRACE: {State.COMFY_BUSY, State.SWITCH_TO_LLAMA, State.FAULT},
    State.SWITCH_TO_LLAMA: {State.LLAMA_HOME, State.COMFY_BUSY, State.FAULT},
    State.FAULT: {State.LLAMA_HOME, State.SWITCH_TO_COMFY, State.SWITCH_TO_LLAMA},
}

SWITCHING = {State.SWITCHING_MODEL, State.SWITCH_TO_COMFY, State.SWITCH_TO_LLAMA}
COMFY_OWNS = {State.COMFY_BUSY, State.COMFY_GRACE}


class IllegalTransition(RuntimeError):
    pass


@dataclass
class Event:
    ts: float
    kind: str
    detail: str
    state_from: str = ""
    state_to: str = ""


@dataclass
class Lease:
    """GPU 租约状态。单一写者（调度协程）修改，其它协程只读。"""

    state: State = State.LLAMA_HOME
    since: float = field(default_factory=time.monotonic)
    grace_deadline: float = 0.0

    active_recipe: str = ""
    requested_recipe: str = ""      # "下次 llama 用这个"（用户第 8 条 Activate 语义）
    llama_return_requested: bool = False   # 有 LLM 请求在等卡

    switch_started: float = 0.0
    switch_reason: str = ""
    fault_reason: str = ""

    last_comfy_activity: float = 0.0
    last_llm_activity: float = 0.0

    _clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    _events: list[Event] = field(default_factory=list, repr=False)
    _event_limit: int = field(default=300, repr=False)

    # ---------- 迁移 ----------

    def transition(self, to: State, reason: str = "") -> None:
        if to == self.state:
            return
        if to not in _ALLOWED[self.state]:
            raise IllegalTransition(
                f"非法状态迁移 {self.state.value} → {to.value}"
                f"（原因: {reason or 'n/a'}）。合法目标: "
                f"{sorted(s.value for s in _ALLOWED[self.state])}")
        frm = self.state
        self.state = to
        self.since = self._clock()

        if to in SWITCHING:
            self.switch_started = self.since
            self.switch_reason = reason
        else:
            self.switch_started = 0.0

        if to == State.COMFY_GRACE:
            self.grace_deadline = self.since + self._grace_sec
        elif to != State.COMFY_BUSY:
            self.grace_deadline = 0.0

        if to == State.FAULT:
            self.fault_reason = reason

        self.log("state", reason, frm.value, to.value)

    # grace 长度由外部注入（可配，不写死）
    _grace_sec: int = field(default=1800, repr=False)

    def set_grace_sec(self, sec: int) -> None:
        self._grace_sec = max(0, int(sec))

    # ---------- 查询 ----------

    @property
    def is_switching(self) -> bool:
        return self.state in SWITCHING

    @property
    def comfy_owns_gpu(self) -> bool:
        return self.state in COMFY_OWNS

    @property
    def llama_owns_gpu(self) -> bool:
        return self.state == State.LLAMA_HOME

    def grace_remaining(self) -> float:
        if self.state != State.COMFY_GRACE or not self.grace_deadline:
            return 0.0
        return max(0.0, self.grace_deadline - self._clock())

    def switch_elapsed(self) -> float:
        if not self.switch_started:
            return 0.0
        return self._clock() - self.switch_started

    def protected_recipes(self) -> set[str]:
        """不允许删除的配方（用户第 8 条：防误删导致起不来）。"""
        return {r for r in (self.active_recipe, self.requested_recipe) if r}

    # ---------- 日志环 ----------

    def log(self, kind: str, detail: str, frm: str = "", to: str = "") -> None:
        self._events.append(Event(self._clock(), kind, detail, frm, to))
        if len(self._events) > self._event_limit:
            del self._events[: len(self._events) - self._event_limit]

    def recent(self, n: int = 60) -> list[Event]:
        return self._events[-n:]

    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "since_sec": round(self._clock() - self.since, 1),
            "active_recipe": self.active_recipe,
            "requested_recipe": self.requested_recipe,
            "llama_return_requested": self.llama_return_requested,
            "grace_remaining_sec": round(self.grace_remaining(), 1),
            "switch_elapsed_sec": round(self.switch_elapsed(), 1),
            "switch_reason": self.switch_reason,
            "fault_reason": self.fault_reason,
            "is_switching": self.is_switching,
            "comfy_owns_gpu": self.comfy_owns_gpu,
        }
