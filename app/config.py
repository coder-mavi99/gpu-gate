"""gpu-gate 配置：全部来自环境变量，带类型转换与合法性校验。

设计约束（来自实测，改动前先读 ../AGENTS.md）：
- COMFY_UNLOAD_WINDOW_SEC 必须 >= 15：ComfyUI 的 gc.collect() 被 10 秒门控，
  窗口太短会稳定误判卸载失败并误重启容器。
- 显存判据用相对下降量，不用绝对阈值：llama 稳态就接近拉满（故意 RAM 溢出）。
"""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field

# ComfyUI 的 gc.collect() + soft_empty_cache() 被 gc_collect_interval=10.0 门控，
# 所以 /free 返回 200 后显存最坏 10 秒才掉。留 5 秒余量。
MIN_UNLOAD_WINDOW_SEC = 15

# 人设 token 的落盘位置：容器内 /data 是 gate 的持久卷（宿主 /data/gpu-gate）。
PERSONA_TOKEN_PATH = "/data/persona_token.txt"


def _str(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


def _csv(name: str, default: str) -> tuple[str, ...]:
    """逗号分隔的字符串列表；空串表示空列表（用于关闭某个行为）。"""
    raw = os.environ.get(name, default)
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _int(name: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        val = default
    else:
        try:
            val = int(raw.strip())
        except ValueError as exc:
            raise ValueError(f"{name} 必须是整数，收到 {raw!r}") from exc
    if lo is not None and val < lo:
        raise ValueError(f"{name}={val} 低于允许下限 {lo}")
    if hi is not None and val > hi:
        raise ValueError(f"{name}={val} 高于允许上限 {hi}")
    return val


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _token_from_file_or_env(env_name: str, file_env: str) -> str:
    """token 优先从文件读（不进进程环境、不进 docker inspect）。"""
    path = os.environ.get(file_env, "").strip()
    if path:
        try:
            with open(path, encoding="utf-8") as fh:
                return fh.read().strip()
        except OSError as exc:
            raise ValueError(f"{file_env}={path} 读取失败: {exc}") from exc
    return os.environ.get(env_name, "").strip()


def _optional_file(path: str) -> str:
    """可选的 token 文件：不存在/读不了就当没配（不抛错）。"""
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.readline().strip()
    except OSError:
        return ""


@dataclass(frozen=True)
class Config:
    # ---- 上游 ----
    comfy_upstream: str = field(default_factory=lambda: _str("COMFY_UPSTREAM", "http://127.0.0.1:8188"))
    llama_upstream: str = field(default_factory=lambda: _str("LLAMA_UPSTREAM", "http://llama-internal:8080"))

    # ComfyUI admin JWT：gate 后台管理调用用（/free /queue /system_stats）。
    # 绝不能用它代打 /prompt —— 会污染插件的进程级 user fallback 导致任务串号。
    comfy_admin_token: str = field(default_factory=lambda: _token_from_file_or_env(
        "COMFY_ADMIN_TOKEN", "COMFY_ADMIN_TOKEN_FILE"))

    # ---- 容器 ----
    llama_container: str = field(default_factory=lambda: _str("LLAMA_CONTAINER", "llama-internal"))
    comfy_container: str = field(default_factory=lambda: _str("COMFY_CONTAINER", "comfyui"))
    docker_network: str = field(default_factory=lambda: _str("DOCKER_NETWORK", "gpu-net"))
    managed_label: str = field(default_factory=lambda: _str("MANAGED_LABEL", "gpu-gate.managed=1"))

    # ---- 监听 ----
    bind_host: str = field(default_factory=lambda: _str("BIND_HOST", "0.0.0.0"))
    llama_port: int = field(default_factory=lambda: _int("LLAMA_PORT", 18080, 1, 65535))
    comfy_port: int = field(default_factory=lambda: _int("COMFY_PORT", 18188, 1, 65535))
    status_port: int = field(default_factory=lambda: _int("STATUS_PORT", 18180, 1, 65535))

    # ---- 调度时序 ----
    comfy_grace_sec: int = field(default_factory=lambda: _int("COMFY_GRACE_SEC", 1800, 0))
    # 兼容旧配置名：若只设了 LLM_WAIT_TIMEOUT_SEC，用它作为 busy 场景的值。
    llm_wait_timeout_sec: int = field(default_factory=lambda: _int("LLM_WAIT_TIMEOUT_SEC", 45, 1))
    # 「切换动作本身」的超时：停容器 → 等显存 → 拉起 → 等 health。
    # 超过即判定切换卡死，进 FAULT。不包含等待对方让卡的时间。
    switch_timeout_sec: int = field(default_factory=lambda: _int("SWITCH_TIMEOUT_SEC", 180, 10))
    # 「等对方让卡」的耐心：Comfy 提交任务时等 llama 结束当前推理的上限。
    # 与 switch_timeout_sec 分开，因为长回答可能跑几分钟，而切换动作本身只需十几秒。
    comfy_acquire_timeout_sec: int = field(
        default_factory=lambda: _int("COMFY_ACQUIRE_TIMEOUT_SEC", 600, 10))
    # LLM 等卡上限（Comfy 真在跑任务时）：等多久都没用（400s 图 / 30min 视频），
    # 短超时 → 立刻 503 让客户端 fallback 云端。
    # 未显式设置时沿用旧的 LLM_WAIT_TIMEOUT_SEC，避免升级后行为突变。
    llm_wait_busy_sec: int = field(default_factory=lambda: _int(
        "LLM_WAIT_BUSY_SEC", _int("LLM_WAIT_TIMEOUT_SEC", 20, 1), 1))
    # LLM 等卡上限（Comfy 处于宽限期空转时）：还卡只需 45-120s（含 27B 冷加载 30-90s），
    # 等一下就有本地模型，比走云端划算 → 长超时。
    llm_wait_grace_sec: int = field(default_factory=lambda: _int("LLM_WAIT_GRACE_SEC", 120, 1))
    # LLM 单 slot 排队上限：前面有长 SSE 时后来的请求不能无限等。
    llm_queue_timeout_sec: int = field(
        default_factory=lambda: _int("LLM_QUEUE_TIMEOUT_SEC", 300, 1))
    # LLM 并行上限：目标模型已就绪时允许同时在途的请求数（对齐 Basalt 的 --max-running
    # 槽位数）。默认 4 = Basalt 四槽；设 LLM_MAX_INFLIGHT=1 可退回旧的严格串行行为。
    # 切换模型前仍会先排空在途请求。
    llm_max_inflight: int = field(
        default_factory=lambda: _int("LLM_MAX_INFLIGHT", 4, 1, 64))
    comfy_unload_window_sec: int = field(
        default_factory=lambda: _int("COMFY_UNLOAD_WINDOW_SEC", 20, MIN_UNLOAD_WINDOW_SEC))
    llama_load_timeout_sec: int = field(default_factory=lambda: _int("LLAMA_LOAD_TIMEOUT_SEC", 300, 30))
    free_debounce_sec: int = field(default_factory=lambda: _int("FREE_DEBOUNCE_SEC", 30, 0))
    poll_interval_sec: float = field(default_factory=lambda: _int("POLL_INTERVAL_MS", 1000, 100) / 1000.0)
    keepalive_interval_sec: int = field(default_factory=lambda: _int("KEEPALIVE_INTERVAL_SEC", 15, 1))

    # ---- 显存/内存判据（相对判据，见模块 docstring）----
    vram_free_mb: int = field(default_factory=lambda: _int("VRAM_FREE_MB", 1200, 0))
    vram_drop_ratio: float = field(default_factory=lambda: _int("VRAM_DROP_PERCENT", 60, 1, 100) / 100.0)
    ram_free_mb_for_comfy: int = field(default_factory=lambda: _int("RAM_FREE_MB_FOR_COMFY", 20480, 0))

    # ---- 行为开关 ----
    # 下游传了、但当前引擎不支持的参数：非空时先删再转发，空值（None/{}）原样放行。
    # 多槽引擎没有逐 slot 的 logit_bias 实现，非空值会被拒：
    #   "logit_bias: not supported beside other slots on this model"
    # 响应头 X-Gpu-Gate-Dropped 列出实际丢弃的参数；STRIP_PARAMS="" 可整体关闭。
    strip_params: tuple[str, ...] = field(default_factory=lambda: _csv("STRIP_PARAMS", "logit_bias"))
    allow_docker_restart: bool = field(default_factory=lambda: _bool("ALLOW_DOCKER_RESTART", True))
    default_recipe: str = field(default_factory=lambda: _str("DEFAULT_LLAMA_RECIPE", "qwen3.8-27b"))
    autostart_llama: bool = field(default_factory=lambda: _bool("AUTOSTART_LLAMA", True))
    stop_llama_on_shutdown: bool = field(default_factory=lambda: _bool("STOP_LLAMA_ON_SHUTDOWN", True))
    max_gate_queue: int = field(default_factory=lambda: _int("MAX_GATE_QUEUE", 8, 1))

    # ---- 状态页 ----
    # 默认随机 token：宁可你去日志里翻，也不要裸奔（gate 挂 docker.sock = 宿主 root 等价）。
    status_token: str = field(default_factory=lambda: _str("STATUS_TOKEN", "") or secrets.token_urlsafe(24))
    # 窄权限 token：只能读路由表 + 改人设（/api/models*），碰不到配方/GPU/容器。
    # 给外部编辑器（Gemini 之类）用。留空 = 只接受 status_token。
    # 来源优先级：PERSONA_TOKEN 环境变量 → PERSONA_TOKEN_FILE → /data/persona_token.txt。
    persona_token: str = field(default_factory=lambda: (
        _token_from_file_or_env("PERSONA_TOKEN", "PERSONA_TOKEN_FILE")
        or _optional_file(PERSONA_TOKEN_PATH)
    ))
    log_ring_size: int = field(default_factory=lambda: _int("LOG_RING_SIZE", 300, 10))

    # ---- 路径 ----
    recipes_dir: str = field(default_factory=lambda: _str("RECIPES_DIR", "/data/recipes"))
    # 模型路由注册表；留空时默认取 recipes_dir 的父目录/model_routes.json。
    model_routes_file: str = field(default_factory=lambda: _str("MODEL_ROUTES_FILE", ""))
    state_file: str = field(default_factory=lambda: _str("STATE_FILE", "/data/state.json"))

    def validate(self) -> list[str]:
        """返回配置警告（不致命但需要知道）。"""
        warns: list[str] = []
        if not self.comfy_admin_token:
            warns.append(
                "COMFY_ADMIN_TOKEN 未配置：ComfyUI 已开强制鉴权，"
                "/free /queue /system_stats 全部会 401，调度器将无法判断 Comfy 忙闲")
        if self.comfy_unload_window_sec < MIN_UNLOAD_WINDOW_SEC:
            warns.append(f"COMFY_UNLOAD_WINDOW_SEC 应 >= {MIN_UNLOAD_WINDOW_SEC}（ComfyUI gc 有 10 秒门控）")
        if self.llm_wait_grace_sec > 300:
            warns.append(
                f"LLM_WAIT_GRACE_SEC={self.llm_wait_grace_sec} 偏大："
                "客户端侧可能先判 stale，建议 <= 300 并确保 retry_count: 0")
        if self.llm_wait_busy_sec > 60:
            warns.append(
                f"LLM_WAIT_BUSY_SEC={self.llm_wait_busy_sec} 偏大："
                "Comfy 跑长任务时等待无意义，建议 <= 60 尽快 fallback 云端")
        if self.bind_host == "0.0.0.0" and not os.environ.get("STATUS_TOKEN"):
            warns.append(
                "状态页绑 0.0.0.0 且未显式设置 STATUS_TOKEN：已生成随机 token，"
                "请从启动日志获取；gate 持有 docker.sock，等价宿主 root")
        return warns


_cfg: Config | None = None


def get_config(reload: bool = False) -> Config:
    global _cfg
    if _cfg is None or reload:
        _cfg = Config()
    return _cfg
