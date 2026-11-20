"""llama 配方：把用户粘贴的完整 `docker run ...` 命令解析成可执行规格。

解析规则（用户指定，见 ../AGENTS.md）：
- `-p/--publish` 忽略：llama 故意不对外发布端口，保证 gate 是唯一入口。
  例外 `LLAMA_DEBUG_PORT` 配置项可让 gate 额外映射一个 loopback 调试口。
- `--name/--network/--gpus` 读取，缺省为 llama-internal / 配置网络 / all。
- `-v` 挂载与 `-e` 环境变量原样保留。
- `--restart` **强制剥掉**：否则 gate 挂掉后 Docker 会自动重启 llama，权重永久驻留。
- 镜像名之后的所有参数原样传给引擎，不改写不校验（保护用户的调参自由度）。

保存前必须 parse 成功，坏配方不落盘 —— 避免下次切换时才炸。
"""
from __future__ import annotations

import json
import os
import re
import shlex
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any

# 需要吃掉一个值的 docker run 选项（用于正确跳过，避免把选项值误判成镜像名）
_VALUE_OPTS = {
    "--name", "--network", "--net", "--gpus", "--entrypoint", "--restart",
    "-v", "--volume", "-e", "--env", "-p", "--publish", "--label", "-l",
    "--user", "-u", "--workdir", "-w", "--memory", "-m_docker", "--cpus",
    "--shm-size", "--ulimit", "--device", "--add-host", "--dns", "--ipc",
    "--pid", "--security-opt", "--cap-add", "--cap-drop", "--log-driver",
    "--log-opt", "--health-cmd", "--env-file", "--mount", "--tmpfs",
    "--hostname", "-h", "--runtime", "--pull", "--platform",
}
# 布尔开关（不吃值）
_FLAG_OPTS = {"-d", "--detach", "-i", "--interactive", "-t", "--tty", "--rm", "--init", "--privileged"}

_IMAGE_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*(:[\w.-]+)?(@sha256:[a-f0-9]{64})?$", re.I)


class RecipeError(ValueError):
    """配方非法。消息直接展示给用户，要说清哪里错了。"""


@dataclass
class Recipe:
    name: str
    raw_command: str
    image: str = ""
    container_name: str = "llama-internal"
    network: str = ""
    gpus: str = "all"
    entrypoint: str | None = None
    volumes: list[str] = field(default_factory=list)
    env: list[str] = field(default_factory=list)
    security_opt: list[str] = field(default_factory=list)
    extra_docker_args: list[str] = field(default_factory=list)
    engine_args: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)

    # 引擎探测（为 vLLM/SGLang 预留；缺省按 llama.cpp）
    health_path: str = "/health"
    busy_probe: str = "llamacpp_slots"
    supports_sleep: bool = False
    alias: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Recipe":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def parse_recipe(name: str, command: str, default_network: str = "") -> Recipe:
    """解析 docker run 命令。任何歧义都抛 RecipeError，不猜。"""
    if not name or not name.strip():
        raise RecipeError("配方名不能为空")
    name = name.strip()
    if not re.fullmatch(r"[\w.-]{1,64}", name):
        raise RecipeError(f"配方名 {name!r} 非法：只允许字母数字下划线点横线，最长 64")

    if not command or not command.strip():
        raise RecipeError("命令不能为空")

    # 去掉行尾续行符再分词
    cleaned = re.sub(r"\\\s*\n", " ", command.strip())
    try:
        tokens = shlex.split(cleaned)
    except ValueError as exc:
        raise RecipeError(f"命令无法分词（引号不配对？）: {exc}") from exc

    if not tokens:
        raise RecipeError("命令为空")

    # 跳过 docker [run|create]。必须显式是 docker run/create，
    # 否则 `podman start foo` 之类会被当成"镜像 foo + 参数"静默存下来。
    idx = 0
    if tokens[idx] == "docker":
        idx += 1
        while idx < len(tokens) and tokens[idx].startswith("-"):
            idx += 1  # docker 全局选项，如 -H
        if idx >= len(tokens) or tokens[idx] not in ("run", "create"):
            raise RecipeError("只支持 `docker run` / `docker create` 命令")
        idx += 1
    elif tokens[idx] in ("run", "create"):
        idx += 1
    else:
        raise RecipeError(
            f"命令必须以 `docker run` 开头（或直接以 `run` 开头），收到 {tokens[idx]!r}。"
            "gate 只支持 docker run/create 形式的配方")

    rec = Recipe(name=name, raw_command=command.strip(), network=default_network)
    image_idx = -1

    while idx < len(tokens):
        tok = tokens[idx]

        if not tok.startswith("-"):
            # 第一个非选项 token 就是镜像名
            image_idx = idx
            break

        # 支持 --opt=value 形式
        if "=" in tok and tok.startswith("--"):
            opt, _, inline_val = tok.partition("=")
            has_inline = True
        else:
            opt, inline_val, has_inline = tok, "", False

        def take_value() -> str:
            nonlocal idx
            if has_inline:
                return inline_val
            if idx + 1 >= len(tokens):
                raise RecipeError(f"选项 {opt} 缺少值")
            idx += 1
            return tokens[idx]

        if opt in ("--name",):
            rec.container_name = take_value()
        elif opt in ("--network", "--net"):
            rec.network = take_value()
        elif opt == "--gpus":
            rec.gpus = take_value()
        elif opt == "--entrypoint":
            rec.entrypoint = take_value()
        elif opt in ("-v", "--volume"):
            rec.volumes.append(take_value())
        elif opt in ("-e", "--env"):
            rec.env.append(take_value())
        elif opt == "--security-opt":
            rec.security_opt.append(take_value())
        elif opt == "--restart":
            # 强制剥掉：见模块 docstring
            rec.dropped.append(f"--restart {take_value()}（gate 接管生命周期，避免权重永久驻留）")
        elif opt in ("-p", "--publish"):
            rec.dropped.append(f"-p {take_value()}（gate 是唯一入口，不对外发布）")
        elif opt in _FLAG_OPTS:
            pass  # -d/--rm 等由 gate 自己决定
        elif opt in _VALUE_OPTS:
            rec.extra_docker_args.extend([opt, take_value()])
        else:
            # 未知选项：保守当作布尔开关保留，不吞掉后面的值
            rec.extra_docker_args.append(tok)
        idx += 1

    if image_idx < 0:
        raise RecipeError(
            "找不到镜像名：命令里所有 token 都被当成了选项。"
            "检查是否漏了镜像，或某个选项拼错导致解析错位")

    rec.image = tokens[image_idx]
    if not _IMAGE_RE.match(rec.image):
        raise RecipeError(
            f"镜像名 {rec.image!r} 看起来不合法。"
            "若它其实是某个选项的值，说明该选项未被识别，请检查拼写")

    rec.engine_args = tokens[image_idx + 1:]

    # 从引擎参数里提取 alias / sleep 支持（只读不改写）
    for i, a in enumerate(rec.engine_args):
        if a == "--alias" and i + 1 < len(rec.engine_args):
            rec.alias = rec.engine_args[i + 1]
        elif a.startswith("--alias="):
            rec.alias = a.split("=", 1)[1]
        elif a == "--sleep-idle-seconds" or a.startswith("--sleep-idle-seconds="):
            rec.supports_sleep = True

    if not rec.alias:
        rec.alias = name

    # 保存前就拒绝重复冲突身份；不是只在受保护编辑 API 里补一条。
    _identity_values(rec)
    return rec


_MODEL_OPTS = ("-m", "--model")
_MODEL_ID_OPTS = ("--model-id",)
_ALIAS_OPTS = ("--alias",)
_ENGINE_OPTS = ("--engine",)
_CONFIG_OPTS = ("--config",)
_SLEEP_OPT = "--sleep-idle-seconds"


class RecipeIdentityError(RecipeError):
    """受保护配方的有效身份被原地修改。"""


def _option_values(args: list[str], names: tuple[str, ...],
                   label: str) -> list[str]:
    """收集同一选项的显式值；缺失值当场拒绝。"""
    values: list[str] = []
    i = 0
    while i < len(args):
        arg = args[i]
        matched: str | None = None
        inline: str | None = None
        for name in names:
            if arg == name:
                matched = name
                break
            if arg.startswith(name + "="):
                matched = name
                inline = arg.split("=", 1)[1]
                break
        if matched is None:
            i += 1
            continue
        if inline is None:
            if i + 1 >= len(args):
                raise RecipeError(f"身份选项 {matched} 缺少值")
            inline = args[i + 1]
            i += 2
        else:
            i += 1
        if inline == "":
            raise RecipeError(f"身份选项 {matched} 的值为空")
        values.append(inline)
    return values


def _has_option(args: list[str], names: tuple[str, ...]) -> bool:
    return any(arg == name or arg.startswith(name + "=")
               for arg in args for name in names)


def _single_identity_values(args: list[str], names: tuple[str, ...],
                            label: str) -> tuple[str, ...]:
    """同值重复允许；不同值不能靠“取最后一个”掩盖歧义。"""
    values = _option_values(args, names, label)
    if len(set(values)) > 1:
        raise RecipeError(
            f"重复且冲突的{label}参数: {values!r}；"
            "不允许用后出现的值覆盖前一个身份")
    return tuple(sorted(set(values)))


def _engine_identity(rec: "Recipe") -> dict[str, tuple[str, ...]]:
    """只识别实际支持的 llama / NInfer / Strata 三种入口形态。

    - llama: -m/--model 模型 flag；
    - NInfer: 引擎首位 .ninfer artifact，配套 --model-id；
    - Strata: 引擎首位启动脚本，--engine strata，--config 引用。

    不做“所有非选项后缀”的泛化猜测，也不把未知引擎的 --config 扩成新语义。
    """
    args = rec.engine_args
    engine_values = _single_identity_values(args, _ENGINE_OPTS, "engine")
    is_strata = any(value.strip().lower() == "strata"
                    for value in engine_values)
    configs: tuple[str, ...] = ()
    script = ""
    if is_strata:
        # 正式 Strata 形态的首位就是启动脚本；不是任意后置 positional。
        if args and not args[0].startswith("-"):
            script = args[0]
        configs = _single_identity_values(args, _CONFIG_OPTS, "config")
    return {
        "strata_script": (script,) if script else (),
        "strata_engines": engine_values if is_strata else (),
        "strata_configs": configs,
    }


def _identity_values(rec: "Recipe") -> dict[str, tuple[str, ...]]:
    """结构化有效身份；重复但相同的值允许，冲突值直接拒绝。"""
    model_flags = _option_values(rec.engine_args, _MODEL_OPTS, "model")
    first = (rec.engine_args[0]
             if rec.engine_args and not rec.engine_args[0].startswith("-")
             else "")
    engine = _engine_identity(rec)

    # NInfer 的实际形式是“首位 .ninfer artifact + --model-id”。只认首位，
    # 不再把所有非选项的 .ninfer 都当模型。
    positional: list[str] = []
    if (not engine["strata_engines"] and not model_flags
            and first.lower().endswith(".ninfer")):
        positional.append(first)

    model_sources = model_flags + positional
    model_ids = _single_identity_values(
        rec.engine_args, _MODEL_ID_OPTS, "model-id")
    aliases = _single_identity_values(
        rec.engine_args, _ALIAS_OPTS, "alias")
    if len(set(model_sources)) > 1:
        raise RecipeError(
            f"重复且冲突的模型权重参数: {model_sources!r}；"
            "不允许用后出现的值覆盖前一个身份")

    mounts: list[str] = list(rec.volumes)
    args = list(rec.extra_docker_args)
    i = 0
    while i < len(args):
        if args[i] in ("--mount", "--volume", "-v") and i + 1 < len(args):
            mounts.append(args[i + 1])
            i += 2
        else:
            i += 1
    return {
        "models": tuple(sorted(set(model_sources))),
        "model_ids": model_ids,
        "aliases": aliases,
        "mounts": tuple(sorted(set(mounts))),
        **engine,
    }


def effective_identity(rec: "Recipe") -> tuple:
    """受保护配方不可原地变化的有效身份（不包含可调性能参数）。"""
    vals = _identity_values(rec)
    return (rec.image, rec.entrypoint or "", rec.container_name,
            vals["models"], vals["model_ids"], vals["aliases"], vals["mounts"],
            vals["strata_script"], vals["strata_engines"], vals["strata_configs"])


def merge_previous_metadata(rec: "Recipe", previous: "Recipe") -> "Recipe":
    """把命令外元数据合并到新解析结果；显式 alias 不被旧值覆盖。"""
    rec.health_path = previous.health_path
    rec.busy_probe = previous.busy_probe
    if not _has_option(rec.engine_args, _ALIAS_OPTS):
        rec.alias = previous.alias
    # 显式 sleep 选项属于命令派生能力；未出现时保留已选元数据。
    if not _has_option(rec.engine_args, (_SLEEP_OPT,)):
        rec.supports_sleep = previous.supports_sleep
    return rec


def build_docker_args(
    rec: Recipe,
    managed_label: str,
    debug_port: int = 0,
    container_name_override: str = "",
) -> list[str]:
    """生成实际执行的 docker run 参数列表（不经 shell，避免注入）。"""
    args = ["docker", "run", "-d"]
    args += ["--name", container_name_override or rec.container_name]
    # 明确关闭重启策略：gate 独占生命周期管理
    args += ["--restart", "no"]
    args += ["--label", managed_label]
    args += ["--label", f"gpu-gate.recipe={rec.name}"]
    if rec.network:
        args += ["--network", rec.network]
    if rec.gpus:
        args += ["--gpus", rec.gpus]
    for v in rec.volumes:
        args += ["-v", v]
    for e in rec.env:
        args += ["-e", e]
    for s in rec.security_opt:
        args += ["--security-opt", s]
    if debug_port:
        # 只绑 loopback：外网进不来，SSH 到机器上可直连调试
        args += ["-p", f"127.0.0.1:{debug_port}:8080"]
    args += rec.extra_docker_args
    if rec.entrypoint:
        args += ["--entrypoint", rec.entrypoint]
    args.append(rec.image)
    args += rec.engine_args
    return args


class RecipeStore:
    """配方持久化。保存前必 parse，坏配方不落盘。"""

    def __init__(self, directory: str, default_network: str = "") -> None:
        self.dir = directory
        self.default_network = default_network
        os.makedirs(self.dir, exist_ok=True)

    def _path(self, name: str) -> str:
        if not re.fullmatch(r"[\w.-]{1,64}", name):
            raise RecipeError(f"配方名 {name!r} 非法")
        return os.path.join(self.dir, f"{name}.json")

    def list_names(self) -> list[str]:
        return sorted(
            f[:-5] for f in os.listdir(self.dir)
            if f.endswith(".json") and not f.startswith(".")
        )

    def load(self, name: str) -> Recipe:
        path = self._path(name)
        if not os.path.exists(path):
            raise RecipeError(f"配方 {name!r} 不存在")
        with open(path, encoding="utf-8") as fh:
            return Recipe.from_json(json.load(fh))

    def load_all(self) -> dict[str, Recipe]:
        out: dict[str, Recipe] = {}
        for n in self.list_names():
            try:
                out[n] = self.load(n)
            except Exception:  # noqa: BLE001  坏文件不阻塞其余配方
                continue
        return out

    def save(self, name: str, command: str,
             previous: Recipe | None = None,
             protected: bool = False) -> Recipe:
        """唯一的保存事务：解析一次 → 身份校验 → 合并元数据 → 原子替换。"""
        rec = parse_recipe(name, command, self.default_network)  # 先校验
        if previous is not None:
            if protected and effective_identity(rec) != effective_identity(previous):
                raise RecipeIdentityError(
                    f"配方 {name!r} 正在使用或被模型注册表引用，"
                    "不能原地修改 alias/镜像/entrypoint/容器名/"
                    "模型权重（-m/--model、NInfer 位置 .ninfer、"
                    "Strata 启动脚本/engine/--config、--model-id）/mount 源；"
                    "请新建配方后再切换")
            rec = merge_previous_metadata(rec, previous)
        path = self._path(name)
        tmp = f"{path}.{uuid.uuid4().hex}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rec.to_json(), fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)  # 原子替换，避免半截文件
        return rec

    def delete(self, name: str, protected: set[str]) -> None:
        if name in protected:
            raise RecipeError(
                f"配方 {name!r} 正在使用（当前激活或已请求下次使用），不允许删除")
        path = self._path(name)
        if not os.path.exists(path):
            raise RecipeError(f"配方 {name!r} 不存在")
        os.remove(path)
