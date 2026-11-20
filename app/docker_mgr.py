"""Docker 生命周期管理：用配方创建/停止 llama 容器，回收孤儿。

关键陷阱（见 ../AGENTS.md）：
- 用户配方带 `--restart unless-stopped`。若照抄，gate 挂掉后 Docker 会自动重启
  llama，权重永久驻留 → recipes.build_docker_args() 强制写 `--restart no`。
- gate 被 `docker kill` 时 shutdown 钩子来不及跑 → **启动时必须扫 label 回收孤儿**，
  不能只依赖优雅退出。
- 所有 docker 调用走 exec 形式（列表参数），不经 shell，避免命令注入。
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass


class DockerError(RuntimeError):
    pass


@dataclass
class ContainerInfo:
    name: str
    id: str = ""
    running: bool = False
    status: str = ""
    recipe: str = ""
    exists: bool = False
    # False 表示 inspect 没有得到可判定的 Docker 事实（daemon/JSON/State/
    # Running 形状异常）；旧 fake fixture 不传该字段时保持已知，兼容原测试。
    known: bool = True
    error: str = ""


class DockerManager:
    def __init__(self, managed_label: str, timeout: float = 90.0,
                 docker_bin: str = "docker") -> None:
        self.label = managed_label
        self.timeout = timeout
        self.bin = docker_bin

    async def _run(self, args: list[str], timeout: float | None = None) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            self.bin, *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(), timeout=timeout or self.timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise DockerError(f"docker {' '.join(args[:3])} 超时")
        return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")

    async def available(self) -> tuple[bool, str]:
        try:
            rc, out, err = await self._run(["version", "--format", "{{.Server.Version}}"], timeout=15)
            if rc != 0:
                return False, err.strip()[:200] or "docker 不可用"
            return True, out.strip()
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _not_found_target(stderr: str, name: str) -> bool:
        """只接受明确且针对本次目标的 not-found；宽泛字符串/substring 不算。"""
        target = name.lstrip("/")
        prefixes = (
            "Error: No such object: ",
            "Error: No such container: ",
            "Error response from daemon: No such object: ",
            "Error response from daemon: No such container: ",
        )
        for line in stderr.splitlines():
            line = line.strip()
            for prefix in prefixes:
                if line[:len(prefix)].lower() == prefix.lower():
                    found = line[len(prefix):].strip().lstrip("/")
                    if found == target:
                        return True
        return False

    @staticmethod
    def _unknown(name: str, reason: str) -> ContainerInfo:
        return ContainerInfo(name=name, exists=False, running=False,
                             known=False, error=reason[:300])

    async def inspect(self, name: str) -> ContainerInfo:
        info = ContainerInfo(name=name)
        rc, out, err = await self._run(["inspect", name], timeout=20)
        if rc != 0:
            if self._not_found_target(err, name):
                info.exists = False
                info.running = False
                info.status = "absent"
                info.known = True
                return info
            reason = err.strip() or out.strip() or f"docker inspect rc={rc}"
            return self._unknown(name, reason)
        try:
            data = json.loads(out)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return self._unknown(name, f"docker inspect JSON 非法: {exc}")
        # docker inspect 的真实顶层是 array-of-object，且本次只查询一个目标。
        if not isinstance(data, list) or len(data) != 1:
            return self._unknown(
                name, "docker inspect 顶层必须是恰好一个 object 的 array")
        item = data[0]
        if not isinstance(item, dict):
            return self._unknown(name, "docker inspect array 元素必须是 object")
        state = item.get("State")
        if not isinstance(state, dict):
            return self._unknown(name, "docker inspect 缺少合法 State object")
        if "Running" not in state:
            return self._unknown(name, "docker inspect State 缺少 Running")
        running = state["Running"]
        if type(running) is not bool:
            return self._unknown(
                name, f"docker inspect State.Running 类型非法: {type(running).__name__}")
        status = state.get("Status", "")
        if not isinstance(status, str):
            return self._unknown(name, "docker inspect State.Status 类型非法")
        item_id = item.get("Id", "")
        if not isinstance(item_id, str):
            return self._unknown(name, "docker inspect Id 类型非法")
        config = item.get("Config")
        if config is None:
            config = {}
        if not isinstance(config, dict):
            return self._unknown(name, "docker inspect Config 类型非法")
        labels = config.get("Labels")
        if labels is None:
            labels = {}
        if not isinstance(labels, dict):
            return self._unknown(name, "docker inspect Config.Labels 类型非法")
        recipe = labels.get("gpu-gate.recipe", "")
        if not isinstance(recipe, str):
            return self._unknown(name, "docker inspect recipe label 类型非法")
        info.exists = True
        info.known = True
        info.id = item_id[:12]
        info.running = running
        info.status = status
        info.recipe = recipe
        return info

    async def list_managed(self) -> list[ContainerInfo]:
        """列出所有带 gate 标签的容器（含已停止的）——孤儿回收用。"""
        rc, out, err = await self._run(
            ["ps", "-a", "--filter", f"label={self.label}", "--format", "{{.Names}}"], timeout=25)
        if rc != 0:
            raise DockerError(f"docker ps 失败: {err.strip()[:200]}")
        names = [n.strip() for n in out.splitlines() if n.strip()]
        return [await self.inspect(n) for n in names]

    async def stop(self, name: str, grace_sec: int = 20) -> tuple[bool, str]:
        info = await self.inspect(name)
        if not info.known:
            return False, f"{name} Docker 状态未知，未停止: {info.error}"
        if not info.exists:
            return True, f"{name} 不存在，无需停止"
        if not info.running:
            return True, f"{name} 已停止（{info.status}）"
        rc, _, err = await self._run(
            ["stop", "-t", str(grace_sec), name], timeout=grace_sec + 30)
        if rc != 0:
            return False, f"stop 失败: {err.strip()[:200]}"
        return True, f"{name} 已停止"

    async def remove(self, name: str, force: bool = True) -> tuple[bool, str]:
        info = await self.inspect(name)
        if not info.known:
            return False, f"{name} Docker 状态未知，未删除: {info.error}"
        if not info.exists:
            return True, f"{name} 不存在"
        args = ["rm"] + (["-f"] if force else []) + [name]
        rc, _, err = await self._run(args, timeout=60)
        if rc != 0:
            return False, f"rm 失败: {err.strip()[:200]}"
        return True, f"{name} 已删除"

    async def stop_and_remove(self, name: str, grace_sec: int = 20) -> tuple[bool, str]:
        """切卡主路径：停容器才能真正把 VRAM + RAM 都还出来。

        用户配方推 22 层 FFN 到 CPU 并开 UNIFIED_MEMORY，只卸权重不停容器
        腾不出内存，视频任务会 OOM。
        """
        ok, msg = await self.stop(name, grace_sec)
        if not ok:
            return False, msg
        ok2, msg2 = await self.remove(name)
        return ok2, f"{msg}; {msg2}"

    async def run(self, argv: list[str]) -> tuple[bool, str]:
        """按配方创建并启动容器。argv 来自 recipes.build_docker_args()。"""
        if not argv or argv[0] != "docker":
            raise DockerError("argv 必须以 'docker' 开头")
        rc, out, err = await self._run(argv[1:], timeout=self.timeout)
        if rc != 0:
            return False, f"docker run 失败: {(err or out).strip()[:400]}"
        return True, out.strip()[:12] or "started"

    async def restart(self, name: str, grace_sec: int = 20) -> tuple[bool, str]:
        """兜底手段：卸不干净时重启容器。不是主路径。"""
        rc, _, err = await self._run(
            ["restart", "-t", str(grace_sec), name], timeout=grace_sec + 60)
        if rc != 0:
            return False, f"restart 失败: {err.strip()[:200]}"
        return True, f"{name} 已重启"

    async def logs_tail(self, name: str, lines: int = 60) -> str:
        rc, out, err = await self._run(["logs", "--tail", str(lines), name], timeout=25)
        return (out or err)[-8000:] if rc == 0 else f"读取日志失败: {err.strip()[:200]}"

    async def reap_orphans(self, keep_name: str = "") -> list[str]:
        """启动时回收孤儿：gate 被 kill 后残留的托管容器。

        keep_name 非空时保留该容器（gate 重启后接管仍在跑的 llama）。
        """
        notes: list[str] = []
        try:
            managed = await self.list_managed()
        except DockerError as exc:
            return [f"孤儿扫描失败: {exc}"]
        for info in managed:
            if not info.known:
                notes.append(
                    f"回收孤儿 {info.name} 失败: Docker 事实未知: {info.error}")
                continue
            if keep_name and info.name == keep_name and info.running:
                notes.append(f"接管仍在运行的 {info.name}（recipe={info.recipe or '?'}）")
                continue
            ok, msg = await self.stop_and_remove(info.name)
            notes.append(f"回收孤儿 {info.name}: {msg}" if ok
                         else f"回收孤儿 {info.name} 失败: {msg}")
        return notes
