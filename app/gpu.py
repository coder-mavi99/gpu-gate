"""GPU/RAM 探测：nvidia-smi + /proc/meminfo。

关键设计（见 ../AGENTS.md）：
- 用户的 llama 配方故意让权重溢出到 RAM（--override-tensor 推 22 层 FFN 到 CPU
  + GGML_CUDA_ENABLE_UNIFIED_MEMORY=1），所以 llama 稳态显存就接近拉满。
  → 判"卡是否腾空"必须用**相对下降**判据，不能用"低于某绝对值"。
- 实测该环境 nvidia-smi 能报出 compute apps（PID + 显存），所以可以按进程
  判断占卡者，比总量阈值可靠。
- 视频任务峰值 RAM 可到 60G+（实测宿主 98G 总、生图时仅 33G 空闲），
  所以切给 comfy 前要同时看 RAM，否则视频会 OOM。
"""
from __future__ import annotations

import asyncio
import re
import shutil
from dataclasses import dataclass, field


@dataclass
class GpuProc:
    pid: int
    used_mb: int
    name: str


@dataclass
class GpuSnapshot:
    used_mb: int = 0
    total_mb: int = 0
    util_percent: int = 0
    procs: list[GpuProc] = field(default_factory=list)
    ram_total_mb: int = 0
    ram_available_mb: int = 0
    ok: bool = True
    error: str = ""

    @property
    def free_mb(self) -> int:
        return max(0, self.total_mb - self.used_mb)

    @property
    def used_percent(self) -> float:
        return (self.used_mb / self.total_mb * 100.0) if self.total_mb else 0.0

    def largest_proc(self) -> GpuProc | None:
        return max(self.procs, key=lambda p: p.used_mb) if self.procs else None

    def to_json(self) -> dict:
        return {
            "used_mb": self.used_mb,
            "total_mb": self.total_mb,
            "free_mb": self.free_mb,
            "used_percent": round(self.used_percent, 1),
            "util_percent": self.util_percent,
            "procs": [{"pid": p.pid, "used_mb": p.used_mb, "name": p.name} for p in self.procs],
            "ram_total_mb": self.ram_total_mb,
            "ram_available_mb": self.ram_available_mb,
            "ok": self.ok,
            "error": self.error,
        }


class GpuMonitor:
    """异步读取 nvidia-smi。失败时 ok=False，调用方必须显式处理，不静默当 0。"""

    def __init__(self, nvidia_smi: str = "", timeout: float = 8.0) -> None:
        self.bin = nvidia_smi or shutil.which("nvidia-smi") or "nvidia-smi"
        self.timeout = timeout
        self._last: GpuSnapshot | None = None

    async def _run(self, args: list[str]) -> tuple[int, str, str]:
        proc = await asyncio.create_subprocess_exec(
            self.bin, *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=self.timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise
        return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")

    async def read(self) -> GpuSnapshot:
        snap = GpuSnapshot()
        try:
            rc, out, err = await self._run([
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ])
            if rc != 0:
                raise RuntimeError(f"nvidia-smi rc={rc}: {err.strip()[:200]}")
            line = next((l for l in out.splitlines() if l.strip()), "")
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                raise RuntimeError(f"无法解析 nvidia-smi 输出: {line!r}")
            snap.used_mb = int(float(parts[0]))
            snap.total_mb = int(float(parts[1]))
            snap.util_percent = int(float(parts[2]))
        except Exception as exc:  # noqa: BLE001
            snap.ok = False
            snap.error = f"{type(exc).__name__}: {exc}"
            self._last = snap
            return snap

        # compute apps：此环境实测可用，但失败不致命（降级到总量判据）
        try:
            rc, out, _ = await self._run([
                "--query-compute-apps=pid,used_memory,process_name",
                "--format=csv,noheader,nounits",
            ])
            if rc == 0:
                for line in out.splitlines():
                    if not line.strip():
                        continue
                    cols = [c.strip() for c in line.split(",")]
                    if len(cols) >= 2 and cols[0].isdigit():
                        snap.procs.append(GpuProc(
                            pid=int(cols[0]),
                            used_mb=int(float(cols[1])) if cols[1].replace(".", "").isdigit() else 0,
                            name=cols[2] if len(cols) > 2 else "",
                        ))
        except Exception:  # noqa: BLE001
            pass

        snap.ram_total_mb, snap.ram_available_mb = _read_meminfo()
        self._last = snap
        return snap

    @property
    def last(self) -> GpuSnapshot | None:
        return self._last

    async def wait_until_freed(
        self,
        baseline_mb: int,
        window_sec: float,
        target_free_mb: int,
        drop_ratio: float,
        poll_sec: float = 1.0,
        need_ram_available_mb: int = 0,
    ) -> tuple[bool, GpuSnapshot | None, str]:
        """等显存（可选 RAM）真正释放。

        相对判据：满足任一即算释放
          a) 已用显存降到 <= target_free_mb（真空了）
          b) 相对 baseline 下降超过 drop_ratio（例如降了 60% —— 适配
             "llama 稳态就接近拉满" 的情况）
        window_sec 必须 >= 15（ComfyUI gc 有 10 秒门控），由 config 保证。
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + window_sec
        last: GpuSnapshot | None = None
        while loop.time() < deadline:
            last = await self.read()
            if not last.ok:
                await asyncio.sleep(poll_sec)
                continue
            vram_ok = (
                last.used_mb <= target_free_mb
                or (baseline_mb > 0 and last.used_mb <= baseline_mb * (1.0 - drop_ratio))
            )
            ram_ok = (
                need_ram_available_mb <= 0
                or last.ram_available_mb >= need_ram_available_mb
            )
            if vram_ok and ram_ok:
                return True, last, ""
            await asyncio.sleep(poll_sec)

        if last is None:
            return False, None, "窗口内未取到任何 GPU 读数"
        if not last.ok:
            return False, last, f"nvidia-smi 不可用: {last.error}"
        reasons = []
        if not (last.used_mb <= target_free_mb
                or (baseline_mb > 0 and last.used_mb <= baseline_mb * (1.0 - drop_ratio))):
            reasons.append(
                f"显存仍占 {last.used_mb}MB（基线 {baseline_mb}MB，"
                f"目标 <= {target_free_mb}MB 或降幅 >= {int(drop_ratio * 100)}%）")
        if need_ram_available_mb > 0 and last.ram_available_mb < need_ram_available_mb:
            reasons.append(
                f"可用内存 {last.ram_available_mb}MB < 需要 {need_ram_available_mb}MB")
        return False, last, "；".join(reasons) or "未达释放条件"


_MEM_RE = re.compile(r"^(MemTotal|MemAvailable):\s+(\d+)\s+kB", re.M)


def _read_meminfo(path: str = "/proc/meminfo") -> tuple[int, int]:
    """返回 (total_mb, available_mb)。读不到返回 (0, 0)。"""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return 0, 0
    vals = {m.group(1): int(m.group(2)) // 1024 for m in _MEM_RE.finditer(text)}
    return vals.get("MemTotal", 0), vals.get("MemAvailable", 0)
