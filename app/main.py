"""gpu-gate 主入口：三个独立监听端口 + 后台调度循环。

端口划分（互不干扰，两个 WebUI 可并存）：
  18080  llama WebUI + /v1/*        ← 客户端 经 mitm 打这里
  18188  ComfyUI WebUI + API        ← 浏览器打这里
  18180  gate 状态页 + 管理 API

生命周期：
  启动 → 校验配置 → 回收孤儿容器（gate 被 kill 时 shutdown 钩子跑不到）
       → 自动拉起 llama → 启动调度循环
  关闭 → 停调度循环 → 按配置停 llama（避免权重驻留）
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import sys

import httpx
import uvicorn
from fastapi import FastAPI

from .backends.comfy import ComfyBackend
from .backends.llama import LlamaBackend
from .config import Config, get_config
from .docker_mgr import DockerManager
from .model_routes import ModelRegistry
from .gpu import GpuMonitor
from .proxy.comfy_proxy import build_comfy_router
from .proxy.llama_proxy import build_llama_router
from .recipes import RecipeStore
from .scheduler import Scheduler
from .state import Lease, State
from .status import build_status_router

log = logging.getLogger("gpu-gate")


class Gate:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.lease = Lease()
        self.lease.set_grace_sec(cfg.comfy_grace_sec)

        self.recipes = RecipeStore(cfg.recipes_dir, default_network=cfg.docker_network)
        self.docker = DockerManager(cfg.managed_label)
        self.gpu = GpuMonitor()
        self.comfy = ComfyBackend(cfg.comfy_upstream, cfg.comfy_admin_token)
        self.llama = LlamaBackend(cfg.llama_upstream)

        self.sched = Scheduler(cfg, self.lease, self.comfy, self.llama,
                               self.docker, self.gpu, self.recipes)
        self.stop_event = asyncio.Event()
        self._loop_task: asyncio.Task | None = None

    async def startup(self) -> None:
        # 单一 client 复用连接池；超时按用途在调用点覆盖
        self.sched.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=1800.0, write=300.0, pool=10.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
            follow_redirects=False,
            trust_env=False,   # 别让容器里的 http_proxy 把内网请求代理走
        )

        for w in self.cfg.validate():
            log.warning("配置告警: %s", w)

        ok, ver = await self.docker.available()
        if ok:
            log.info("docker 可用 (server %s)", ver)
        else:
            log.error("docker 不可用：%s —— 无法管理 llama 容器生命周期", ver)

        # 关键：gate 被 docker kill 时 shutdown 钩子跑不到，必须启动时回收
        for note in await self.docker.reap_orphans(keep_name=self.cfg.llama_container):
            log.info("孤儿回收: %s", note)

        await self.sched.refresh()
        # recipes 目录/注册表可能在 Gate 构造后才就绪；启动时重载一次。
        self.sched.registry = ModelRegistry.load_safe(self.cfg, self.recipes)
        names = self.recipes.list_names()
        log.info("已加载配方: %s", ", ".join(names) if names else "(空)")
        if not self.sched.registry.ok:
            log.error("模型路由注册表不可用: %s", self.sched.registry.error)
        default_recipe = self.sched.startup_recipe()
        if default_recipe not in names:
            log.warning("启动默认配方 %r 不在配方目录中，还卡时会失败",
                        default_recipe)

        # 以实际容器 label / 探测 alias 恢复 active_recipe，绝不盲认 default_recipe。
        recovered = await self.sched.recover_active_recipe()
        log.info("启动恢复 active_recipe=%r", recovered)

        if (self.cfg.autostart_llama and self.sched.registry.ok
                and not self.sched.probe.llama_container_running):
            # 走统一 _autostart 守卫：Comfy 真任务/鉴权失败/探测未知时不得
            # 启动竞争模型；它会在锁内重新探测并记录失败。
            log.info("自动拉起 llama（启动默认配方 %s）…", default_recipe)
            await self.sched._autostart()

        self._loop_task = asyncio.create_task(self.sched.run_forever(self.stop_event))
        log.info("调度循环已启动")
        log.info("状态页 token: %s", self.cfg.status_token)

    async def shutdown(self) -> None:
        self.stop_event.set()
        if self._loop_task:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._loop_task, timeout=10)

        if self.cfg.stop_llama_on_shutdown:
            # 用户第 6 条：gate down 后 llama 不能驻留占卡
            log.info("停止 llama 容器以释放 GPU…")
            ok, msg = await self.docker.stop_and_remove(self.cfg.llama_container)
            log.info("llama 停止: %s", msg)

        if self.sched.client:
            await self.sched.client.aclose()


def make_apps(gate: Gate) -> tuple[FastAPI, FastAPI, FastAPI]:
    get = lambda: gate.sched  # noqa: E731

    llama_app = FastAPI(title="gpu-gate · llama", docs_url=None, redoc_url=None)
    comfy_app = FastAPI(title="gpu-gate · comfy", docs_url=None, redoc_url=None)
    status_app = FastAPI(title="gpu-gate · status", docs_url=None, redoc_url=None)

    # 生命周期只挂在状态页 app 上，避免三次启动
    @status_app.on_event("startup")
    async def _up() -> None:
        await gate.startup()

    @status_app.on_event("shutdown")
    async def _down() -> None:
        await gate.shutdown()

    status_app.include_router(build_status_router(get))
    # catch-all 路由必须最后注册
    comfy_app.include_router(build_comfy_router(get))
    llama_app.include_router(build_llama_router(get))
    return llama_app, comfy_app, status_app


async def serve() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        cfg = get_config()
    except ValueError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    gate = Gate(cfg)
    llama_app, comfy_app, status_app = make_apps(gate)

    servers = [
        uvicorn.Server(uvicorn.Config(
            status_app, host=cfg.bind_host, port=cfg.status_port,
            log_level="info", access_log=False, timeout_graceful_shutdown=20)),
        uvicorn.Server(uvicorn.Config(
            llama_app, host=cfg.bind_host, port=cfg.llama_port,
            log_level="warning", access_log=False,
            # 流式长连接：不要让 keepalive 掐断 SSE
            timeout_keep_alive=75, timeout_graceful_shutdown=20)),
        uvicorn.Server(uvicorn.Config(
            comfy_app, host=cfg.bind_host, port=cfg.comfy_port,
            log_level="warning", access_log=False,
            ws_max_size=64 * 1024 * 1024,   # 预览图二进制帧
            timeout_keep_alive=75, timeout_graceful_shutdown=20)),
    ]

    log.info("gpu-gate 启动: llama=:%d comfy=:%d status=:%d",
             cfg.llama_port, cfg.comfy_port, cfg.status_port)
    await asyncio.gather(*(s.serve() for s in servers))


def main() -> None:
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
