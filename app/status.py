"""状态页 + 管理 API。

用户第 9 条：带切换的滚动日志。
用户第 8 条：配方卡片 + Activate / Edit / Delete 三按钮。

安全：gate 持有 docker.sock（等价宿主 root），所有**写操作**必须带 token。
读操作也要 token —— 状态页会暴露容器命令、显存、账号活动等信息。
"""
from __future__ import annotations

import html
import time

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .model_routes import (
    ModelRouteError, ReasoningError, UnknownModelError, normalize_effort,
)
from .proxy.llama_proxy import UI_STREAMS
from .recipes import RecipeError, RecipeIdentityError, build_docker_args
from .scheduler import Scheduler
from .state import State


def build_status_router(get_sched) -> APIRouter:
    router = APIRouter()

    def _supplied(request: Request, token: str) -> str:
        supplied = (
            token
            or request.headers.get("x-gate-token", "")
            or request.cookies.get("gate_token", "")
        )
        auth = request.headers.get("authorization", "")
        if not supplied and auth.startswith("Bearer "):
            supplied = auth[7:]
        return supplied

    def check_token(request: Request, token: str = Query(default="")) -> Scheduler:
        sched: Scheduler = get_sched()
        if _supplied(request, token) != sched.cfg.status_token:
            raise HTTPException(status_code=401, detail="状态页 token 无效")
        return sched

    def check_persona_token(
        request: Request, token: str = Query(default="")
    ) -> Scheduler:
        """人设编辑器专用：STATUS_TOKEN 或 PERSONA_TOKEN 都收。

        PERSONA_TOKEN 只能读路由表、改 system_prompt —— 碰不到配方、
        force-return、clear-fault 这些（那些要 STATUS_TOKEN）。所以可以
        把它交给外部编辑器，泄露上限是「人设被改坏」，而不是「宿主 root」。
        """
        sched: Scheduler = get_sched()
        supplied = _supplied(request, token)
        allowed = {sched.cfg.status_token}
        if sched.cfg.persona_token:
            allowed.add(sched.cfg.persona_token)
        if supplied not in allowed:
            raise HTTPException(status_code=401, detail="人设 token 无效")
        return sched

    # ---------------- 只读 ----------------

    @router.get("/api/status")
    async def api_status(sched: Scheduler = Depends(check_token)) -> JSONResponse:
        p = sched.probe
        recipes = sched.recipes.load_all()
        return JSONResponse({
            "lease": sched.lease.snapshot(),
            "gpu": p.gpu.to_json() if p.gpu else None,
            "comfy": p.comfy.to_json() if p.comfy else None,
            "llama": p.llama.to_json() if p.llama else None,
            "llama_container_running": p.llama_container_running,
            "probe_age_sec": round(time.monotonic() - p.at, 1) if p.at else None,
            "llm_waiters": sched._llm_waiters,
            "ui_streams": [s.snapshot() for s in UI_STREAMS.values()],
            "active_pins": len([x for x in sched._pins.values() if not x.released]),
            "comfy_reservations": sched._comfy_reservations,
            "models": {
                "source": sched.registry.source,
                "path": sched.registry.path,
                "default_model": sched.registry.default_model,
                "error": sched.registry.error,
                "items": [
                    {"id": r.name, "recipe": r.recipe,
                     "upstream_model": r.upstream_model,
                     "aliases": list(r.aliases),
                     "reasoning_effort": r.reasoning_effort}
                    for r in sched.registry.routes()
                ],
            },
            "config": {
                "comfy_grace_sec": sched.cfg.comfy_grace_sec,
                "llm_wait_busy_sec": sched.cfg.llm_wait_busy_sec,
                "llm_wait_grace_sec": sched.cfg.llm_wait_grace_sec,
                "comfy_unload_window_sec": sched.cfg.comfy_unload_window_sec,
                "switch_timeout_sec": sched.cfg.switch_timeout_sec,
                "comfy_acquire_timeout_sec": sched.cfg.comfy_acquire_timeout_sec,
                "vram_free_mb": sched.cfg.vram_free_mb,
                "default_recipe": sched.startup_recipe(),
                "allow_docker_restart": sched.cfg.allow_docker_restart,
            },
            "recipes": {
                name: {
                    "image": r.image,
                    "alias": r.alias,
                    "container_name": r.container_name,
                    "network": r.network,
                    "gpus": r.gpus,
                    "supports_sleep": r.supports_sleep,
                    "engine_args_count": len(r.engine_args),
                    "dropped": r.dropped,
                    "is_active": name == sched.lease.active_recipe,
                    "is_requested": name == sched.lease.requested_recipe,
                    "protected": name in sched.protected_recipes(),
                    "raw_command": r.raw_command,
                    "docker_argv": build_docker_args(r, sched.cfg.managed_label),
                }
                for name, r in recipes.items()
            },
            "switch_history": sched.switch_history[-15:],
            "events": [
                {"ts": round(e.ts, 1), "kind": e.kind, "detail": e.detail,
                 "from": e.state_from, "to": e.state_to}
                for e in sched.lease.recent(120)
            ],
        })

    @router.get("/api/logs")
    async def api_logs(
        which: str = Query(default="llama"),
        lines: int = Query(default=80, ge=1, le=500),
        sched: Scheduler = Depends(check_token),
    ) -> JSONResponse:
        name = sched.cfg.llama_container if which == "llama" else sched.cfg.comfy_container
        return JSONResponse({"container": name,
                             "text": await sched.docker.logs_tail(name, lines)})

    # ---------------- 手动控制 ----------------

    @router.post("/api/force-return")
    async def force_return(sched: Scheduler = Depends(check_token)) -> JSONResponse:
        """强制把 GPU 还给 llama（不打断正在跑的 Comfy 任务由调度器保证）。"""
        ok, msg = await sched.switch_to_llama("状态页手动收回")
        return JSONResponse({"ok": ok, "message": msg,
                             "state": sched.lease.state.value})

    @router.post("/api/force-lend")
    async def force_lend(sched: Scheduler = Depends(check_token)) -> JSONResponse:
        ok, msg = await sched.switch_to_comfy("状态页手动借出")
        return JSONResponse({"ok": ok, "message": msg,
                             "state": sched.lease.state.value})

    @router.post("/api/cancel-grace")
    async def cancel_grace(sched: Scheduler = Depends(check_token)) -> JSONResponse:
        if sched.lease.state is not State.COMFY_GRACE:
            return JSONResponse({"ok": False,
                                 "message": f"当前状态 {sched.lease.state.value} 无宽限期"})
        sched.lease.grace_deadline = time.monotonic()
        sched.lease.log("manual", "手动取消宽限期")
        return JSONResponse({"ok": True, "message": "宽限期已取消，下一拍还卡"})

    @router.post("/api/clear-fault")
    async def clear_fault(sched: Scheduler = Depends(check_token)) -> JSONResponse:
        if sched.lease.state is not State.FAULT:
            return JSONResponse({"ok": False, "message": "当前不处于 FAULT"})
        sched.lease.transition(State.LLAMA_HOME, "手动清除故障状态")
        sched.lease.fault_reason = ""
        return JSONResponse({"ok": True, "message": "已清除，调度器将重新评估"})

    # ---------------- 模型与思考档位 ----------------

    @router.get("/api/models")
    async def api_models(sched: Scheduler = Depends(check_persona_token)) -> JSONResponse:
        return JSONResponse({
            "ok": sched.registry.ok,
            "source": sched.registry.source,
            "path": sched.registry.path,
            "default_model": sched.registry.default_model,
            "error": sched.registry.error,
            "models": [
                {"id": r.name, "recipe": r.recipe,
                 "upstream_model": r.upstream_model,
                 "aliases": list(r.aliases),
                 "reasoning_effort": r.reasoning_effort,
                 "system_prompt": r.system_prompt,
                 "system_prompt_mode": r.system_prompt_mode}
                for r in sched.registry.routes()
            ],
        })

    @router.post("/api/models/{model}/reasoning")
    async def set_model_reasoning(
        model: str,
        payload: dict = Body(...),
        sched: Scheduler = Depends(check_token),
    ) -> JSONResponse:
        if "reasoning_effort" not in payload:
            return JSONResponse(
                {"ok": False, "message": "缺少 reasoning_effort"}, status_code=400)
        try:
            # 先校验类型/档位，绝不接受 off/none 之类关思考值。
            normalize_effort(payload.get("reasoning_effort"))
            async with sched._registry_lock:
                route = sched.registry.set_reasoning(
                    model, payload.get("reasoning_effort"))
        except UnknownModelError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=404)
        except ReasoningError as exc:
            return JSONResponse({"ok": False, "message": exc.message}, status_code=400)
        except ModelRouteError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=503)
        sched.lease.log("model_reasoning",
                        f"{route.name} reasoning_effort={route.reasoning_effort}")
        return JSONResponse({
            "ok": True,
            "message": f"{route.name} 默认思考档位已设为 {route.reasoning_effort}",
            "model": route.name,
            "reasoning_effort": route.reasoning_effort,
        })

    @router.post("/api/models/{model}/system_prompt")
    async def set_model_system_prompt(
        model: str,
        payload: dict = Body(...),
        sched: Scheduler = Depends(check_persona_token),
    ) -> JSONResponse:
        if "system_prompt" not in payload:
            return JSONResponse(
                {"ok": False, "message": "缺少 system_prompt"}, status_code=400)
        text = payload.get("system_prompt") or ""
        mode = payload.get("system_prompt_mode") or "missing"
        try:
            async with sched._registry_lock:
                route = sched.registry.set_system_prompt(model, text, mode)
        except UnknownModelError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=404)
        except ModelRouteError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=503)
        sched.lease.log(
            "model_system_prompt",
            f"{route.name} system_prompt {len(route.system_prompt)} 字 mode={route.system_prompt_mode}")
        return JSONResponse({
            "ok": True,
            "message": (f"{route.name} 人设已保存（{len(route.system_prompt)} 字，"
                        f"mode={route.system_prompt_mode}）"),
            "model": route.name,
            "system_prompt_mode": route.system_prompt_mode,
            "chars": len(route.system_prompt),
        })

    # ---------------- 配方管理（用户第 8 条）----------------

    @router.post("/api/recipes/{name}/activate")
    async def activate(name: str, sched: Scheduler = Depends(check_token)) -> JSONResponse:
        try:
            sched.recipes.load(name)
        except RecipeError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

        if name == sched.lease.active_recipe and sched.probe.llama_container_running:
            return JSONResponse({"ok": True, "message": f"{name} 已是当前激活配方"})

        # 统一走 scheduler 排他切换路径：在途 pin / 推理 / Comfy 持卡时只登记
        ok, msg = await sched.activate_recipe(name, "状态页 Activate")
        if not ok:
            sched.lease.log("error", f"切换配方失败: {msg}")
            return JSONResponse({"ok": False, "message": msg}, status_code=500)
        body = {"ok": True, "message": msg}
        if (sched.lease.requested_recipe == name
                and sched.lease.active_recipe != name):
            body["requested"] = name
        return JSONResponse(body)

    @router.post("/api/recipes")
    async def save_recipe(
        payload: dict = Body(...),
        sched: Scheduler = Depends(check_token),
    ) -> JSONResponse:
        name = (payload.get("name") or "").strip()
        command = payload.get("command") or ""
        protected = name in sched.protected_recipes()

        # 存在性只决定是否合并旧元数据；protected 只决定身份是否可改。
        # 不能再用 protected 决定是否加载 previous，否则未引用配方会被
        # parse 默认值重置 busy_probe/health_path/alias。
        previous = None
        if name in sched.recipes.list_names():
            try:
                previous = sched.recipes.load(name)
            except RecipeError as exc:
                return JSONResponse({"ok": False, "message": str(exc)},
                                    status_code=400)
        try:
            # 唯一的保存事务：parse 一次、protected 身份比较、previous 元数据
            # 合并、最后原子替换。解析/身份失败均不会触碰原文件。
            rec = sched.recipes.save(
                name, command, previous=previous, protected=protected)
            if sched.registry.source == "inferred":
                new_reg = type(sched.registry).load_safe(sched.cfg, sched.recipes)
                if new_reg.ok:
                    sched.registry = new_reg
        except RecipeIdentityError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        except RecipeError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse({
            "ok": True,
            "message": f"配方 {name} 已保存",
            "parsed": {"image": rec.image, "alias": rec.alias,
                       "dropped": rec.dropped,
                       "engine_args_count": len(rec.engine_args)},
        })

    @router.delete("/api/recipes/{name}")
    async def delete_recipe(name: str, sched: Scheduler = Depends(check_token)) -> JSONResponse:
        try:
            sched.recipes.delete(name, sched.protected_recipes())
            if sched.registry.source == "inferred":
                new_reg = type(sched.registry).load_safe(sched.cfg, sched.recipes)
                if new_reg.ok:
                    sched.registry = new_reg
        except RecipeError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse({"ok": True, "message": f"配方 {name} 已删除"})

    # ---------------- 页面 ----------------

    @router.get("/", response_class=HTMLResponse)
    async def page(request: Request, token: str = Query(default="")) -> HTMLResponse:
        sched: Scheduler = get_sched()
        supplied = token or request.cookies.get("gate_token", "")
        if supplied != sched.cfg.status_token:
            return HTMLResponse(_login_page(), status_code=401)
        resp = HTMLResponse(_page_html(html.escape(supplied)))
        resp.set_cookie("gate_token", supplied, httponly=True, samesite="strict",
                        max_age=86400 * 7)
        return resp

    return router


def _login_page() -> str:
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>gpu-gate</title><style>
body{background:#0d1117;color:#c9d1d9;font:15px/1.6 system-ui,sans-serif;
display:flex;align-items:center;justify-content:center;height:100vh;margin:0}
.b{padding:28px;border:1px solid #30363d;border-radius:12px;background:#161b22;max-width:420px}
input{background:#0d1117;border:1px solid #30363d;color:#c9d1d9;padding:8px 10px;
border-radius:6px;width:100%;margin:10px 0;box-sizing:border-box}
button{background:#238636;border:0;color:#fff;padding:8px 18px;border-radius:6px;cursor:pointer}
code{color:#79c0ff}
</style></head><body><div class="b">
<h2 style="margin:0 0 8px">gpu-gate 状态页</h2>
<p style="color:#8b949e;font-size:13px">需要访问 token。启动日志里有；
或用环境变量 <code>STATUS_TOKEN</code> 固定它。</p>
<form onsubmit="location.search='?token='+encodeURIComponent(document.getElementById('t').value);return false">
<input id="t" type="password" placeholder="STATUS_TOKEN" autofocus>
<button>进入</button></form></div></body></html>"""


def _page_html(token: str) -> str:
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>gpu-gate 状态</title>
<style>
*{box-sizing:border-box}
body{background:#0d1117;color:#c9d1d9;font:14px/1.55 system-ui,-apple-system,sans-serif;
margin:0;padding:18px}
h1{font-size:19px;margin:0 0 14px;color:#e6edf3;display:flex;align-items:center;gap:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px}
.card{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px}
.card h2{font-size:13px;margin:0 0 10px;color:#8b949e;text-transform:uppercase;
letter-spacing:.5px;font-weight:600}
.kv{display:flex;justify-content:space-between;padding:3px 0;gap:12px}
.kv span:first-child{color:#8b949e}
.kv span:last-child{text-align:right;word-break:break-all}
.pill{display:inline-block;padding:2px 9px;border-radius:20px;font-size:12px;font-weight:600}
.ok{background:#1a3a2a;color:#3fb950}.warn{background:#3a2f14;color:#d29922}
.bad{background:#3d1d1d;color:#f85149}.info{background:#132b45;color:#58a6ff}
.bar{height:7px;background:#0d1117;border-radius:4px;overflow:hidden;margin:6px 0 2px}
.bar>div{height:100%;transition:width .4s}
button{background:#21262d;border:1px solid #30363d;color:#c9d1d9;padding:5px 12px;
border-radius:6px;cursor:pointer;font-size:12.5px}
button:hover{background:#30363d}
button.g{background:#238636;border-color:#238636;color:#fff}
button.r{background:#5a1d1d;border-color:#8b2c2c;color:#ffb4b4}
button:disabled{opacity:.4;cursor:not-allowed}
pre{background:#0d1117;border:1px solid #21262d;border-radius:6px;padding:9px;
overflow:auto;max-height:230px;font-size:11.5px;margin:6px 0 0;
font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.log{max-height:290px;overflow:auto;font-size:12px;
font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.log div{padding:2px 0;border-bottom:1px solid #1c2128;display:flex;gap:8px}
.log .k{color:#8b949e;flex:0 0 88px}
textarea{width:100%;background:#0d1117;border:1px solid #30363d;color:#c9d1d9;
border-radius:6px;padding:8px;font-family:ui-monospace,monospace;font-size:11.5px;min-height:120px}
input[type=text]{background:#0d1117;border:1px solid #30363d;color:#c9d1d9;
padding:6px 9px;border-radius:6px;width:100%;margin-bottom:7px}
.rc{border:1px solid #30363d;border-radius:8px;padding:11px;margin-bottom:9px;background:#0f141a}
.rc.act{border-color:#238636}.rc.req{border-color:#d29922}
.rc h3{margin:0 0 7px;font-size:14px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.row{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
details summary{cursor:pointer;color:#58a6ff;font-size:12.5px;margin-top:5px}
#toast{position:fixed;right:16px;bottom:16px;max-width:420px;z-index:99}
#toast div{background:#161b22;border:1px solid #30363d;border-left-width:3px;
border-radius:7px;padding:10px 13px;margin-top:7px;font-size:13px;animation:in .2s}
@keyframes in{from{opacity:0;transform:translateX(14px)}}
.t-ok{border-left-color:#3fb950}.t-bad{border-left-color:#f85149}
.muted{color:#8b949e;font-size:12px}
</style></head><body>
<h1>gpu-gate <span id="hdr"></span>
<span style="flex:1"></span>
<span class="muted" id="tick"></span></h1>
<div class="grid">
  <div class="card"><h2>租约状态</h2><div id="lease"></div>
    <div class="row">
      <button class="g" onclick="act('force-return')">收回给 llama</button>
      <button onclick="act('force-lend')">借给 Comfy</button>
      <button onclick="act('cancel-grace')">取消宽限</button>
      <button class="r" onclick="act('clear-fault')">清除故障</button>
    </div>
  </div>
  <div class="card"><h2>GPU / 内存</h2><div id="gpu"></div></div>
  <div class="card"><h2>ComfyUI</h2><div id="comfy"></div></div>
  <div class="card"><h2>llama</h2><div id="llama"></div></div>
</div>
<div class="grid" style="margin-top:12px">
  <div class="card" style="grid-column:1/-1"><h2>模型与思考档位</h2>
    <p class="muted">正式模型 × 配方映射；默认思考档位持久化，只允许
      low / medium / xhigh。关闭思考（off/none）会被网关拒绝。</p>
    <div id="models"></div>
  </div>
  <div class="card" style="grid-column:1/-1"><h2>模型配方</h2>
    <div id="recipes"></div>
    <details><summary>+ 新增配方</summary>
      <div style="margin-top:9px">
        <input type="text" id="nn" placeholder="配方名，例如 qwen3.8-27b">
        <textarea id="nc" placeholder="粘贴完整 docker run ... 命令&#10;保存前会先解析校验，坏配方不会存进去"></textarea>
        <div class="row"><button class="g" onclick="saveRecipe()">保存</button></div>
      </div>
    </details>
  </div>
</div>
<div class="grid" style="margin-top:12px">
  <div class="card"><h2>切换历史</h2><div class="log" id="hist"></div></div>
  <div class="card"><h2>事件日志</h2><div class="log" id="events"></div></div>
  <div class="card" style="grid-column:1/-1"><h2>容器日志
      <button onclick="loadLog('llama')" style="margin-left:8px">llama</button>
      <button onclick="loadLog('comfy')">comfy</button></h2>
    <pre id="clog">点上面按钮加载</pre></div>
</div>
<div id="toast"></div>
<script>
const T = new URLSearchParams(location.search).get('token') || '';
const q = p => p + (p.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(T);
const esc = s => String(s ?? '').replace(/[<>&"]/g, c =>
  ({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;'}[c]));
const jsq = s => JSON.stringify(String(s ?? ''))
  .replace(/</g, '\\u003c').replace(/>/g, '\\u003e').replace(/&/g, '\\u0026');
// 未保存的档位草稿按 model 保存；轮询重建下拉时不能覆盖用户正在编辑的值。
const drafts = new Map();
function draftReasoning(model, value) { drafts.set(model, value); }
const kv = (k, v) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`;

function toast(msg, ok) {
  const d = document.createElement('div');
  d.className = ok ? 't-ok' : 't-bad';
  d.textContent = msg;
  document.getElementById('toast').appendChild(d);
  setTimeout(() => d.remove(), 6000);
}
const STATE_CLS = {
  LLAMA_HOME: 'ok', COMFY_BUSY: 'info', COMFY_GRACE: 'warn',
  SWITCH_TO_COMFY: 'warn', SWITCHING_MODEL: 'warn',
  SWITCH_TO_LLAMA: 'warn', FAULT: 'bad',
};

async function act(path) {
  try {
    const r = await fetch(q('/api/' + path), {method: 'POST'});
    const j = await r.json();
    toast(j.message || (j.ok ? '完成' : '失败'), j.ok);
    refresh();
  } catch (e) { toast('请求失败: ' + e, false); }
}
async function activate(n) {
  const r = await fetch(q(`/api/recipes/${encodeURIComponent(n)}/activate`), {method: 'POST'});
  const j = await r.json(); toast(j.message, j.ok); refresh();
}
async function delRecipe(n) {
  if (!confirm(`删除配方 ${n}？`)) return;
  const r = await fetch(q('/api/recipes/' + encodeURIComponent(n)), {method: 'DELETE'});
  const j = await r.json(); toast(j.message, j.ok); refresh();
}
function editRecipe(n, cmd) {
  document.getElementById('nn').value = n;
  document.getElementById('nc').value = cmd;
  document.querySelector('details').open = true;
  document.getElementById('nc').scrollIntoView({behavior: 'smooth', block: 'center'});
}
async function saveRecipe() {
  const name = document.getElementById('nn').value.trim();
  const command = document.getElementById('nc').value.trim();
  if (!name || !command) return toast('配方名和命令都不能为空', false);
  const r = await fetch(q('/api/recipes'), {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name, command}),
  });
  const j = await r.json();
  toast(j.ok ? `${j.message}（镜像 ${j.parsed.image}）` : j.message, j.ok);
  if (j.ok) { document.getElementById('nc').value = ''; refresh(); }
}
async function setReasoning(model) {
  const sel = document.getElementById('rs-' + model);
  const value = sel ? sel.value : 'low';
  const r = await fetch(q(`/api/models/${encodeURIComponent(model)}/reasoning`), {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({reasoning_effort: value}),
  });
  const j = await r.json();
  toast(j.message || (j.ok ? '已保存' : '保存失败'), j.ok);
  if (j.ok) drafts.delete(model);  // 只有服务端确认成功才收敛到服务器值
  refresh();
}
function spCount(model, len) {
  const el = document.getElementById('spc-' + model);
  if (el) el.textContent = (len || 0) + ' 字';
}
async function saveSystemPrompt(model) {
  const ta = document.getElementById('sp-' + model);
  const sel = document.getElementById('spm-' + model);
  const r = await fetch(q(`/api/models/${encodeURIComponent(model)}/system_prompt`), {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      system_prompt: ta ? ta.value : '',
      system_prompt_mode: sel ? sel.value : 'missing',
    }),
  });
  const j = await r.json();
  toast(j.message || (j.ok ? '已保存' : '保存失败'), j.ok);
  if (j.ok) refresh();
}
async function loadLog(which) {
  const el = document.getElementById('clog');
  el.textContent = '加载中…';
  const r = await fetch(q('/api/logs?which=' + which + '&lines=120'));
  const j = await r.json();
  el.textContent = j.text || '(空)';
  el.scrollTop = el.scrollHeight;
}

async function refresh() {
  let d;
  try {
    const r = await fetch(q('/api/status'));
    if (r.status === 401) { document.body.innerHTML = '<h1>token 无效</h1>'; return; }
    d = await r.json();
  } catch (e) { document.getElementById('tick').textContent = '连接失败'; return; }

  const L = d.lease;
  document.getElementById('hdr').innerHTML =
    `<span class="pill ${STATE_CLS[L.state] || 'info'}">${L.state}</span>`;
  document.getElementById('tick').textContent =
    '探测 ' + (d.probe_age_sec ?? '?') + 's 前 · ' + new Date().toLocaleTimeString();

  let h = kv('状态', `<span class="pill ${STATE_CLS[L.state] || 'info'}">${L.state}</span>`)
    + kv('持续', L.since_sec + 's')
    + kv('激活配方', esc(L.active_recipe) || '—');
  if (L.requested_recipe) h += kv('下次使用', `<span class="pill warn">${esc(L.requested_recipe)}</span>`);
  if (L.grace_remaining_sec > 0) h += kv('宽限剩余', Math.round(L.grace_remaining_sec) + 's');
  if (L.is_switching) h += kv('切换耗时', L.switch_elapsed_sec + 's');
  if (L.switch_reason) h += kv('切换原因', esc(L.switch_reason));
  if (L.fault_reason) h += kv('故障原因', `<span style="color:#f85149">${esc(L.fault_reason)}</span>`);
  if (d.llm_waiters) h += kv('等卡的 LLM 请求', d.llm_waiters);
  h += kv('LLM 等待上限', `忙 ${d.config.llm_wait_busy_sec}s / 宽限 ${d.config.llm_wait_grace_sec}s`);
  h += kv('宽限配置', d.config.comfy_grace_sec + 's');
  document.getElementById('lease').innerHTML = h;

  const g = d.gpu;
  if (!g) { document.getElementById('gpu').innerHTML = '<span class="pill bad">无数据</span>'; }
  else if (!g.ok) {
    document.getElementById('gpu').innerHTML =
      kv('nvidia-smi', '<span class="pill bad">不可用</span>') + kv('错误', esc(g.error));
  } else {
    const pct = g.used_percent;
    const col = pct > 90 ? '#f85149' : pct > 70 ? '#d29922' : '#3fb950';
    let x = `<div class="bar"><div style="width:${pct}%;background:${col}"></div></div>`
      + kv('显存', `${g.used_mb} / ${g.total_mb} MB (${pct}%)`)
      + kv('利用率', g.util_percent + '%')
      + kv('可用内存', (g.ram_available_mb / 1024).toFixed(1) + ' / '
          + (g.ram_total_mb / 1024).toFixed(1) + ' GB');
    x += g.procs.length
      ? g.procs.map(p => kv('进程 ' + p.pid, esc(p.name) + ' · ' + p.used_mb + 'MB')).join('')
      : kv('占卡进程', '无');
    document.getElementById('gpu').innerHTML = x;
  }

  const c = d.comfy;
  document.getElementById('comfy').innerHTML = c ? (
    kv('可达', c.reachable ? '<span class="pill ok">是</span>' : '<span class="pill bad">否</span>')
    + kv('鉴权', c.authorized ? '<span class="pill ok">通过</span>'
        : '<span class="pill bad">失败 · 检查 COMFY_ADMIN_TOKEN</span>')
    + kv('运行中', c.running) + kv('排队中', c.pending)
    + (c.error ? kv('错误', `<span style="color:#f85149">${esc(c.error)}</span>`) : '')
    + (c.running_ids || []).map(i => kv('任务', esc(i.slice(0, 8)))).join('')
  ) : '—';

  const l = d.llama;
  document.getElementById('llama').innerHTML = l ? (
    kv('容器', d.llama_container_running ? '<span class="pill ok">运行中</span>'
        : '<span class="pill bad">未运行</span>')
    + kv('健康', l.healthy ? '<span class="pill ok">是</span>'
        : l.loading ? '<span class="pill warn">加载中</span>' : '<span class="pill bad">否</span>')
    + kv('推理中', l.inferring ? '<span class="pill info">是</span>' : '否')
    + kv('模型', esc(l.alias) || '—')
    + (l.sleeping ? kv('sleep', '<span class="pill warn">已休眠</span>') : '')
    + (l.error ? kv('错误', esc(l.error)) : '')
  ) : '—';

  // 正在编辑人设时绝不重建 models 区块：否则光标、未保存的输入、details
  // 展开状态每 2 秒被 innerHTML 覆盖一次，等于没法打字。
  const editing = document.activeElement;
  const typing = !!editing && editing.tagName === 'TEXTAREA'
    && (editing.id || '').indexOf('sp-') === 0;
  if (typing) {
    spCount(editing.id.slice(3), editing.value.length);
  } else {
  const M = (d.models && d.models.items) || [];
  document.getElementById('models').innerHTML = M.length
    ? M.map(m => {
      const chosen = drafts.has(m.id) ? drafts.get(m.id) : m.reasoning_effort;
      const opts = ['low', 'medium', 'xhigh'].map(v =>
        `<option value="${v}" ${chosen === v ? 'selected' : ''}>${v}</option>`).join('');
      return `<div class="rc">
        <h3>${esc(m.id)} <span class="pill info">${esc(m.recipe)}</span></h3>
        ${kv('上游 alias', esc(m.upstream_model))}
        ${kv('别名', esc((m.aliases || []).join(', ')) || '—')}
        <div class="row">
          <label class="muted">默认思考档位
            <select id="rs-${esc(m.id)}" onchange="draftReasoning(${esc(jsq(m.id))}, this.value)" style="background:#0d1117;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:5px 8px;margin-left:6px">${opts}</select>
          </label>
          <button class="g" onclick="setReasoning(${esc(jsq(m.id))})">保存档位</button>
        </div>
        <details style="margin-top:8px" ${(m.system_prompt || '').length ? 'open' : ''}>
          <summary class="muted">人设注入 ${(m.system_prompt || '').length
            ? `<span class="pill info">${(m.system_prompt || '').length} 字 · ${esc(m.system_prompt_mode || 'missing')}</span>`
            : '<span class="muted">未设置</span>'}</summary>
          <textarea id="sp-${esc(m.id)}" rows="14" spellcheck="false"
            oninput="spCount(${esc(jsq(m.id))}, this.value.length)"
            placeholder="把带 &lt;claude_persona&gt;…&lt;/claude_persona&gt; 的整段原样粘进来"
            style="width:100%;margin-top:6px;background:#0d1117;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:6px;font:12px/1.4 ui-monospace,monospace;resize:vertical">${esc(m.system_prompt || '')}</textarea>
          <div class="row">
            <span class="muted" id="spc-${esc(m.id)}">${(m.system_prompt || '').length} 字</span>
            <label class="muted">注入方式
              <select id="spm-${esc(m.id)}" style="background:#0d1117;color:#c9d1d9;border:1px solid #30363d;border-radius:6px;padding:5px 8px;margin-left:6px">
                <option value="missing" ${(m.system_prompt_mode || 'missing') === 'missing' ? 'selected' : ''}>仅缺 system 时插入</option>
                <option value="always" ${(m.system_prompt_mode || '') === 'always' ? 'selected' : ''}>总是前置</option>
              </select>
            </label>
            <button class="g" onclick="saveSystemPrompt(${esc(jsq(m.id))})">保存人设</button>
          </div>
        </details></div>`;
    }).join('')
    : `<span class="muted">注册表不可用：${esc(d.models && d.models.error || '空')}</span>`;
  }

  const R = d.recipes || {};
  document.getElementById('recipes').innerHTML = Object.keys(R).length
    ? Object.entries(R).map(([n, r]) => {
      const cls = r.is_active ? 'rc act' : r.is_requested ? 'rc req' : 'rc';
      const tag = r.is_active ? '<span class="pill ok">激活中</span>'
        : r.is_requested ? '<span class="pill warn">下次使用</span>' : '';
      return `<div class="${cls}"><h3>${esc(n)} ${tag}
        ${r.supports_sleep ? '<span class="pill info">支持 sleep</span>' : ''}</h3>
        ${kv('镜像', esc(r.image))}${kv('alias', esc(r.alias))}
        ${kv('引擎参数', r.engine_args_count + ' 个')}
        ${r.dropped.length ? kv('已剥离', r.dropped.map(esc).join('<br>')) : ''}
        <details><summary>查看完整 docker 命令</summary>
          <pre>${esc(r.docker_argv.join(' '))}</pre></details>
        <div class="row">
          <button class="g" onclick="activate(${esc(jsq(n))})"
            ${r.is_active ? 'disabled' : ''}>Activate</button>
          <button onclick="editRecipe(${esc(jsq(n))}, ${esc(jsq(r.raw_command))})">Edit</button>
          <button class="r" onclick="delRecipe(${esc(jsq(n))})"
            ${r.protected ? 'disabled title="激活或已请求的配方不允许删除"' : ''}>Delete</button>
        </div></div>`;
    }).join('')
    : '<span class="muted">还没有配方。用下面的表单添加。</span>';

  document.getElementById('hist').innerHTML = (d.switch_history || []).slice().reverse()
    .map(s => `<div><span class="k">${new Date(s.at * 1000).toLocaleTimeString()}</span>
      <span><span class="pill ${s.ok ? 'ok' : 'bad'}">${s.kind}</span>
      ${s.elapsed_sec}s<br><span class="muted">${esc((s.notes || []).join(' · '))}</span></span></div>`)
    .join('') || '<span class="muted">暂无切换记录</span>';

  document.getElementById('events').innerHTML = (d.events || []).slice().reverse()
    .map(e => `<div><span class="k">${esc(e.kind)}</span><span>${esc(e.detail)}
      ${e.to ? `<br><span class="muted">${esc(e.from)} → ${esc(e.to)}</span>` : ''}</span></div>`)
    .join('') || '<span class="muted">暂无事件</span>';
}
refresh();
setInterval(refresh, 2000);
</script></body></html>"""
