# 架构与调度

## 三个入口，三套职责

| 端口 | 路由 | 职责 |
|---|---|---|
| 18080 | `proxy/llama_proxy.py` | OpenAI / Anthropic 兼容推理接口 + 后端 WebUI 透传 |
| 18188 | `proxy/comfy_proxy.py` | ComfyUI 提交入口；拿到卡才转发 `/prompt` |
| 18180 | `status.py` | 状态页与所有管理 API（配方、模型、reasoning、人设、日志） |

`proxy/core.py` 负责公共的 URL 拼接、请求头透传；`proxy/responses.py` 处理流式与非流式响应，
其中 `_OwnedResponseStream` 保证「物理关闭」只发生一次——HTTPX 在自然结束时会把 response 标记 closed，
若此时请求被取消，后续 `aclose()` 变成空操作，物理连接永远不关。这是流式代理最常见的泄漏点。

## 状态机与持卡权

`state.py::Lease` 是唯一事实来源：

```
LLAMA_HOME    llama 容器持卡（可能空闲/推理中）
COMFY_BUSY    ComfyUI 持卡
SWITCHING_*   正在换边（还卡 / 换模型）
FAULT         事实不一致，拒绝一切推理
```

`Lease` 只允许白名单转移，非法转移直接抛异常——宁可 503 也不静默进入中间态。

## 请求生命周期（LLM 侧）

```
begin_request_pin(route)         # 登记：谁在用哪个配方
  └─ ensure_model_for_request()  # 快路径 / 慢路径，见下
       └─ 转发上游
            └─ pin.release()     # 响应完整发送或客户端断开，exactly-once
```

**pin 是并发与安全的边界**：只要存在 `holds_slot=True` 的 pin，
`_pins_allow_destructive_switch()` 就拒绝停容器/起竞争容器。所以「在别人的生成中间换模型」不可能发生。

### 快路径（并行）

当 `LLM_MAX_INFLIGHT > 1`、目标模型已就绪、在途 pin 全部同配方、且没有切换等待者时：
只占一个 `_inflight` 计数直接放行，**不碰 `_llm_slot_lock`**。
后端的批处理槽（如 vLLM `max_num_seqs`、Basalt `--max-running`）就是这样被喂满的。

### 慢路径（需要切换）

```
_serial_waiters += 1                  # 期间不再放新请求进并行区
await _drain_inflight(timeout)        # 等在途请求自然结束；超时 503
await _llm_slot_lock.acquire()        # 只在这一段串行
    acquire_for_llm()                 # 等 Comfy 让卡（预算按「真忙/宽限期」区分）
    switch_model(route)               # 停旧 → 起新 → 探活 → 提交
finally: _release_slot_lock()         # 就绪即放锁，后续请求立刻能并行进来
```

设计取舍：锁只保护「确保就绪」，不保护「整个响应」。早期版本把锁持到响应结束，
结果是后端有 N 个槽、gate 却只能同时跑 1 路——批处理能力被网关吃掉。

## 切换的原子性

`switch_model` 走「生命周期 root」：一次切换只有一个 root owner，所有中间状态都在 root 上，
提交（commit）是同步的、不含 await。任何异常都会把状态机推进 FAULT 或回滚到 LLAMA_HOME，
不会留下"停了一半"的容器。

`_destructive_switch_guard()` 是所有破坏性动作的共享前置检查：

1. Docker 事实必须已知；
2. 状态是 `LLAMA_HOME`；
3. 没有其它配方的在途 pin；
4. 没有 Comfy 提交 reservation；
5. Comfy 探测可达、鉴权成功、队列已知且空闲；
6. llama 健康且忙闲已知为空闲。

改调度代码时不要绕过它——每一条都对应一次线上事故。

## 路由层

`model_routes.py::ModelRegistry`：

- 一个请求的 `model` **精确**映射到一条路由；别名冲突直接让注册表失效（`error` 状态，全站 503），
  绝不按字典序猜一个。
- 同一配方可以挂多条路由（`claimed` 集合保证配方的 `alias` 只归第一个声明者），
  这样「正式版」和「人设版」共用一个容器，切换成本为零。
- `save()` 原子写（临时文件 + `os.replace`），失败回滚内存态。

`reasoning.py` 负责按端点注入思考预算；`sampling` 只补缺省键，客户端显式值永远优先。

## 人设注入

`llama_proxy.apply_system_prompt()` 按协议分流：

| 端点 | 注入点 |
|---|---|
| `/v1/chat/completions` | `messages` 最前面插 system（`always` 模式则前置到已有 system 前） |
| `/v1/messages` | 顶层 `system` 字段 |
| `/v1/responses` | `instructions` |

`missing` 模式尊重客户端已有 system；`always` 模式保证人设一定在。响应头 `X-Gpu-Gate-System-Prompt`
给出实际动作，便于验收。
