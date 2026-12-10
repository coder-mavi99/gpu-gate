# gpu-gate

一块 GPU，两个抢卡的进程：**推理服务（llama 系）** 和 **ComfyUI**。这个网关负责决定谁拿卡、
什么时候换模型、以及把 OpenAI / Anthropic 两种协议稳定地转给后端。

它最初是为了在一台 16GB 单卡机器上跑本地大模型 + 绘图工作流而写的，现在被当成一个
"单卡多后端仲裁器"：任何时刻只允许一个后端持有 GPU，切换是显式的、可观测的、可回滚的。

```
客户端 ──► :18080  /v1/chat/completions · /v1/messages · WebUI 透传
                │         ├─ 模型名 → 配方（model_routes.json）
                │         ├─ reasoning 档位 / 采样默认值 / 路由级人设注入
                │         └─ 需要切换时：排空在途 → 停旧容器 → 起新容器 → 探活
                ▼
          llama-internal (docker, 单卡)
                ▲
ComfyUI 客户端 ──► :18188  /prompt …（提交前必须拿到卡；llama 在跑就 503 让路）

:18180  状态页 + 管理 API（token 保护；gate 持有 docker.sock，等价宿主 root）
```

## 特性

- **模型路由**：`model_routes.json` 把模型名/别名映射到「配方」（一条 `docker run` 模板）。
  未注册的名字返回 404，绝不静默拿当前模型代答。
- **配方即容器**：一个配方 = 一个镜像 + 挂载 + 命令；切换 = 停旧容器、起新容器，探活后提交。
- **推理档位**：按路由设默认 `reasoning_effort`（low/medium/xhigh），客户端显式给了就用客户端的。
- **采样默认值**：按路由补 `temperature/top_p/top_k/…`，只补客户端没给的键。
- **路由级人设**：`system_prompt` + `system_prompt_mode`（`missing` | `always`），
  对 OpenAI chat / Anthropic messages / Responses 三种协议分别注入，响应头 `X-Gpu-Gate-System-Prompt`
  给出 `insert/set/prepend/kept/none`。
- **参数兜底**：下游传了引擎不支持的参数（典型：多槽引擎上的 `logit_bias`）时，非空值先删再转发，
  响应头 `X-Gpu-Gate-Dropped` 列出实际丢弃项，状态页留一条 `param_dropped` 事件。
  空值/`null` 不算请求该参数，原样放行。
- **并行槽位**（`LLM_MAX_INFLIGHT`，默认 4）：模型已就绪时允许多路同时在途，喂满后端的批处理槽；
  需要切换模型时先**排空**在途请求再动手，绝不拆正在生成的连接。
- **抢卡公平性**：ComfyUI 有等待者时 LLM 让路；LLM 推理中 ComfyUI 提交直接 503，不打断生成。
- **可观测**：状态页实时显示状态机、显存、容器、pin、切换历史；`/api/status` 同源。
- **安全边界**：所有读写都要 token；token 默认随机生成并打印在启动日志，不落配置文件。

## 快速开始

```bash
# 1) 准备配方（一条 docker run 命令字符串，gate 负责替换容器）
mkdir -p /srv/gpu-gate/recipes
cat > /srv/gpu-gate/recipes/my-model.json <<'JSON'
{"name": "my-model", "alias": "my-model-alias",
 "command": "docker run -d --name llama-internal --gpus all -p 8080 vllm/vllm-openai:latest --model /models/x"}
JSON

# 2) 路由
cat > /srv/gpu-gate/model_routes.json <<'JSON'
{"version": 1, "default_model": "chat",
 "models": {"chat": {"recipe": "my-model", "upstream_model": "my-model-alias",
                     "aliases": ["qwen"], "reasoning_effort": "medium"}}}
JSON

# 3) 起 gate（docker.sock + 数据目录 + 只读代码挂载）
docker run -d --name gpu-gate --network host \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v /srv/gpu-gate:/data \
  -v "$PWD/app:/opt/gpu-gate/app:ro" \
  -e RECIPES_DIR=/data/recipes -e DEFAULT_LLAMA_RECIPE=my-model \
  gpu-gate:local

# 4) 打开状态页（token 在启动日志里）
docker logs gpu-gate | grep '状态页 token'
```

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `LLAMA_PORT` / `COMFY_PORT` / `STATUS_PORT` | 18080 / 18188 / 18180 | 三个入口 |
| `LLAMA_UPSTREAM` | `http://llama-internal:8080` | 推理容器地址 |
| `COMFY_UPSTREAM` | `http://127.0.0.1:8188` | ComfyUI 地址（默认取 docker 网关） |
| `LLAMA_CONTAINER` / `COMFY_CONTAINER` | `llama-internal` / `comfyui` | 容器名 |
| `DOCKER_NETWORK` | `gpu-net` | 起的容器加入哪个网络 |
| `STATUS_TOKEN` | 随机 | 状态页/API token；不设则随机并打印 |
| `COMFY_ADMIN_TOKEN_FILE` | — | ComfyUI admin JWT 文件（只读挂载） |
| `LLM_MAX_INFLIGHT` | `4` | 已就绪时允许的同时在途请求数；`1` = 严格串行 |
| `STRIP_PARAMS` | `logit_bias` | 下游传了但引擎不支持的参数：非空时先删再转发（空值/`null` 原样放行）。被删的名字回在 `X-Gpu-Gate-Dropped`；设空串关闭 |
| `LLM_QUEUE_TIMEOUT_SEC` | `300` | 排队/排空上限，超时 503 |
| `LLM_WAIT_BUSY_SEC` / `LLM_WAIT_GRACE_SEC` | `20` / `120` | 等 Comfy 让卡的预算（真忙 / 宽限期） |
| `SWITCH_TIMEOUT_SEC` | `180` | 一次切换（停→起→探活）的上限 |
| `LLAMA_LOAD_TIMEOUT_SEC` | `300` | 等模型加载完成的上限 |
| `AUTOSTART_LLAMA` | `true` | gate 起来时容器不在就按默认配方拉起 |
| `RECIPES_DIR` / `MODEL_ROUTES_FILE` | `/data/recipes` / 同级 `model_routes.json` | 配置位置 |

## 状态机

```
LLAMA_HOME ──(Comfy 提交任务)──► SWITCHING (还卡) ──► COMFY_BUSY
     ▲                                                     │
     └──────────(LLM 请求 / 宽限期结束)────────────────────┘
       FAULT：事实不一致（容器在跑但对不上配方、Docker 探测失败等），
              所有推理 503，直到 /api/clear-fault 或重新 activate。
```

关键约束：**任何破坏性动作（停容器/起竞争容器）都要求「没有在途 LLM pin」**，
否则直接拒绝。这条是并发和正确性的分界线，改调度前先读 `docs/ARCHITECTURE.md`。

## 关于版本历史

这个项目最早是**按日期快照 + 回滚包**部署在私有环境里的（没有 git）。
本仓库的历史是从这些快照还原的，每个 commit 的日期对应快照日期：

| commit 日期 | 内容 |
|---|---|
| 2026-11-17 | 单模型闸门（无路由） |
| 2026-11-20 | 引入模型路由与推理档位 |
| 2026-12-07 | 别名唯一性、身份校验、代理流式修复 |
| 2026-12-10 | 多路并发闸门、路由级人设注入、自动拉起回填 |

从 2026-12-10 起按正常 git 流程迭代。

## License

MIT
