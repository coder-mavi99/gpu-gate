# 路由级人设注入与 PERSONA_TOKEN

## 注入语义

`model_routes.json` 里每条路由可以带两个字段：

| 字段 | 说明 |
|---|---|
| `system_prompt` | 纯字符串。可以是整段带 `<claude_persona>…</claude_persona>` 标签的正文，原样保存、原样注入 |
| `system_prompt_mode` | `missing`（默认）：客户端已给 system 就不动；`always`：无论客户端给没给，都把人设**前置**（空行分隔） |

注入发生在代理层（`app/proxy/llama_proxy.py::apply_system_prompt`），按端点分三路：

- `/v1/chat/completions` → `messages` 里的第一条 `system`（没有则插到最前）
- `/v1/messages`（Anthropic 形状）→ 顶层 `system`（字符串或 content block 数组）
- `/v1/responses` → 顶层 `instructions`

只对推理端点生效。`/v1/models` **不**回显人设（避免任何持 key 者读到全文）；
带 token 的 `/api/models` 才给全文。

## 三种改法

| 场景 | 做法 | 生效方式 |
|---|---|---|
| 改已有路由的人设 | `POST /api/models/{model}/system_prompt` | 热生效 + 原子落盘，不用重启 |
| 改已有路由的默认思考档位 | `POST /api/models/{model}/reasoning` | 同上 |
| 新增 / 删除路由 | 目前只能改文件 | **必须重启 gate** |

新增要重启，是因为注册表只在启动时读一次文件。路由表本身在内存里，
若加上 `POST /api/models` / `DELETE /api/models/{name}`，增删也能热生效。

### 改人设

```bash
curl -X POST "http://<gate>:18180/api/models/qwen4-unbound-claude/system_prompt" \
  -H "content-type: application/json" \
  -d '{"system_prompt":"<claude_persona>…</claude_persona>","system_prompt_mode":"always"}'
```

`system_prompt` 里的内容**原样保存**，不做标签解析、不做 trim 之外的任何处理。
返回体带 `chars`（落盘后的字数），可用来核对没有截断。

## PERSONA_TOKEN

**不要把全权 `STATUS_TOKEN` 交给外部编辑器。** `POST /api/recipes` 保存的是
一条 `docker run` 命令，而 gate 挂了 `docker.sock` —— 全权 token 等价宿主 root。

`PERSONA_TOKEN` 只放行：

- `GET  /api/models`（读路由表，含人设全文）
- `POST /api/models/{model}/system_prompt`

其余写端点（配方 CRUD / activate、force-return、force-lend、cancel-grace、
clear-fault）一律 401。

### 配置

来源优先级：

1. 环境变量 `PERSONA_TOKEN`
2. 环境变量 `PERSONA_TOKEN_FILE` 指向的文件
3. `/data/persona_token.txt`

留空 = 只接受 `STATUS_TOKEN`（不会退化成"空串即可通过"）。

轮换：覆盖该文件后重启 gate。

## 性能提醒

- 人设**每轮都进 context**：3600 字符 ≈ 1000+ token，每轮都算 prefill。
- **改一次人设 = 该路由的 KV 前缀缓存全失效**，下一条请求是冷 prefill。
  所以一次改完，别边聊边调。
