# 运维手册

## 安全前提

gate 挂载了 `/var/run/docker.sock`，等于**宿主 root**。因此：

- 状态页/API 的所有读写都必须带 token（`?token=` 或 `x-gate-token` 头）；
- 未显式设置 `STATUS_TOKEN` 时启动会生成随机 token 并打印到日志——不要把它写进镜像或仓库；
- 端口不要直接暴露到公网；需要外网访问时套一层认证代理。

## 日常操作

```bash
T=<STATUS_TOKEN>; G=http://127.0.0.1:18180

curl -s "$G/api/status?token=$T" | jq '{lease, llama: .llama.healthy, pins: .active_pins}'
curl -s "$G/api/models?token=$T" | jq '.models[].id'
curl -s -X POST "$G/api/recipes/<name>/activate?token=$T" | jq .
curl -s -X POST "$G/api/clear-fault?token=$T" | jq .
curl -s "$G/api/logs?which=gate&lines=200&token=$T" | jq -r .text
```

## 故障排查

| 现象 | 先看什么 |
|---|---|
| 全部 503 | `/api/status` 的 `lease.state`；`FAULT` 就 `clear-fault` 再看 `llama.error` |
| 某个模型 404 | `/api/models` 里有没有这个 id/别名；注册表 `ok=false` 时所有请求都会 503 |
| 切换卡住 | `switch_history` 最后一条；`SWITCH_TIMEOUT_SEC` 是否小于真实加载时间 |
| 请求偶发丢尾部 | 流式路径是否在 `await request.body()` 之前就开始返回 |
| 显存不释放 | 后端进程 RSS 是否只增不减（长上下文压测后常见），重载容器即可 |

## 升级与回滚

代码以**只读挂载**进容器（`-v <src>/app:/opt/gpu-gate/app:ro`），升级 = 改宿主源码目录 + `docker restart gpu-gate`。
不要 `docker cp` 进容器：容器一旦重建就丢，容易造成"配置在、功能没了"的假象（本仓库的 README 记录过这个坑）。

回滚 = 切回上一个源码目录再重启；配方与路由都在 `/data` 里，与镜像解耦。

## 已知坑

1. **重启后 FAULT**：gate 不持久化 `active_recipe`，靠容器 label `gpu-gate.recipe` 与 `/props` alias 反推；
   自动拉起的分支曾经漏了回填，导致"容器在跑但 active_recipe 为空 → 身份不一致 → FAULT"。已在 2026-12-10 修。
2. **单 slot 锁吃批处理**：见 `docs/ARCHITECTURE.md` 的并行闸门；`LLM_MAX_INFLIGHT=1` 可退回旧行为。
3. **ComfyUI 提交被 503**：LLM 持卡期间这是预期行为（`try_reserve_comfy` 要求 `comfy_owns_gpu`）；
   客户端应重试而不是当故障。
4. **后端自己的 Host 校验**：某些推理服务只接受特定 Host 头，经 gate 转发时要在后端放宽（例如 `--allowed-host`），
   否则探活 403 → 判未就绪 → FAULT。
5. **多槽引擎不支持 `logit_bias`**：Basalt `--max-running>1` 时，非空 `logit_bias` 会被引擎以
   `logit_bias: not supported beside other slots on this model` 拒掉（该版本没有逐 slot 偏置实现，
   `info["slot_bias"]` 从未被赋值）。gate 默认把它剥掉并回 `X-Gpu-Gate-Dropped: logit_bias`；
   要让客户端自己感知，可把 `STRIP_PARAMS` 设空，让 400 透传。
