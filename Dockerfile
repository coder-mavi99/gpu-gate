FROM python:3.13-slim

# docker CLI（gate 需要管理 llama 容器）+ curl（健康检查）
# 用官方 Docker apt 仓库，只装 CLI 不装 daemon
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/debian/gpg \
        -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/debian $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
        > /etc/apt/sources.list.d/docker.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends docker-ce-cli \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/gpu-gate

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

# 配方与状态持久化目录
RUN mkdir -p /data/recipes

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RECIPES_DIR=/data/recipes \
    STATE_FILE=/data/state.json

EXPOSE 18080 18188 18180

# 探状态页而非代理端口：代理端口的健康取决于上游，状态页只反映 gate 自身
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${STATUS_PORT:-18180}/api/status?token=${STATUS_TOKEN}" \
        -o /dev/null || exit 1

CMD ["python", "-m", "app.main"]
