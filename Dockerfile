# syntax=docker/dockerfile:1
# 多阶段构建：依赖装在 /opt/venv，运行时仅复制虚拟环境与代码
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
# 国内网络可传 --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu
WORKDIR /build
# 拆层缓存：系统依赖与 torch 一层、OCR 依赖一层、主依赖一层；改主依赖不必重下 torch/OCR
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    # 先装 CPU 版 torch：PyPI 的 Linux torch 默认捆绑 CUDA，2GB+，CPU 容器用不上
    && /opt/venv/bin/pip install --index-url "$TORCH_CPU_INDEX" "torch==2.16.0+cpu" \
    && apt-get purge -y build-essential && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-ocr.txt ./
RUN /opt/venv/bin/pip install -i "$PIP_INDEX_URL" -r requirements-ocr.txt
COPY requirements.txt requirements-agent.txt ./
RUN /opt/venv/bin/pip install -i "$PIP_INDEX_URL" -r requirements.txt -r requirements-agent.txt

FROM python:3.11-slim AS runtime
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.cache/huggingface MODELS_DIR=/app/models
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
# libgomp1：torch / onnxruntime；libgl1 + libglib2.0-0：rapidocr 依赖的 opencv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system appuser && useradd --system --gid appuser --create-home appuser \
    && mkdir -p /app/data/raw /app/data/processed /app/data/index /app/data/eval /app/logs /app/.cache /app/models \
    && chown -R appuser:appuser /app
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser eval_platform/ ./eval_platform/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser requirements.txt requirements-ocr.txt requirements-agent.txt ./
USER appuser
VOLUME ["/app/data/index", "/app/data/processed", "/app/logs", "/app/models"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
