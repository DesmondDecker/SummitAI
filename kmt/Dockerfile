FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    SUMMIT_QWEN_MODEL=/models/Qwen3-0.6B-Base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-qwen.txt requirements-qwen-cpu.txt ./
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt -r requirements-qwen-cpu.txt

COPY . /app

RUN useradd --create-home --uid 10001 summit && mkdir -p /app/memory /models && chown -R summit:summit /app /models
USER summit

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3).read()" || exit 1

CMD python serve.py --host 0.0.0.0 --port 8080 --backend qwen --qwen-model "${SUMMIT_QWEN_MODEL:-/models/Qwen3-0.6B-Base}" --qwen-device "${SUMMIT_QWEN_DEVICE:-cpu}" --vision-device "${SUMMIT_VISION_DEVICE:-cpu}" --cors-origin "${SUMMIT_CORS_ORIGIN:-}"
