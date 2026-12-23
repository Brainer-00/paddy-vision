FROM node:22-bookworm-slim AS frontend
WORKDIR /build/frontend
COPY docs/mathematics.md /build/docs/mathematics.md
COPY results/benchmark-v2/benchmark.json /build/results/benchmark-v2/benchmark.json
COPY results/benchmark-v2/resnet50/metrics.json results/benchmark-v2/resnet50/*.csv /build/results/benchmark-v2/resnet50/
COPY results/benchmark-v2/dbla/metrics.json results/benchmark-v2/dbla/*.csv /build/results/benchmark-v2/dbla/
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 HF_HOME=/home/user/.cache/huggingface
RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY deployment/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --chown=user:user paddy ./paddy
COPY --chown=user:user deployment ./deployment
COPY --chown=user:user results/portable-split.json ./results/portable-split.json
COPY --chown=user:user results/benchmark-v2/benchmark.json ./results/benchmark-v2/benchmark.json
COPY --from=frontend --chown=user:user /build/frontend/dist ./frontend/dist
# Space deployment staging supplies release.json. The development template is intentionally empty.
COPY --chown=user:user release.json ./
USER user
EXPOSE 7860
CMD ["uvicorn", "deployment.api:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--limit-concurrency", "12"]
