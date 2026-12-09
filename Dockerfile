# Frontend build
FROM node:20-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Backend/runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PAVEMENT_HOST=0.0.0.0 \
    PAVEMENT_PORT=8000 \
    PAVEMENT_DEVICE=cpu \
    PAVEMENT_PUBLIC_DEMO=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user

COPY --chown=user pyproject.toml README.md ./
COPY --chown=user backend ./backend
COPY --chown=user crack_analysis ./crack_analysis
COPY --chown=user src ./src
COPY --chown=user scripts ./scripts
COPY --chown=user models/.gitkeep ./models/.gitkeep
COPY --chown=user datasets/.gitkeep ./datasets/.gitkeep
COPY --chown=user datasets/samples/.gitkeep ./datasets/samples/.gitkeep

RUN pip install --upgrade pip \
 && pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install .

COPY --chown=user --from=frontend /app/frontend/dist ./frontend/dist

RUN mkdir -p /app/runs /data && chown user:user /app/runs /data
ENV HOME=/home/user \
    PAVEMENT_DATA_DIR=/data

USER user

EXPOSE 8000
CMD ["bash", "scripts/container_start.sh"]
