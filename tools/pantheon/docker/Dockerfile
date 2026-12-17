# syntax=docker/dockerfile:1
# Multi-backend Docker image for Bicameral (Looper + Pantheon + Delphi + Thanatos)
# Serves an OpenAI-compatible API (/v1/chat/completions) + embedded Web UI (GET /).
#
# Build examples:
#   docker build -f tools/pantheon/docker/Dockerfile --build-arg BACKEND=cpu    -t bicameral:cpu .
#   docker build -f tools/pantheon/docker/Dockerfile --build-arg BACKEND=vulkan -t bicameral:vulkan .
#   docker build -f tools/pantheon/docker/Dockerfile --build-arg BACKEND=cuda   -t bicameral:cuda .
#
# Run examples:
#   docker run --rm -p 8080:8080 -e MODEL_PRESET=0.8b -v bicameral-models:/models bicameral:cpu
#   docker run --rm -p 8080:8080 --gpus all -e MODEL_PRESET=9b -v bicameral-models:/models bicameral:cuda
#   docker run --rm -p 8080:8080 --device /dev/dri -e MODEL_PRESET=9b -v bicameral-models:/models bicameral:vulkan

ARG BACKEND=cpu
ARG CUDA_BASE=nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG CUDA_RUNTIME=nvidia/cuda:12.8.1-runtime-ubuntu24.04

# ---------- Stage 1: Builder variants ----------
FROM ubuntu:24.04 AS builder-cpu
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git ca-certificates libssl-dev \
    && rm -rf /var/lib/apt/lists/*

FROM ubuntu:26.04 AS builder-vulkan
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git ca-certificates libssl-dev \
      libvulkan-dev glslc spirv-headers spirv-tools \
    && rm -rf /var/lib/apt/lists/*

FROM ${CUDA_BASE} AS builder-cuda
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git ca-certificates libssl-dev \
    && rm -rf /var/lib/apt/lists/*

FROM builder-${BACKEND} AS builder
ARG BACKEND=cpu
WORKDIR /src
COPY . .
RUN set -e; \
    EXTRA=""; \
    if [ "$BACKEND" = "cpu" ]; then \
      EXTRA="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"; \
    elif [ "$BACKEND" = "vulkan" ]; then \
      EXTRA="-DGGML_NATIVE=OFF -DGGML_VULKAN=ON"; \
    elif [ "$BACKEND" = "cuda" ]; then \
      EXTRA="-DGGML_NATIVE=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90;120"; \
    fi; \
    cmake -B /build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=OFF \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF \
      -DLLAMA_OPENSSL=ON \
      $EXTRA \
    && cmake --build /build --target llama-pantheon-server llama-pantheon-eval -j "$(nproc)"

# ---------- Stage 2: Slim Runtime variants ----------
FROM ubuntu:24.04 AS runtime-cpu
ENV DEBIAN_FRONTEND=noninteractive NGL=0
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 libssl3 \
    && rm -rf /var/lib/apt/lists/*

FROM ubuntu:26.04 AS runtime-vulkan
ENV DEBIAN_FRONTEND=noninteractive NGL=99
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 libssl3 libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

FROM ${CUDA_RUNTIME} AS runtime-cuda
ENV DEBIAN_FRONTEND=noninteractive NGL=99
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 libssl3 \
    && rm -rf /var/lib/apt/lists/*

FROM runtime-${BACKEND} AS runtime
COPY --from=builder /build/bin/llama-pantheon-server /usr/local/bin/llama-pantheon-server
COPY --from=builder /build/bin/llama-pantheon-eval   /usr/local/bin/llama-pantheon-eval
COPY tools/pantheon/docker/entrypoint.sh /usr/local/bin/bicameral-entrypoint.sh
RUN chmod +x /usr/local/bin/bicameral-entrypoint.sh && mkdir -p /models

ENV MODELS_DIR=/models \
    HOST=0.0.0.0 \
    PORT=8080 \
    MODEL_PRESET=0.8b

EXPOSE 8080
VOLUME ["/models"]

ENTRYPOINT ["/usr/local/bin/bicameral-entrypoint.sh"]
