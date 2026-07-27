# ==============================================================================
# aify-llamacpp — Self-contained LLM inference
# ==============================================================================
# Uses the official llama.cpp server for inference, pinned for reproducible builds.
# + Python for model download and management
# CUDA image includes both CPU and GPU backends — auto-detects at runtime

# Which llama-server to use: "prebuilt" (default, fast) or "source" (upstream
# checkout with patches/*.patch applied -- see patches/README.md). Selected at the
# bottom of this block via FROM llama-${LLAMACPP_VARIANT}.
ARG LLAMACPP_VARIANT=prebuilt

# --- Stage 1a: the official prebuilt binary. Default path, no compile. ---
# Pin = :server-cuda at build b10133. Bump with scripts/update-llamacpp.sh
FROM ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:22e0e3bfe967af4fd1df6a918022abbfd4e72e4d40a4769e616a4176790acbcb AS llama-prebuilt

# --- Stage 1b: build upstream from source with our patches on top. ---
# Only used when LLAMACPP_VARIANT=source. Expensive (a CUDA build takes tens of
# minutes), so it is opt-in and the prebuilt path stays the default.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS llama-source
ARG LLAMACPP_REF=b10133
ARG CUDA_ARCHITECTURES=89
RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential libcurl4-openssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch ${LLAMACPP_REF} https://github.com/ggml-org/llama.cpp /src
# Patches are applied in filename order and MUST all apply cleanly -- a patch that
# has been upstreamed or has bit-rotted should fail the build, not be skipped.
COPY patches/ /patches/
RUN set -eux; \
    cd /src; \
    for p in /patches/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "applying $(basename "$p")"; \
      git apply --verbose "$p"; \
    done
RUN cmake -S /src -B /build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
      -DLLAMA_CURL=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
 && cmake --build /build --config Release -j"$(nproc)" --target llama-server
# Mirror the layout of the prebuilt image (/app holds the binary + libs) so the
# runtime stage below is identical for both variants.
RUN mkdir -p /app \
 && cp /build/bin/llama-server /app/ \
 && find /build -name '*.so' -exec cp {} /app/ \;

# --- Select the variant ---
FROM llama-${LLAMACPP_VARIANT} AS llama-server

# Stage 2: Build the service on CUDA base for runtime libs.
# Must match the CUDA version llama.cpp is built against (.devops/cuda.Dockerfile CUDA_VERSION),
# because stage 1 only ships llama-server + ggml libs — libcudart/libcublas come from this base.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

# Install Python 3.12 and essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3-pip \
    curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.12 /usr/bin/python

# Copy llama-server binary and all shared libraries
COPY --from=llama-server /app/ /opt/llama/

# Make libs discoverable
RUN echo "/opt/llama" > /etc/ld.so.conf.d/llama.conf && ldconfig
# Symlink binary to PATH
RUN ln -s /opt/llama/llama-server /usr/local/bin/llama-server

RUN useradd -m -s /bin/bash service && \
    mkdir -p /app /data/models && \
    chown -R service:service /app /data

WORKDIR /app

COPY service/requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY service/ ./service/
COPY config/ ./config/

VOLUME /data

EXPOSE 8080

USER service

# Long start period — first run downloads model
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

CMD ["python", "service/entrypoint.py"]
