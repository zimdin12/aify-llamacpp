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
# Pin = :server-cuda. The digest below currently resolves to build b13326 (commit 0da2b846c)
# (verified with `llama-server --version` inside a running container -- the tag
# comment drifted from the digest once already, so check the binary, not this line).
# Bump with scripts/update-llamacpp.sh
FROM ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:975f38f9d9eebbd53c0c0eeb76f9c1589683ac2bc659173836c79fcd0c5b0f10 AS llama-prebuilt

# --- Stage 1b: build upstream from source with our patches on top. ---
# Only used when LLAMACPP_VARIANT=source. Expensive (a CUDA build takes tens of
# minutes), so it is opt-in and the prebuilt path stays the default.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS llama-source
# Source-build path only; keep in step with the digest above.
ARG LLAMACPP_REF=b13326
ARG CUDA_ARCHITECTURES=89
ARG GCC_VERSION=14
RUN apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential libcurl4-openssl-dev ca-certificates libgomp1 \
    gcc-${GCC_VERSION} g++-${GCC_VERSION} \
    && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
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
# Flags mirror upstream's .devops/cuda.Dockerfile. Two are load-bearing:
#   --allow-shlib-undefined : libggml-cuda references CUDA *driver* symbols
#     (cuMemMap, cuGetErrorString, ...) which live in libcuda.so. That only exists
#     at runtime via the NVIDIA container runtime, so the link must tolerate them.
#   GGML_NATIVE=OFF : do not tune for the machine that happens to build the image.
RUN cmake -S /src -B /build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DGGML_NATIVE=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES} \
      -DLLAMA_CURL=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
      -DLLAMA_BUILD_NUMBER="$(echo "${LLAMACPP_REF}" | tr -dc '0-9')" \
      -DLLAMA_BUILD_COMMIT="$(git -C /src rev-parse --short HEAD)" \
 && cmake --build /build --config Release -j"$(nproc)"
# Mirror the prebuilt image's layout (/app holds the binary + libs). Copy *.so*
# with -P: the libs are versioned (libggml-cuda.so.0.17.0) behind symlinks, and
# copying only "*.so" without preserving links loses the runtime lookup.
RUN mkdir -p /app \
 && cp /build/bin/llama-server /app/ \
 && find /build -name '*.so*' -exec cp -P {} /app/ \;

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
