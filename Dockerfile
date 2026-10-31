# CUDA rendering worker: headless renderer + API (worker mode).
# Requires an NVIDIA GPU host with the NVIDIA Container Toolkit
# (docker run --gpus all ...). Installing CUDA libraries in the image does NOT
# provide a GPU: on a machine without one, /api/v1/gpu reports
# cudaAvailable=false and renders fail with code "cuda_unavailable".

# ---------- build stage ----------
FROM nvidia/cuda:12.5.1-devel-ubuntu22.04 AS build
ARG CUDA_ARCHS="75;80;86;89;90"
RUN apt-get update && apt-get install -y --no-install-recommends \
        cmake git python3 ca-certificates g++ make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY CudaRayTracer ./CudaRayTracer
COPY scripts ./scripts
RUN bash scripts/fetch_assets.sh \
 && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
 && cmake --build build -j"$(nproc)"

# ---------- runtime stage ----------
FROM nvidia/cuda:12.5.1-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 crt
WORKDIR /app
COPY --from=build /src/build/crt_headless /app/bin/crt_headless
COPY --from=build /src/CudaRayTracer/scenes /app/scenes
COPY server /app/server
ENV CRT_MODE=worker \
    CRT_RENDERER_BIN=/app/bin/crt_headless \
    CRT_ASSETS_DIR=/app/scenes \
    CRT_JOBS_DIR=/tmp/crt-jobs \
    PORT=8000 \
    PYTHONUNBUFFERED=1
USER crt
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python3 -c "import urllib.request,os;urllib.request.urlopen('http://127.0.0.1:%s/api/v1/health'%os.environ.get('PORT','8000'),timeout=4)"
CMD ["python3", "-m", "server"]
