# CUDA-Accelerated Ray Tracer — now with a web app

This repository is a fork of [Mordentary/RayTracer-Cuda](https://github.com/Mordentary/RayTracer-Cuda), with experimental extensions for a headless CUDA renderer, HTTP API and browser UI. The original CUDA ray tracer and its rendering foundations belong to the upstream project. The entire path-tracing pipeline runs on the GPU, with BVH acceleration (scene level + per-mesh SAH), OBJ loading, and Diffuse / Metal / Dielectric / DiffuseLight materials.

Rendering in 2K with 2000 samples per pixel and 20 bounces takes several minutes on a 3050 Ti; lower sample counts run in real time in the interactive viewer.

![](https://github.com/Mordentary/RayTracer-Cuda/blob/master/Screenshots/Cornell-box-with-bunny.jpg?raw=true)

On top of the original interactive SFML viewer, the repository now contains:

- **`crt_headless`** – a headless CUDA renderer built from the same kernels, `SceneManager`, BVH and materials. It renders progressively and writes PNGs.
- **`server/`** – a dependency-free Python HTTP API that runs render jobs on the GPU (worker mode) or forwards them to the GPU worker (gateway mode, for Render.com).
- **`web/`** – a responsive TypeScript web UI (scene picker, resolution/quality/material/camera controls, live progressive preview, GPU info, history, download).

There is **no CPU fallback**. If the worker has no usable NVIDIA GPU, the API says so and refuses to render.

---

## Deployment status (honest)

| Piece | Status |
|---|---|
| CUDA engine fixes + headless renderer | Implemented. Host and device code pass a clang CUDA front-end syntax/type check. **Not yet compiled with nvcc or run on a GPU** — CI job `cuda-build` compiles it with nvcc; a GPU host is needed to run it. |
| API (worker + gateway) | Implemented; 16 automated tests pass (they use a labelled test double, not a GPU). |
| Web UI | Implemented; type-checks, builds, 6 build tests pass; browser-tested on desktop and mobile layouts against the API with the test double. |
| Netlify frontend | **Not deployed** – needs your Netlify account (config in `netlify.toml`). |
| Render API gateway | **Not deployed** – needs your Render account (blueprint in `render.yaml`). |
| GPU worker | **Not deployed** – needs a paid NVIDIA GPU host (see below). |
| Live end-to-end CUDA render | **Not verified** – blocked on the GPU worker. |

No live URLs exist yet; none are listed here.

---

## Architecture

```text
Browser ──► Netlify (static web/ build)
               │  HTTPS (CRT_API_BASE_URL)
               ▼
        API gateway on Render  (CRT_MODE=gateway: validation, rate limit, CORS)
               │  HTTPS + Bearer CRT_WORKER_TOKEN
               ▼
        GPU worker container  (CRT_MODE=worker, Dockerfile)
               │  one crt_headless process per job
               ▼
        NVIDIA GPU + CUDA runtime  ──► PNG / progress / metrics back up the chain
```

Render does not offer GPU instances, so the CUDA renderer runs on a separate GPU host. The simplest setup skips the gateway: expose the worker over HTTPS and point the frontend straight at it (leave `CRT_WORKER_TOKEN` unset in that case, because a browser cannot keep a secret).

---

## What changed in the engine (audit findings)

Fixed (confirmed in source):
- **Light paths ignored throughput.** `rayColor` returned raw emission when a path hit a light, discarding the colour of every previous bounce (no colour bleeding, wrong brightness). Now it returns `throughput * emission`. This also changes the interactive viewer, intentionally.
- **Mesh vertex buffer was 3× too large.** It was sized by the float count instead of the vertex count, so 2N zero vertices at the origin skewed mesh bounds and normalisation.
- **Wrong per-mesh material offset.** The offset used the previous mesh's unique-material count. It now uses each file's first material index, so it works for any number of files. OBJ files with no `.mtl` now get their own grey material instead of borrowing a neighbour's.
- **Device heap too small for the full Stanford bunny.** About 70k triangles need about 140k BVH nodes from device `new`, which overflows the default 8 MB heap. The headless renderer raises it to 512 MB (`CRT_DEVICE_HEAP_MB`).
- **Linux build breakers:** `#include "hittable.cuh"` / `"vec3.cuh"` case mismatches; a broken `swap` template (`val2` undeclared); `CUDA_CHECK` was redefined by `Core.cuh` to an `exit(99)` version; the tinyobjloader call used an outdated signature; headers depended on include order for `uint32_t`.
- **Invalid material index** looped on the same ray; it now terminates the path. `Hittable` gained a virtual destructor, and CUDA allocation and copy calls are now error-checked.
- `CUDA_CHECK` errors now carry `cudaGetErrorName/String`.

Added:
- **Progressive accumulation** (`renderAccumulate`): many short launches into a float buffer instead of one launch with thousands of samples. This avoids GPU watchdog timeouts and enables progress, previews and cancellation.
- **GPU resolve + vertical flip** (`resolveImage`), replacing the CPU flip.
- **Data-driven scenes** (`SceneSpec`, `createSceneWorld`), with per-model placement and material override. The legacy interactive scene path is unchanged.
- Camera `lookAt` / `setLens` helpers. SFML is compiled out with `CRT_HEADLESS`.

Known limitations:
- The interactive viewer's "F" high-quality mode still renders 2000 spp in one launch, which can hit the Windows TDR limit. The headless path does not have this problem.
- Scene BVH, mesh BVH and world construction still run in single-thread kernels. That is correct but slow for very large meshes (measure on your GPU).
- Device objects created with in-kernel `new` are freed at context teardown. The headless design runs one process per job, so nothing leaks across renders.
- Some scene geometry (the Cornell boxes in `scripts/gen_cornell.py`) is authored here. The original author's `assets/` folder was never committed, so the exact original models weren't available.

---

## Repository layout

```
CudaRayTracer/src/            original engine (kernels, BVH, materials, SceneManager, SFML viewer)
CudaRayTracer/src/Headless/   headless entry point + scene catalogue
CudaRayTracer/scenes/models/  Cornell box OBJ/MTL (generated); bunny.obj is fetched
CMakeLists.txt                crt_headless build (Linux/Windows)
premake5.lua                  original Windows/VS build for the interactive viewer
scripts/fetch_assets.sh       fetch tinyobjloader, stb_image_write, Stanford bunny
scripts/gen_cornell.py        regenerate Cornell box models
server/                       API (worker + gateway), stdlib only
tests/                        API tests + fake_renderer.py test double
web/                          frontend (TypeScript, no framework, no runtime deps)
Dockerfile                    GPU worker image (multi-stage, nvidia/cuda 12.5)
render.yaml                   Render blueprint for the gateway
netlify.toml                  Netlify build config
.github/workflows/ci.yml      tests, web build, nvcc compile
```

---

## Prerequisites

- **GPU worker:** NVIDIA GPU with compute capability 7.5 or newer by default (T4, A10, L4, RTX 20/30/40, A100, H100; override with `-DCMAKE_CUDA_ARCHITECTURES`). You need an NVIDIA driver that supports CUDA 12.5, plus Docker with the NVIDIA Container Toolkit, or the CUDA Toolkit 12.x and CMake 3.18 or newer for a bare-metal build.
- **API/gateway:** Python 3.9+ (no packages).
- **Frontend:** Node 18+ (only `typescript` as a dev dependency).

## Build the headless renderer

```bash
bash scripts/fetch_assets.sh          # vendor headers + bunny.obj (git clone only)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/crt_headless --info           # real CUDA device query (exit 2 if no GPU)
./build/crt_headless --list-scenes
./build/crt_headless --scene cornell-bunny --spp 256 --out bunny.png
```

Options: `--width --height --spp --bounces --spp-per-pass --sky 0|1 --hero default|diffuse|metal|glass --camera px,py,pz,tx,ty,tz --fov --aperture --focus --seed --preview file.png`. The renderer prints one JSON event per line (`stage`, `progress`, `preview`, `done`, `error`).

Scenes: `cornell-bunny` (the showcase), `cornell-classic` (blocks + sphere), `spheres-sky` (no assets, fastest).

The interactive Windows viewer still builds with premake as before (`Scripts/Win-GetProject.bat`). It needs SFML 2.6 in `CudaRayTracer/vendor/` and `assets/models/` next to the executable.

## Run the GPU worker (Docker)

```bash
docker build -t crt-worker .
docker run --gpus all -p 8000:8000 \
  -e CRT_CORS_ORIGINS="https://YOUR-SITE.netlify.app,http://localhost:5173" \
  crt-worker
curl localhost:8000/api/v1/gpu
```

If you put a gateway in front, also set `-e CRT_WORKER_TOKEN=<long random secret>` (and `-e CRT_TRUST_PROXY=1`).

### GPU hosting options and cost

Any host that runs Docker with `--gpus` works, for example RunPod, Lambda, Vast.ai, Paperspace, or a cloud VM such as AWS g4dn/g5 or GCP with a T4 or L4. These are **paid, metered resources**. A T4/L4-class instance typically costs tens of cents to around $1 per hour while running, so stop it when idle or use a provider with scale-to-zero. Check current pricing with your provider. Nothing in this repository creates paid resources automatically.

## Run the API locally without Docker

```bash
CRT_RENDERER_BIN=build/crt_headless CRT_ASSETS_DIR=CudaRayTracer/scenes python3 -m server
```

## Deploy the gateway on Render

1. New → Blueprint → select this repo (`render.yaml`).
2. Set `CRT_WORKER_URL` (https URL of the GPU worker), `CRT_WORKER_TOKEN` (same secret as on the worker) and `CRT_CORS_ORIGINS` (your Netlify URL, plus `http://localhost:5173` for development).
3. Check `https://<service>.onrender.com/api/v1/health`. `gpu.available` is `true` only when the worker answers and reports a CUDA device.

Free Render services sleep when idle; the first request can take around 30–60 s, and the UI shows that as "API unreachable — retry".

## Frontend

```bash
cd web
cp .env.example .env         # set CRT_API_BASE_URL to your PUBLIC API URL
npm install
npm run dev                  # → http://localhost:5173 (uses the public API; no local backend needed)
npm run build                # → web/dist
```

Netlify: connect the repository. `netlify.toml` sets base `web`, command `npm run build`, publish `dist`, and the SPA fallback. Add `CRT_API_BASE_URL` under Site configuration → Environment variables and redeploy. Production builds refuse `localhost`, private IPs and plain `http`. `VITE_API_BASE_URL` is accepted as an alias. The value is public, so it must never contain a secret.

## Environment variables

| Variable | Where | Meaning |
|---|---|---|
| `CRT_API_BASE_URL` / `VITE_API_BASE_URL` | Netlify / `web/.env` | Public API URL baked into `config.js` |
| `CRT_MODE` | API | `worker` (renders) or `gateway` (forwards) |
| `PORT`, `HOST` | API | Listen address (default `0.0.0.0:8000`) |
| `CRT_CORS_ORIGINS` | API | Comma-separated allowed origins (default `*`) |
| `CRT_WORKER_URL`, `CRT_WORKER_TOKEN` | gateway (+ worker) | Worker address and shared bearer secret |
| `CRT_TRUST_PROXY` | API | `1` behind Render/a reverse proxy (uses `X-Forwarded-For`) |
| `CRT_RATE_LIMIT_PER_MIN` | API | Render submissions per IP per minute (default 10) |
| `CRT_RENDERER_BIN`, `CRT_ASSETS_DIR`, `CRT_JOBS_DIR` | worker | Binary, scene assets, temp output |
| `CRT_MAX_DIM`, `CRT_MAX_SPP`, `CRT_MAX_BOUNCES`, `CRT_MAX_PIXEL_SAMPLES` | worker | Workload limits |
| `CRT_MAX_QUEUE`, `CRT_JOB_TIMEOUT_SEC`, `CRT_JOB_TTL_SEC` | worker | Queue size, per-job timeout, result retention |
| `CRT_DEVICE_HEAP_MB`, `CRT_DEVICE_STACK_BYTES` | renderer | CUDA device heap/stack limits |

## API (`/api/v1`)

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | `status: ok/degraded`, `gpu.available`, worker reachability |
| GET | `/gpu` | Verified device info from `crt_headless --info` (name, CC, SMs, VRAM, CUDA runtime/driver) |
| GET | `/capabilities` | Limits, formats (`png`), features, `cpuFallback: false` |
| GET | `/scenes` | Scenes from the renderer, with asset availability |
| POST | `/render` | `{scene, width, height, samples, bounces, sky, heroMaterial, seed, camera{position,target,fov,aperture,focusDistance}}` → `202` job |
| GET | `/render/{id}` | Status, stage, real sample progress, device, stats, errors |
| DELETE | `/render/{id}` | Cancels a queued job or terminates the running renderer process |
| GET | `/render/{id}/image` | Final PNG |
| GET | `/render/{id}/preview` | Latest progressive preview PNG |
| GET | `/metrics` | Real counters (jobs, render time, samples) |
| GET | `/openapi.json` | OpenAPI 3 spec |

Errors use the shape `{"error": {"code", "message", "details"}}`, for example `validation_error`, `workload_too_large`, `cuda_unavailable`, `queue_full`, `rate_limited`, `worker_unavailable` or `timeout`.

## Tests

```bash
python3 -m unittest discover -s tests -v     # API (uses tests/fake_renderer.py test double)
cd web && npm run typecheck && npm test && npm run build
```

`tests/fake_renderer.py` reports its device as `TEST-DOUBLE (not a GPU)` and is never deployed. The real CUDA path is only verified on a GPU host (see the checklist below).

## GPU verification checklist (first deploy)

1. `docker run --gpus all crt-worker ./bin/crt_headless --info` lists your GPU.
2. `curl <worker>/api/v1/health` → `"status":"ok"`.
3. `POST /api/v1/render {"scene":"spheres-sky","samples":16}`, poll until `completed`, then download `/image`.
4. Repeat with `cornell-bunny`, check the image orientation and colours, and check `result.sceneBuildMs` for the bunny BVH build time.

## Troubleshooting

- `cuda_unavailable` / `cudaErrorNoDevice`: the container wasn't started with `--gpus all`, or the host driver is too old for CUDA 12.5.
- `cudaErrorInsufficientDriver`: upgrade the host driver or rebuild with an older `nvidia/cuda` base image.
- Device `new` returns null or there's an illegal address during scene build: raise `CRT_DEVICE_HEAP_MB`.
- `cudaErrorLaunchOutOfResources` or a stack overflow: raise `CRT_DEVICE_STACK_BYTES`.
- UI shows "API unreachable": the API is asleep (Render free tier), the URL is wrong, or the API's `CRT_CORS_ORIGINS` doesn't include your site's origin.
