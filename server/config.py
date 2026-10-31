"""Configuration from environment variables (no secrets are ever logged)."""
import os
import tempfile
from dataclasses import dataclass, field


def _int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        raise SystemExit(f"Environment variable {name} must be an integer")


def _float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        raise SystemExit(f"Environment variable {name} must be a number")


@dataclass
class Config:
    mode: str = "worker"                 # "worker" (runs the CUDA renderer) or "gateway" (proxies to a worker)
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list = field(default_factory=lambda: ["*"])
    trust_proxy: bool = False            # honour X-Forwarded-For (enable behind Render / a reverse proxy)
    rate_limit_per_min: int = 10         # render submissions per client IP per minute (0 = off)

    # worker
    renderer_bin: str = "build/crt_headless"
    assets_dir: str = "CudaRayTracer/scenes"
    jobs_dir: str = os.path.join(tempfile.gettempdir(), "crt-jobs")
    worker_token: str = ""               # if set, all non-health endpoints require "Authorization: Bearer <token>"
    max_queue: int = 8
    job_timeout_sec: int = 900
    job_ttl_sec: int = 3600
    max_jobs_kept: int = 200
    max_dim: int = 2048
    max_spp: int = 4096
    max_bounces: int = 50
    max_pixel_samples: float = 1.5e9     # width * height * spp budget per job
    preview_interval_sec: float = 1.5
    gpu_info_ttl_sec: int = 30

    # gateway
    worker_url: str = ""
    worker_timeout_sec: float = 20.0

    @classmethod
    def from_env(cls):
        c = cls()
        c.mode = os.environ.get("CRT_MODE", c.mode).strip().lower()
        if c.mode not in ("worker", "gateway"):
            raise SystemExit("CRT_MODE must be 'worker' or 'gateway'")
        c.host = os.environ.get("HOST", c.host)
        c.port = _int("PORT", c.port)
        origins = os.environ.get("CRT_CORS_ORIGINS", "*")
        c.cors_origins = [o.strip().rstrip("/") for o in origins.split(",") if o.strip()]
        c.trust_proxy = os.environ.get("CRT_TRUST_PROXY", "0") == "1"
        c.rate_limit_per_min = _int("CRT_RATE_LIMIT_PER_MIN", c.rate_limit_per_min)
        c.renderer_bin = os.environ.get("CRT_RENDERER_BIN", c.renderer_bin)
        c.assets_dir = os.environ.get("CRT_ASSETS_DIR", c.assets_dir)
        c.jobs_dir = os.environ.get("CRT_JOBS_DIR", c.jobs_dir)
        c.worker_token = os.environ.get("CRT_WORKER_TOKEN", "")
        c.max_queue = _int("CRT_MAX_QUEUE", c.max_queue)
        c.job_timeout_sec = _int("CRT_JOB_TIMEOUT_SEC", c.job_timeout_sec)
        c.job_ttl_sec = _int("CRT_JOB_TTL_SEC", c.job_ttl_sec)
        c.max_jobs_kept = _int("CRT_MAX_JOBS_KEPT", c.max_jobs_kept)
        c.max_dim = min(_int("CRT_MAX_DIM", c.max_dim), 2048)   # renderer hard limit
        c.max_spp = min(_int("CRT_MAX_SPP", c.max_spp), 8192)   # renderer hard limit
        c.max_bounces = min(_int("CRT_MAX_BOUNCES", c.max_bounces), 64)
        c.max_pixel_samples = _float("CRT_MAX_PIXEL_SAMPLES", c.max_pixel_samples)
        c.preview_interval_sec = _float("CRT_PREVIEW_INTERVAL_SEC", c.preview_interval_sec)
        c.gpu_info_ttl_sec = _int("CRT_GPU_INFO_TTL_SEC", c.gpu_info_ttl_sec)
        c.worker_url = os.environ.get("CRT_WORKER_URL", "").rstrip("/")
        c.worker_timeout_sec = _float("CRT_WORKER_TIMEOUT_SEC", c.worker_timeout_sec)
        if c.mode == "gateway":
            if not c.worker_url:
                raise SystemExit("CRT_WORKER_URL is required in gateway mode")
            if not c.worker_url.startswith(("https://", "http://")):
                raise SystemExit("CRT_WORKER_URL must be an http(s) URL")
        return c
