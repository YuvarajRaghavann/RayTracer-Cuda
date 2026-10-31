"""Worker mode: runs the real CUDA renderer (crt_headless) as one process per job."""
import json
import logging
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque

from .http_base import API_PREFIX, VERSION, ApiError, BaseHandler
from .openapi import OPENAPI

log = logging.getLogger("crt.worker")

HERO_MATERIALS = ["default", "diffuse", "metal", "glass"]
TERMINAL = ("completed", "failed", "cancelled")


def _now():
    return time.time()


def _iso(t):
    return None if t is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


# ---------------------------------------------------------------------- renderer
class Renderer:
    """Thin wrapper around the crt_headless binary. Never fabricates GPU data:
    everything reported comes from the binary's own CUDA queries."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._gpu = None
        self._gpu_at = 0.0
        self._scenes = None
        self._lock = threading.Lock()

    def binary_found(self):
        b = self.cfg.renderer_bin
        return os.path.isfile(b) and os.access(b, os.X_OK)

    def _run_json(self, args, timeout=30):
        out = subprocess.run([self.cfg.renderer_bin, *args], capture_output=True, text=True, timeout=timeout)
        for line in out.stdout.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line), out.returncode
                except ValueError:
                    continue
        raise RuntimeError(f"renderer produced no JSON (exit {out.returncode}): {out.stderr.strip()[:300]}")

    def gpu_info(self, force=False):
        with self._lock:
            if not force and self._gpu and _now() - self._gpu_at < self.cfg.gpu_info_ttl_sec:
                return self._gpu
            if not self.binary_found():
                info = {"cudaAvailable": False, "deviceCount": 0, "devices": [],
                        "error": f"Renderer binary not found or not executable at {self.cfg.renderer_bin}"}
            else:
                try:
                    data, _ = self._run_json(["--info"], timeout=30)
                    data.pop("event", None)
                    info = data
                except Exception as e:  # report honestly
                    info = {"cudaAvailable": False, "deviceCount": 0, "devices": [], "error": f"GPU query failed: {e}"}
            info["checkedAt"] = _iso(_now())
            info["source"] = "crt_headless --info (CUDA runtime API on this worker)"
            self._gpu, self._gpu_at = info, _now()
            return info

    def scenes(self):
        with self._lock:
            if self._scenes is None and self.binary_found():
                try:
                    data, _ = self._run_json(["--list-scenes"], timeout=15)
                    self._scenes = data.get("scenes", [])
                except Exception as e:
                    log.error("could not list scenes: %s", e)
            scenes = [dict(s) for s in (self._scenes or [])]
        for s in scenes:
            missing = [a for a in s.get("requiredAssets", []) if not os.path.isfile(os.path.join(self.cfg.assets_dir, a))]
            s["available"] = not missing
            if missing:
                s["missingAssets"] = missing
        return scenes


# ---------------------------------------------------------------------- validation
def _num(v, name, lo, hi, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)):
        raise ApiError(400, "validation_error", f"'{name}' must be a number")
    if integer and (not float(v).is_integer()):
        raise ApiError(400, "validation_error", f"'{name}' must be an integer")
    if v < lo or v > hi:
        raise ApiError(400, "validation_error", f"'{name}' must be between {lo} and {hi}")
    return int(v) if integer else float(v)


def _vec3(v, name):
    if not isinstance(v, list) or len(v) != 3:
        raise ApiError(400, "validation_error", f"'{name}' must be an array of 3 numbers")
    return [_num(x, f"{name}[{i}]", -1000, 1000) for i, x in enumerate(v)]


ALLOWED_KEYS = {"scene", "width", "height", "samples", "bounces", "sky", "heroMaterial", "camera", "seed"}
ALLOWED_CAMERA_KEYS = {"position", "target", "fov", "aperture", "focusDistance"}


def validate_render_request(body, cfg, scenes):
    if not isinstance(body, dict):
        raise ApiError(400, "validation_error", "Request body must be a JSON object")
    unknown = set(body) - ALLOWED_KEYS
    if unknown:
        raise ApiError(400, "validation_error", f"Unknown field(s): {', '.join(sorted(unknown))}")
    scene_id = body.get("scene")
    scene = next((s for s in scenes if s["id"] == scene_id), None)
    if not isinstance(scene_id, str) or scene is None:
        raise ApiError(400, "validation_error", "'scene' must be one of: " + ", ".join(s["id"] for s in scenes) if scenes else
                       "No scenes are available on this worker")
    if not scene.get("available", True):
        raise ApiError(409, "scene_unavailable", f"Scene '{scene_id}' is missing assets on this worker",
                       {"missingAssets": scene.get("missingAssets", [])})
    req = {
        "scene": scene_id,
        "width": _num(body.get("width", scene.get("defaultWidth", 640)), "width", 16, cfg.max_dim, True),
        "height": _num(body.get("height", scene.get("defaultHeight", 640)), "height", 16, cfg.max_dim, True),
        "samples": _num(body.get("samples", 64), "samples", 1, cfg.max_spp, True),
        "bounces": _num(body.get("bounces", 20), "bounces", 1, cfg.max_bounces, True),
        "heroMaterial": body.get("heroMaterial", "default"),
        "sky": body.get("sky", None),
        "seed": _num(body.get("seed", 1337), "seed", 0, 2**31 - 1, True),
        "camera": None,
    }
    if req["heroMaterial"] not in HERO_MATERIALS:
        raise ApiError(400, "validation_error", "'heroMaterial' must be one of: " + ", ".join(HERO_MATERIALS))
    if req["sky"] is not None and not isinstance(req["sky"], bool):
        raise ApiError(400, "validation_error", "'sky' must be a boolean or null")
    budget = req["width"] * req["height"] * req["samples"]
    if budget > cfg.max_pixel_samples:
        raise ApiError(400, "workload_too_large",
                       f"width x height x samples = {budget:,} exceeds this worker's budget of {int(cfg.max_pixel_samples):,}",
                       {"requested": budget, "limit": int(cfg.max_pixel_samples)})
    cam = body.get("camera")
    if cam is not None:
        if not isinstance(cam, dict):
            raise ApiError(400, "validation_error", "'camera' must be an object")
        unknown = set(cam) - ALLOWED_CAMERA_KEYS
        if unknown:
            raise ApiError(400, "validation_error", f"Unknown camera field(s): {', '.join(sorted(unknown))}")
        c = {}
        if "position" in cam or "target" in cam:
            if not ("position" in cam and "target" in cam):
                raise ApiError(400, "validation_error", "camera.position and camera.target must be given together")
            c["position"] = _vec3(cam["position"], "camera.position")
            c["target"] = _vec3(cam["target"], "camera.target")
            if sum((a - b) ** 2 for a, b in zip(c["position"], c["target"])) < 1e-8:
                raise ApiError(400, "validation_error", "camera.position and camera.target must differ")
        if "fov" in cam:
            c["fov"] = _num(cam["fov"], "camera.fov", 5, 120)
        if "aperture" in cam:
            c["aperture"] = _num(cam["aperture"], "camera.aperture", 0, 2)
        if "focusDistance" in cam:
            c["focusDistance"] = _num(cam["focusDistance"], "camera.focusDistance", 0.05, 1000)
        req["camera"] = c or None
    return req


def build_args(req, cfg, out_path, preview_path):
    a = ["--scene", req["scene"], "--width", str(req["width"]), "--height", str(req["height"]),
         "--spp", str(req["samples"]), "--bounces", str(req["bounces"]), "--hero", req["heroMaterial"],
         "--seed", str(req["seed"]), "--assets", cfg.assets_dir, "--out", out_path,
         "--preview", preview_path, "--preview-interval", str(cfg.preview_interval_sec)]
    if req["sky"] is not None:
        a += ["--sky", "1" if req["sky"] else "0"]
    cam = req.get("camera") or {}
    if "position" in cam:
        a += ["--camera", ",".join(repr(float(x)) for x in cam["position"] + cam["target"])]
    if "fov" in cam:
        a += ["--fov", repr(cam["fov"])]
    if "aperture" in cam:
        a += ["--aperture", repr(cam["aperture"])]
    if "focusDistance" in cam:
        a += ["--focus", repr(cam["focusDistance"])]
    return a


# ---------------------------------------------------------------------- jobs
class Job:
    def __init__(self, req, client):
        self.id = uuid.uuid4().hex
        self.request = req
        self.client = client
        self.status = "queued"
        self.stage = "queued"
        self.samples_done = 0
        self.created = _now()
        self.started = None
        self.finished = None
        self.result = None
        self.error = None
        self.device = None
        self.scene_stats = None
        self.preview_samples = 0
        self.cancel_requested = False
        self.proc = None
        self.dir = None

    def to_dict(self, queue_position=None):
        total = self.request["samples"]
        d = {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "request": self.request,
            "progress": {"samples": self.samples_done, "totalSamples": total,
                         "fraction": round(self.samples_done / total, 4) if total else 0.0},
            "createdAt": _iso(self.created),
            "startedAt": _iso(self.started),
            "finishedAt": _iso(self.finished),
            "elapsedMs": round(((self.finished or _now()) - self.started) * 1000, 1) if self.started else 0,
            "backend": "cuda",
            "device": self.device,
            "scene": self.scene_stats,
            "result": self.result,
            "error": self.error,
            "links": {
                "self": f"{API_PREFIX}/render/{self.id}",
                "image": f"{API_PREFIX}/render/{self.id}/image" if self.status == "completed" else None,
                "preview": f"{API_PREFIX}/render/{self.id}/preview" if self.preview_samples else None,
            },
        }
        if self.preview_samples:
            d["previewSamples"] = self.preview_samples
        if queue_position is not None:
            d["queuePosition"] = queue_position
        return d


class JobManager:
    def __init__(self, cfg, renderer):
        self.cfg = cfg
        self.renderer = renderer
        self.jobs = {}
        self.queue = deque()
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.running = None
        self.started_at = _now()
        self.metrics = {"submitted": 0, "completed": 0, "failed": 0, "cancelled": 0, "rejected": 0,
                        "totalRenderMs": 0.0, "totalSamplesRendered": 0, "totalPixelSamples": 0,
                        "lastRenderMs": None, "lastSamplesPerSecond": None}
        os.makedirs(cfg.jobs_dir, exist_ok=True)
        threading.Thread(target=self._loop, name="render-loop", daemon=True).start()
        threading.Thread(target=self._janitor, name="janitor", daemon=True).start()

    # ---- public
    def submit(self, req, client):
        with self.lock:
            if len(self.queue) >= self.cfg.max_queue:
                self.metrics["rejected"] += 1
                raise ApiError(503, "queue_full", "The render queue is full; try again shortly",
                               {"retryAfterSec": 30})
            job = Job(req, client)
            self.jobs[job.id] = job
            self.queue.append(job)
            self.metrics["submitted"] += 1
            self.cv.notify_all()
            return job.to_dict(self._position(job))

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "No such render job (it may have expired)")
            return job, job.to_dict(self._position(job))

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "No such render job (it may have expired)")
            if job.status in TERMINAL:
                raise ApiError(409, "job_finished", f"Job is already {job.status}")
            job.cancel_requested = True
            if job.status == "queued":
                try:
                    self.queue.remove(job)
                except ValueError:
                    pass
                self._finish(job, "cancelled", stage="cancelled")
            proc = job.proc
        if proc and proc.poll() is None:
            proc.terminate()  # renderer exits; the loop marks the job cancelled
        with self.lock:
            return job.to_dict()

    def counts(self):
        with self.lock:
            return {"queued": len(self.queue), "running": 1 if self.running else 0, "stored": len(self.jobs)}

    def metrics_snapshot(self):
        with self.lock:
            m = dict(self.metrics)
            done = m["completed"]
            m["averageRenderMs"] = round(m["totalRenderMs"] / done, 1) if done else None
            m["uptimeSec"] = round(_now() - self.started_at, 1)
            m["queue"] = {"queued": len(self.queue), "running": 1 if self.running else 0}
            return m

    # ---- internals
    def _position(self, job):
        if job.status != "queued":
            return None
        try:
            return list(self.queue).index(job) + 1
        except ValueError:
            return None

    def _finish(self, job, status, stage=None, error=None):
        job.status = status
        job.stage = stage or status
        job.finished = _now()
        if error:
            job.error = error
        self.metrics[{"completed": "completed", "failed": "failed", "cancelled": "cancelled"}[status]] += 1

    def _loop(self):
        while True:
            with self.lock:
                while not self.queue:
                    self.cv.wait()
                job = self.queue.popleft()
                self.running = job
            try:
                self._run(job)
            except Exception as e:  # pragma: no cover - defensive
                log.exception("job %s crashed", job.id)
                with self.lock:
                    if job.status not in TERMINAL:
                        self._finish(job, "failed", error={"code": "internal_error", "message": str(e)})
            finally:
                with self.lock:
                    self.running = None
                    job.proc = None

    def _run(self, job):
        job_dir = os.path.join(self.cfg.jobs_dir, job.id)
        os.makedirs(job_dir, exist_ok=True)
        out_path = os.path.join(job_dir, "render.png")
        preview_path = os.path.join(job_dir, "preview.png")
        with self.lock:
            if job.cancel_requested:
                return
            job.dir = job_dir
            job.status, job.stage, job.started = "running", "starting", _now()

        if not self.renderer.binary_found():
            with self.lock:
                self._finish(job, "failed", error={"code": "renderer_missing",
                                                   "message": "The CUDA renderer binary is not installed on this worker"})
            return

        args = [self.cfg.renderer_bin, *build_args(job.request, self.cfg, out_path, preview_path)]
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        with self.lock:
            job.proc = proc
            if job.cancel_requested:
                proc.terminate()

        stderr_tail = deque(maxlen=20)
        t_err = threading.Thread(target=lambda: [stderr_tail.append(l.rstrip()) for l in proc.stderr], daemon=True)
        t_err.start()
        timed_out = threading.Event()

        def on_timeout():
            timed_out.set()
            proc.kill()

        timer = threading.Timer(self.cfg.job_timeout_sec, on_timeout)
        timer.daemon = True
        timer.start()

        last_error, done_event = None, None
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                kind = ev.get("event")
                with self.lock:
                    if kind == "stage":
                        job.stage = ev.get("stage", job.stage)
                    elif kind == "device":
                        job.device = {"name": ev.get("name"), "computeCapability": ev.get("computeCapability")}
                    elif kind == "scene":
                        job.scene_stats = {k: ev.get(k) for k in ("buildMs", "meshes", "triangles", "objects", "materials")}
                    elif kind == "progress":
                        job.samples_done = int(ev.get("samples", job.samples_done))
                    elif kind == "preview":
                        job.preview_samples = int(ev.get("samples", 0))
                    elif kind == "done":
                        done_event = ev
                    elif kind == "error":
                        last_error = ev
            rc = proc.wait()
        finally:
            timer.cancel()
            t_err.join(timeout=2)
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()
                except Exception:
                    pass

        with self.lock:
            if job.cancel_requested:
                self._finish(job, "cancelled", stage="cancelled")
            elif rc == 0 and done_event and os.path.isfile(out_path) and _is_png(out_path):
                done_event.pop("event", None)
                job.result = done_event
                job.samples_done = done_event.get("samples", job.samples_done)
                job.device = job.device or {"name": done_event.get("device")}
                self._finish(job, "completed", stage="completed")
                self.metrics["totalRenderMs"] += float(done_event.get("renderMs", 0))
                self.metrics["totalSamplesRendered"] += int(done_event.get("samples", 0))
                self.metrics["totalPixelSamples"] += int(done_event.get("samples", 0)) * job.request["width"] * job.request["height"]
                self.metrics["lastRenderMs"] = done_event.get("renderMs")
                self.metrics["lastSamplesPerSecond"] = done_event.get("samplesPerSecond")
            elif timed_out.is_set():
                self._finish(job, "failed", error={"code": "timeout",
                                                   "message": f"Render exceeded the {self.cfg.job_timeout_sec}s limit"})
            elif rc == 0:
                self._finish(job, "failed", error={"code": "invalid_output", "exitCode": rc,
                                                   "message": "Renderer exited successfully but did not produce a valid PNG"})
            else:
                msg = (last_error or {}).get("message") or \
                    (f"Renderer exited with code {rc}" + (f": {stderr_tail[-1]}" if stderr_tail else ""))
                self._finish(job, "failed", error={"code": (last_error or {}).get("code", "render_failed"),
                                                   "message": msg, "exitCode": rc})
        log.info("job %s finished: %s", job.id, job.status)

    def _janitor(self):
        while True:
            time.sleep(60)
            self.cleanup()

    def cleanup(self):
        cutoff = _now() - self.cfg.job_ttl_sec
        with self.lock:
            finished = sorted((j for j in self.jobs.values() if j.status in TERMINAL), key=lambda j: j.finished or 0)
            expired = [j for j in finished if (j.finished or 0) < cutoff]
            overflow = max(0, len(self.jobs) - self.cfg.max_jobs_kept)
            expired += [j for j in finished if j not in expired][:overflow]
            for j in expired:
                self.jobs.pop(j.id, None)
        for j in expired:
            if j.dir:
                shutil.rmtree(j.dir, ignore_errors=True)


def _is_png(path):
    try:
        with open(path, "rb") as f:
            return f.read(8) == b"\x89PNG\r\n\x1a\n"
    except OSError:
        return False


# ---------------------------------------------------------------------- HTTP
class WorkerApp:
    def __init__(self, cfg):
        self.cfg = cfg
        self.renderer = Renderer(cfg)
        self.jobs = JobManager(cfg, renderer=self.renderer)


ID = r"([0-9a-f]{32})"


class WorkerHandler(BaseHandler):
    ROUTES = [
        ("GET", API_PREFIX + r"/health", "h_health", False),
        ("GET", API_PREFIX + r"/gpu", "h_gpu", True),
        ("GET", API_PREFIX + r"/capabilities", "h_capabilities", True),
        ("GET", API_PREFIX + r"/scenes", "h_scenes", True),
        ("POST", API_PREFIX + r"/render", "h_render_submit", True),
        ("GET", API_PREFIX + r"/render/" + ID, "h_render_status", True),
        ("DELETE", API_PREFIX + r"/render/" + ID, "h_render_cancel", True),
        ("GET", API_PREFIX + r"/render/" + ID + r"/image", "h_render_image", True),
        ("GET", API_PREFIX + r"/render/" + ID + r"/preview", "h_render_preview", True),
        ("GET", API_PREFIX + r"/metrics", "h_metrics", True),
        ("GET", API_PREFIX + r"/openapi.json", "h_openapi", False),
        ("GET", r"/", "h_root", False),
    ]

    @property
    def app(self) -> WorkerApp:
        return self.server.app

    def h_root(self):
        self.send_json(200, {"name": "CUDA Ray Tracer API", "mode": "worker", "version": VERSION,
                             "health": API_PREFIX + "/health", "openapi": API_PREFIX + "/openapi.json"})

    def h_health(self):
        gpu = self.app.renderer.gpu_info()
        dev = (gpu.get("devices") or [{}])[0] if gpu.get("cudaAvailable") else None
        ok = bool(gpu.get("cudaAvailable"))
        self.send_json(200, {
            "status": "ok" if ok else "degraded",
            "mode": "worker",
            "version": VERSION,
            "api": "ok",
            "gpu": {"available": ok, "device": dev.get("name") if dev else None,
                    "error": None if ok else gpu.get("error")},
            "renderer": {"binaryFound": self.app.renderer.binary_found()},
            "queue": self.app.jobs.counts(),
        })

    def h_gpu(self):
        self.send_json(200, self.app.renderer.gpu_info(force="refresh=1" in self.path))

    def h_capabilities(self):
        c = self.cfg
        gpu = self.app.renderer.gpu_info()
        self.send_json(200, {
            "backend": "cuda",
            "cpuFallback": False,
            "cudaAvailable": bool(gpu.get("cudaAvailable")),
            "imageFormats": ["png"],
            "heroMaterials": HERO_MATERIALS,
            "limits": {"minDimension": 16, "maxDimension": c.max_dim, "maxSamples": c.max_spp,
                       "maxBounces": c.max_bounces, "maxPixelSamples": int(c.max_pixel_samples),
                       "maxQueue": c.max_queue, "jobTimeoutSec": c.job_timeout_sec,
                       "jobTtlSec": c.job_ttl_sec, "rateLimitPerMinute": c.rate_limit_per_min},
            "features": {"progressiveRendering": True, "progressReporting": True, "previews": True,
                         "cancellation": True, "camera": True, "depthOfField": True, "skyToggle": True,
                         "materials": ["lambertian", "metal", "dielectric", "diffuseLight"],
                         "acceleration": "BVH (scene level + per-mesh SAH)"},
        })

    def h_scenes(self):
        self.send_json(200, {"scenes": self.app.renderer.scenes()})

    def h_render_submit(self):
        self.enforce_rate_limit()
        body = self.read_json()
        scenes = self.app.renderer.scenes()
        req = validate_render_request(body, self.cfg, scenes)
        gpu = self.app.renderer.gpu_info()
        if not gpu.get("cudaAvailable"):
            raise ApiError(503, "cuda_unavailable", "No CUDA GPU is available on this worker; render not started",
                           {"reason": gpu.get("error")})
        job = self.app.jobs.submit(req, self.client_ip())
        self.send_json(202, job, {"Location": job["links"]["self"]})

    def h_render_status(self, job_id):
        _, d = self.app.jobs.get(job_id)
        self.send_json(200, d)

    def h_render_cancel(self, job_id):
        self.send_json(200, self.app.jobs.cancel(job_id))

    def _send_file(self, path, name):
        with open(path, "rb") as f:
            data = f.read()
        self.send_bytes(200, data, "image/png", {"Content-Disposition": f'inline; filename="{name}"'})

    def h_render_image(self, job_id):
        job, _ = self.app.jobs.get(job_id)
        if job.status != "completed":
            raise ApiError(409, "not_ready", f"Image not available: job is {job.status}")
        path = os.path.join(job.dir, "render.png")
        if not os.path.isfile(path):
            raise ApiError(410, "image_expired", "The rendered image is no longer available")
        self._send_file(path, f"crt-{job.request['scene']}-{job_id[:8]}.png")

    def h_render_preview(self, job_id):
        job, _ = self.app.jobs.get(job_id)
        path = os.path.join(job.dir or "", "preview.png")
        if job.status == "completed":
            path = os.path.join(job.dir, "render.png")
        if not job.dir or not os.path.isfile(path):
            raise ApiError(404, "no_preview", "No preview has been produced yet")
        self._send_file(path, f"preview-{job_id[:8]}.png")

    def h_metrics(self):
        self.send_json(200, self.app.jobs.metrics_snapshot())

    def h_openapi(self):
        self.send_json(200, OPENAPI)
