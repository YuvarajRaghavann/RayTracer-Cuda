"""Gateway mode: public API (e.g. on Render, which has no GPUs) that forwards
requests to the CUDA worker over HTTPS with a shared bearer token.

The gateway never renders anything itself and never invents GPU data: every
GPU/scene/job response is the worker's response, passed through verbatim.
"""
import json
import logging
import time
import urllib.error
import urllib.request

from .http_base import API_PREFIX, VERSION, ApiError, BaseHandler
from .openapi import OPENAPI

log = logging.getLogger("crt.gateway")

ID = r"([0-9a-f]{32})"
PASS_HEADERS = ("Content-Type", "Content-Disposition", "Location", "Retry-After")


class GatewayApp:
    def __init__(self, cfg):
        self.cfg = cfg
        self.started = time.time()
        self.forwarded = 0
        self.worker_errors = 0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


_opener = urllib.request.build_opener(_NoRedirect)


class GatewayHandler(BaseHandler):
    ROUTES = [
        ("GET", API_PREFIX + r"/health", "h_health", False),
        ("GET", API_PREFIX + r"/openapi.json", "h_openapi", False),
        ("GET", API_PREFIX + r"/gpu", "h_proxy", False),
        ("GET", API_PREFIX + r"/capabilities", "h_proxy", False),
        ("GET", API_PREFIX + r"/scenes", "h_proxy", False),
        ("POST", API_PREFIX + r"/render", "h_submit", False),
        ("GET", API_PREFIX + r"/render/" + ID, "h_proxy", False),
        ("DELETE", API_PREFIX + r"/render/" + ID, "h_proxy", False),
        ("GET", API_PREFIX + r"/render/" + ID + r"/image", "h_proxy", False),
        ("GET", API_PREFIX + r"/render/" + ID + r"/preview", "h_proxy", False),
        ("GET", API_PREFIX + r"/metrics", "h_metrics", False),
        ("GET", r"/", "h_root", False),
    ]

    @property
    def app(self) -> GatewayApp:
        return self.server.app

    def _forward(self, method, path, body=None, timeout=None):
        url = self.cfg.worker_url + path
        headers = {"Accept": "application/json, image/png", "X-Forwarded-For": self.client_ip(),
                   "User-Agent": "crt-gateway/" + VERSION}
        if self.cfg.worker_token:
            headers["Authorization"] = "Bearer " + self.cfg.worker_token
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            with _opener.open(req, timeout=timeout or self.cfg.worker_timeout_sec) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers
        except Exception as e:
            self.app.worker_errors += 1
            log.warning("worker unreachable: %s", type(e).__name__)
            raise ApiError(503, "worker_unavailable", "The CUDA rendering worker is unreachable",
                           {"reason": type(e).__name__})

    def _relay(self, status, data, headers):
        extra = {h: headers[h] for h in PASS_HEADERS if h in headers and h != "Content-Type"}
        self.send_bytes(status, data, headers.get("Content-Type", "application/octet-stream"), extra)

    def h_root(self):
        self.send_json(200, {"name": "CUDA Ray Tracer API", "mode": "gateway", "version": VERSION,
                             "health": API_PREFIX + "/health", "openapi": API_PREFIX + "/openapi.json"})

    def h_openapi(self):
        self.send_json(200, OPENAPI)

    def h_health(self):
        worker = {"reachable": False}
        try:
            status, data, _ = self._forward("GET", API_PREFIX + "/health", timeout=8)
            worker = {"reachable": status == 200, "httpStatus": status}
            if status == 200:
                worker.update(json.loads(data))
        except ApiError:
            pass
        except ValueError:
            worker["error"] = "worker returned invalid JSON"
        gpu_ok = bool(worker.get("reachable") and (worker.get("gpu") or {}).get("available"))
        self.send_json(200, {
            "status": "ok" if gpu_ok else "degraded",
            "mode": "gateway",
            "version": VERSION,
            "api": "ok",
            "gpu": (worker.get("gpu") if worker.get("reachable") else
                    {"available": False, "device": None, "error": "CUDA worker unreachable"}),
            "worker": {"reachable": worker.get("reachable", False), "status": worker.get("status"),
                       "queue": worker.get("queue")},
        })

    def h_proxy(self, *_):
        self.app.forwarded += 1
        self._relay(*self._forward(self.command if self.command != "HEAD" else "GET", self.path.split("?")[0]))

    def h_submit(self):
        self.enforce_rate_limit()  # gateway-side limit per real client IP
        body = self.read_json()  # validates size/content-type/JSON before forwarding
        self.app.forwarded += 1
        self._relay(*self._forward("POST", API_PREFIX + "/render", json.dumps(body).encode()))

    def h_metrics(self):
        worker = None
        try:
            status, data, _ = self._forward("GET", API_PREFIX + "/metrics", timeout=8)
            if status == 200:
                worker = json.loads(data)
        except (ApiError, ValueError):
            pass
        self.send_json(200, {"gateway": {"uptimeSec": round(time.time() - self.app.started, 1),
                                         "forwardedRequests": self.app.forwarded,
                                         "workerErrors": self.app.worker_errors},
                             "worker": worker})
