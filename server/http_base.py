"""Small, dependency-free HTTP plumbing shared by worker and gateway modes."""
import hmac
import json
import logging
import re
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("crt")

API_PREFIX = "/api/v1"
MAX_BODY_BYTES = 16 * 1024
VERSION = "1.0.0"


class ApiError(Exception):
    def __init__(self, status, code, message, details=None):
        super().__init__(message)
        self.status, self.code, self.message, self.details = status, code, message, details


class RateLimiter:
    """Sliding-window limiter keyed by client IP."""

    def __init__(self, per_minute):
        self.per_minute = per_minute
        self._hits = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key):
        if self.per_minute <= 0:
            return True, 0
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False, int(60 - (now - q[0])) + 1
            q.append(now)
            if len(self._hits) > 10000:  # bound memory
                for k in [k for k, v in self._hits.items() if not v][:5000]:
                    del self._hits[k]
            return True, 0


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler_cls, config, app):
        super().__init__(addr, handler_cls)
        self.config = config
        self.app = app
        self.rate_limiter = RateLimiter(config.rate_limit_per_min)


class BaseHandler(BaseHTTPRequestHandler):
    server_version = "CudaRayTracerAPI/" + VERSION
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 30  # socket timeout for slow clients

    # routes: list of (method, regex, handler_name, auth_required)
    ROUTES = []

    # ---------------------------------------------------------------- utils
    @property
    def cfg(self):
        return self.server.config

    def log_message(self, fmt, *args):  # route through logging, never log headers (tokens)
        log.info("%s %s", self.client_ip(), fmt % args)

    def client_ip(self):
        if self.cfg.trust_proxy:
            fwd = self.headers.get("X-Forwarded-For", "")
            if fwd:
                return fwd.split(",")[0].strip()
        return self.client_address[0]

    def _cors_headers(self):
        origin = self.headers.get("Origin")
        allowed = self.cfg.cors_origins
        if not origin:
            return {}
        if "*" in allowed:
            return {"Access-Control-Allow-Origin": "*"}
        if origin.rstrip("/") in allowed:
            return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        return {}

    def send_bytes(self, status, body, content_type, extra_headers=None):
        self.send_response(status)
        headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        }
        headers.update(self._cors_headers())
        if extra_headers:
            headers.update(extra_headers)
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status, obj, extra_headers=None):
        self.send_bytes(status, json.dumps(obj, separators=(",", ":")).encode(), "application/json; charset=utf-8", extra_headers)

    def send_error_json(self, err: ApiError, extra_headers=None):
        payload = {"error": {"code": err.code, "message": err.message}}
        if err.details is not None:
            payload["error"]["details"] = err.details
        self.send_json(err.status, payload, extra_headers)

    def read_json(self):
        length = self.headers.get("Content-Length")
        if length is None:
            raise ApiError(411, "length_required", "Content-Length header is required")
        try:
            n = int(length)
        except ValueError:
            raise ApiError(400, "bad_request", "Invalid Content-Length")
        if n > MAX_BODY_BYTES:
            raise ApiError(413, "payload_too_large", f"Request body must be at most {MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(n) if n else b""
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise ApiError(415, "unsupported_media_type", "Content-Type must be application/json")
        try:
            return json.loads(raw or b"{}")
        except (ValueError, UnicodeDecodeError):
            raise ApiError(400, "invalid_json", "Request body is not valid JSON")

    def check_token(self):
        token = self.cfg.worker_token
        if not token:
            return
        auth = self.headers.get("Authorization", "")
        supplied = auth[7:] if auth.startswith("Bearer ") else ""
        if not hmac.compare_digest(supplied.encode(), token.encode()):
            raise ApiError(401, "unauthorized", "Missing or invalid bearer token")

    # ---------------------------------------------------------------- dispatch
    def do_OPTIONS(self):
        headers = {
            "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
            "Access-Control-Max-Age": "600",
        }
        self.send_bytes(204, b"", "text/plain", headers)

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _dispatch(self, method):
        path = self.path.split("?", 1)[0]
        if len(path) > 256:
            return self.send_error_json(ApiError(414, "uri_too_long", "Path too long"))
        try:
            matched_path = False
            for m, pattern, name, auth in self.ROUTES:
                mo = re.fullmatch(pattern, path)
                if not mo:
                    continue
                matched_path = True
                if m != method:
                    continue
                if auth:
                    self.check_token()
                return getattr(self, name)(*mo.groups())
            if matched_path:
                raise ApiError(405, "method_not_allowed", f"{method} is not allowed on {path}")
            raise ApiError(404, "not_found", f"No route for {path}")
        except ApiError as e:
            extra = {"Retry-After": str(e.details["retryAfterSec"])} if e.status == 429 and e.details else None
            self.send_error_json(e, extra)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:  # never leak stack traces to clients
            log.exception("Unhandled error on %s %s", method, path)
            try:
                self.send_error_json(ApiError(500, "internal_error", "Internal server error"))
            except Exception:
                pass

    def enforce_rate_limit(self):
        ok, retry = self.server.rate_limiter.check(self.client_ip())
        if not ok:
            raise ApiError(429, "rate_limited", "Too many render requests; please wait before submitting again",
                           {"retryAfterSec": retry})
