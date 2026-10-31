"""API tests (worker + gateway). Uses tests/fake_renderer.py, a clearly-labelled
test double, because CI machines have no NVIDIA GPU. These tests verify the
API's behaviour - they do NOT verify CUDA rendering.

Run:  python3 -m unittest discover -s tests -v
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from server.config import Config  # noqa: E402
from server.gateway import GatewayApp, GatewayHandler  # noqa: E402
from server.http_base import Server  # noqa: E402
from server.worker import WorkerApp, WorkerHandler  # noqa: E402

FAKE = os.path.join(ROOT, "tests", "fake_renderer.py")


def start(handler, app_cls, cfg):
    srv = Server(("127.0.0.1", 0), handler, cfg, app_cls(cfg))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def call(base, method, path, body=None, headers=None, raw=False):
    h = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(base + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            payload = r.read()
            return r.status, (payload if raw else json.loads(payload or b"null")), r.headers
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            return e.code, json.loads(payload), e.headers
        except ValueError:
            return e.code, payload, e.headers


def wait_job(base, job_id, until=("completed", "failed", "cancelled"), timeout=15, headers=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s, j, _ = call(base, "GET", f"/api/v1/render/{job_id}", headers=headers)
        if j["status"] in until:
            return j
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not reach {until}")


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cfg = Config()
        cfg.renderer_bin = FAKE
        cfg.assets_dir = cls.tmp
        cfg.jobs_dir = os.path.join(cls.tmp, "jobs")
        cfg.cors_origins = ["https://app.example.com"]
        cfg.rate_limit_per_min = 1000
        cfg.max_pixel_samples = 5e6
        cfg.gpu_info_ttl_sec = 0
        cls.cfg = cfg
        cls.srv, cls.base = start(WorkerHandler, WorkerApp, cfg)

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        for k in ("FAKE_NO_GPU", "FAKE_FAIL", "FAKE_PASS_DELAY", "FAKE_NO_OUTPUT"):
            os.environ.pop(k, None)

    def test_health_and_gpu(self):
        s, h, _ = call(self.base, "GET", "/api/v1/health")
        self.assertEqual(s, 200)
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["gpu"]["available"])
        s, g, _ = call(self.base, "GET", "/api/v1/gpu")
        self.assertEqual(g["devices"][0]["name"], "TEST-DOUBLE (not a GPU)")

    def test_no_gpu_is_reported_honestly(self):
        os.environ["FAKE_NO_GPU"] = "1"
        s, h, _ = call(self.base, "GET", "/api/v1/health")
        self.assertEqual(h["status"], "degraded")
        self.assertFalse(h["gpu"]["available"])
        self.assertIn("no CUDA-capable device", h["gpu"]["error"])
        s, e, _ = call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 2})
        self.assertEqual(s, 503)
        self.assertEqual(e["error"]["code"], "cuda_unavailable")

    def test_capabilities_and_scenes(self):
        s, c, _ = call(self.base, "GET", "/api/v1/capabilities")
        self.assertEqual(c["backend"], "cuda")
        self.assertFalse(c["cpuFallback"])
        s, sc, _ = call(self.base, "GET", "/api/v1/scenes")
        by_id = {x["id"]: x for x in sc["scenes"]}
        self.assertTrue(by_id["spheres-sky"]["available"])
        self.assertFalse(by_id["needs-assets"]["available"])

    def test_full_render_flow(self):
        s, job, hdr = call(self.base, "POST", "/api/v1/render",
                           {"scene": "spheres-sky", "width": 40, "height": 20, "samples": 3, "heroMaterial": "metal",
                            "camera": {"position": [1, 2, 3], "target": [0, 0, 0], "fov": 30}})
        self.assertEqual(s, 202, job)
        self.assertEqual(job["status"], "queued")
        self.assertEqual(hdr["Location"], f"/api/v1/render/{job['id']}")
        j = wait_job(self.base, job["id"])
        self.assertEqual(j["status"], "completed", j)
        self.assertEqual(j["progress"]["samples"], 3)
        self.assertEqual(j["backend"], "cuda")
        s, img, h = call(self.base, "GET", j["links"]["image"], raw=True)
        self.assertEqual(s, 200)
        self.assertEqual(h["Content-Type"], "image/png")
        self.assertTrue(img.startswith(b"\x89PNG"))

    def test_validation(self):
        bad = [
            ({"scene": "nope"}, "validation_error"),
            ({"scene": "spheres-sky", "width": 5}, "validation_error"),
            ({"scene": "spheres-sky", "samples": 0}, "validation_error"),
            ({"scene": "spheres-sky", "samples": 1.5}, "validation_error"),
            ({"scene": "spheres-sky", "bounces": 999}, "validation_error"),
            ({"scene": "spheres-sky", "heroMaterial": "gold"}, "validation_error"),
            ({"scene": "spheres-sky", "evil": "; rm -rf /"}, "validation_error"),
            ({"scene": "spheres-sky", "camera": {"position": [0, 0, 0], "target": [0, 0, 0]}}, "validation_error"),
            ({"scene": "spheres-sky", "camera": {"fov": 500}}, "validation_error"),
            ({"scene": "spheres-sky", "width": 2048, "height": 2048, "samples": 4096}, "workload_too_large"),
        ]
        for body, code in bad:
            s, e, _ = call(self.base, "POST", "/api/v1/render", body)
            self.assertEqual(s, 400, body)
            self.assertEqual(e["error"]["code"], code, body)
        s, e, _ = call(self.base, "POST", "/api/v1/render", {"scene": "needs-assets"})
        self.assertEqual((s, e["error"]["code"]), (409, "scene_unavailable"))

    def test_bad_requests(self):
        req = urllib.request.Request(self.base + "/api/v1/render", data=b"{not json", method="POST",
                                     headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 400)
        req = urllib.request.Request(self.base + "/api/v1/render", data=b"{}", method="POST",
                                     headers={"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 415)
        s, e, _ = call(self.base, "GET", "/api/v1/render/" + "0" * 32)
        self.assertEqual(s, 404)
        s, e, _ = call(self.base, "GET", "/api/v1/render/../../etc/passwd")
        self.assertEqual(s, 404)
        s, e, _ = call(self.base, "DELETE", "/api/v1/health")
        self.assertEqual(s, 405)

    def test_cancel_running_and_queued(self):
        os.environ["FAKE_PASS_DELAY"] = "0.2"
        _, a, _ = call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 50})
        _, b, _ = call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 50})
        wait_job(self.base, a["id"], until=("running",))
        s, jb, _ = call(self.base, "GET", f"/api/v1/render/{b['id']}")
        self.assertEqual(jb["status"], "queued")
        self.assertEqual(jb["queuePosition"], 1)
        s, cb, _ = call(self.base, "DELETE", f"/api/v1/render/{b['id']}")
        self.assertEqual(cb["status"], "cancelled")
        s, ca, _ = call(self.base, "DELETE", f"/api/v1/render/{a['id']}")
        self.assertEqual(s, 200)
        ja = wait_job(self.base, a["id"])
        self.assertEqual(ja["status"], "cancelled")
        s, e, _ = call(self.base, "DELETE", f"/api/v1/render/{a['id']}")
        self.assertEqual((s, e["error"]["code"]), (409, "job_finished"))
        s, e, _ = call(self.base, "GET", f"/api/v1/render/{a['id']}/image")
        self.assertEqual(s, 409)

    def test_preview(self):
        os.environ["FAKE_PASS_DELAY"] = "0.1"
        _, a, _ = call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 10})
        t0 = time.time()
        while time.time() - t0 < 5:
            _, j, _ = call(self.base, "GET", f"/api/v1/render/{a['id']}")
            if j["links"]["preview"]:
                break
            time.sleep(0.05)
        s, img, h = call(self.base, "GET", f"/api/v1/render/{a['id']}/preview", raw=True)
        self.assertEqual(s, 200)
        self.assertTrue(img.startswith(b"\x89PNG"))
        wait_job(self.base, a["id"])

    def test_renderer_failure_and_invalid_output(self):
        os.environ["FAKE_FAIL"] = "1"
        _, a, _ = call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 2})
        j = wait_job(self.base, a["id"])
        self.assertEqual(j["status"], "failed")
        self.assertEqual(j["error"]["message"], "simulated device failure")
        os.environ.pop("FAKE_FAIL")
        os.environ["FAKE_NO_OUTPUT"] = "1"
        _, a, _ = call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 2})
        j = wait_job(self.base, a["id"])
        self.assertEqual((j["status"], j["error"]["code"]), ("failed", "invalid_output"))

    def test_timeout(self):
        os.environ["FAKE_PASS_DELAY"] = "0.3"
        old = self.cfg.job_timeout_sec
        self.cfg.job_timeout_sec = 1
        try:
            _, a, _ = call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 50})
            j = wait_job(self.base, a["id"])
            self.assertEqual((j["status"], j["error"]["code"]), ("failed", "timeout"))
        finally:
            self.cfg.job_timeout_sec = old

    def test_cors(self):
        s, _, h = call(self.base, "GET", "/api/v1/health", headers={"Origin": "https://app.example.com"})
        self.assertEqual(h["Access-Control-Allow-Origin"], "https://app.example.com")
        s, _, h = call(self.base, "GET", "/api/v1/health", headers={"Origin": "https://evil.example"})
        self.assertIsNone(h.get("Access-Control-Allow-Origin"))
        req = urllib.request.Request(self.base + "/api/v1/render", method="OPTIONS",
                                     headers={"Origin": "https://app.example.com", "Access-Control-Request-Method": "POST"})
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.status, 204)
            self.assertIn("POST", r.headers["Access-Control-Allow-Methods"])

    def test_metrics(self):
        s, m, _ = call(self.base, "GET", "/api/v1/metrics")
        self.assertEqual(s, 200)
        for k in ("submitted", "completed", "failed", "cancelled", "uptimeSec", "queue"):
            self.assertIn(k, m)

    def test_openapi(self):
        s, o, _ = call(self.base, "GET", "/api/v1/openapi.json")
        self.assertEqual(o["openapi"], "3.0.3")
        self.assertIn("/api/v1/render/{jobId}/image", o["paths"])


class TokenAndRateLimitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        cfg = Config()
        cfg.renderer_bin = FAKE
        cfg.assets_dir = self.tmp
        cfg.jobs_dir = os.path.join(self.tmp, "jobs")
        cfg.worker_token = "s3cret-token"
        cfg.rate_limit_per_min = 2
        self.srv, self.base = start(WorkerHandler, WorkerApp, cfg)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_token_and_rate_limit(self):
        s, e, _ = call(self.base, "GET", "/api/v1/scenes")
        self.assertEqual(s, 401)
        s, _, _ = call(self.base, "GET", "/api/v1/health")  # health stays public
        self.assertEqual(s, 200)
        auth = {"Authorization": "Bearer s3cret-token"}
        s, _, _ = call(self.base, "GET", "/api/v1/scenes", headers=auth)
        self.assertEqual(s, 200)
        codes = [call(self.base, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 1}, auth)[0] for _ in range(3)]
        self.assertEqual(codes, [202, 202, 429])


class GatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.pop("FAKE_NO_GPU", None)
        cls.tmp = tempfile.mkdtemp()
        wcfg = Config()
        wcfg.renderer_bin = FAKE
        wcfg.assets_dir = cls.tmp
        wcfg.jobs_dir = os.path.join(cls.tmp, "jobs")
        wcfg.worker_token = "tok"
        wcfg.trust_proxy = True
        cls.wsrv, wbase = start(WorkerHandler, WorkerApp, wcfg)
        gcfg = Config()
        gcfg.mode = "gateway"
        gcfg.worker_url = wbase
        gcfg.worker_token = "tok"
        cls.gsrv, cls.gbase = start(GatewayHandler, GatewayApp, gcfg)
        dcfg = Config()
        dcfg.mode = "gateway"
        dcfg.worker_url = "http://127.0.0.1:9"  # nothing listens here
        dcfg.worker_timeout_sec = 2
        cls.dsrv, cls.dbase = start(GatewayHandler, GatewayApp, dcfg)

    @classmethod
    def tearDownClass(cls):
        for s in (cls.wsrv, cls.gsrv, cls.dsrv):
            s.shutdown()
            s.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_proxied_render(self):
        s, h, _ = call(self.gbase, "GET", "/api/v1/health")
        self.assertEqual((h["mode"], h["status"], h["worker"]["reachable"]), ("gateway", "ok", True))
        s, job, _ = call(self.gbase, "POST", "/api/v1/render", {"scene": "spheres-sky", "samples": 2})
        self.assertEqual(s, 202, job)
        j = wait_job(self.gbase, job["id"])
        self.assertEqual(j["status"], "completed")
        s, img, h = call(self.gbase, "GET", f"/api/v1/render/{job['id']}/image", raw=True)
        self.assertEqual((s, h["Content-Type"]), (200, "image/png"))
        s, e, _ = call(self.gbase, "POST", "/api/v1/render", {"scene": "spheres-sky", "width": 1})
        self.assertEqual((s, e["error"]["code"]), (400, "validation_error"))  # worker's error relayed

    def test_worker_unavailable(self):
        s, h, _ = call(self.dbase, "GET", "/api/v1/health")
        self.assertEqual(s, 200)
        self.assertEqual(h["status"], "degraded")
        self.assertFalse(h["gpu"]["available"])
        self.assertFalse(h["worker"]["reachable"])
        s, e, _ = call(self.dbase, "GET", "/api/v1/gpu")
        self.assertEqual((s, e["error"]["code"]), (503, "worker_unavailable"))
        s, e, _ = call(self.dbase, "POST", "/api/v1/render", {"scene": "spheres-sky"})
        self.assertEqual((s, e["error"]["code"]), (503, "worker_unavailable"))


if __name__ == "__main__":
    unittest.main()
