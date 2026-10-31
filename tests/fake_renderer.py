#!/usr/bin/env python3
"""TEST DOUBLE ONLY - never deployed.

Speaks the same stdout protocol as crt_headless so the API's job handling,
validation, cancellation, timeouts and error paths can be tested on machines
without an NVIDIA GPU. It writes a tiny solid-colour PNG and reports the
device name "TEST-DOUBLE (not a GPU)" so it can never be mistaken for a real
CUDA render. Behaviour is controlled with FAKE_* environment variables.
"""
import json
import os
import struct
import sys
import time
import zlib


def emit(o):
    print(json.dumps(o), flush=True)


def png(path, w, h):
    raw = b"".join(b"\x00" + b"\x40\x80\xc0" * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def main(argv):
    if "--list-scenes" in argv:
        emit({"event": "scenes", "scenes": [
            {"id": "spheres-sky", "name": "Three Spheres", "description": "", "heroObject": "centre sphere",
             "skyByDefault": True, "defaultWidth": 96, "defaultHeight": 54, "requiredAssets": [],
             "camera": {"position": [13, 2, 3], "target": [0, 0.8, 0], "fov": 20, "aperture": 0}},
            {"id": "needs-assets", "name": "Needs assets", "description": "", "heroObject": "x",
             "skyByDefault": False, "defaultWidth": 64, "defaultHeight": 64,
             "requiredAssets": ["models/definitely-missing.obj"],
             "camera": {"position": [0, 1, 4], "target": [0, 1, 0], "fov": 37, "aperture": 0}}]})
        return 0
    if "--info" in argv:
        if os.environ.get("FAKE_NO_GPU") == "1":
            emit({"event": "info", "runtimeVersion": 12050, "driverVersion": 0, "cudaAvailable": False,
                  "deviceCount": 0, "error": "cudaErrorNoDevice: no CUDA-capable device is detected"})
            return 2
        emit({"event": "info", "runtimeVersion": 12050, "driverVersion": 12050, "cudaAvailable": True,
              "deviceCount": 1, "devices": [{"index": 0, "name": "TEST-DOUBLE (not a GPU)", "computeCapability": "0.0"}]})
        return 0

    args = dict(zip(argv[::2], argv[1::2])) if len(argv) % 2 == 0 else {}
    w, h, spp = int(args.get("--width", 32)), int(args.get("--height", 32)), int(args.get("--spp", 4))
    out, preview = args.get("--out"), args.get("--preview")
    with open(os.environ.get("FAKE_ARGS_LOG", os.devnull), "a") as f:
        f.write(json.dumps(argv) + "\n")
    if os.environ.get("FAKE_FAIL") == "1":
        emit({"event": "error", "code": "render_failed", "message": "simulated device failure"})
        return 4
    emit({"event": "device", "name": "TEST-DOUBLE (not a GPU)", "computeCapability": "0.0"})
    emit({"event": "stage", "stage": "building_scene"})
    emit({"event": "scene", "buildMs": 1.0, "meshes": 0, "triangles": 0, "objects": 4, "materials": 4})
    emit({"event": "stage", "stage": "rendering", "samplesPerPass": 1})
    delay = float(os.environ.get("FAKE_PASS_DELAY", "0"))
    t0 = time.time()
    for s in range(1, spp + 1):
        time.sleep(delay)
        emit({"event": "progress", "samples": s, "totalSamples": spp, "elapsedMs": (time.time() - t0) * 1000})
        if preview and s == 1 and spp > 1:
            png(preview, w, h)
            emit({"event": "preview", "samples": s})
    if os.environ.get("FAKE_NO_OUTPUT") != "1":
        png(out, w, h)
    emit({"event": "done", "backend": "cuda", "device": "TEST-DOUBLE (not a GPU)", "width": w, "height": h,
          "samples": spp, "renderMs": (time.time() - t0) * 1000, "samplesPerSecond": 0})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
