#!/usr/bin/env bash
# Fetches the third-party headers and the bunny model that are not committed
# to the repository (vendor/ and large models are git-ignored).
#
#   CudaRayTracer/vendor/tinyObjLoader/tiny_obj_loader.h   (MIT, tinyobjloader)
#   CudaRayTracer/vendor/stb_image/stb_image_write.h       (public domain / MIT, stb)
#   CudaRayTracer/scenes/models/bunny.obj                  (Stanford bunny, via alecjacobson/common-3d-test-models)
#
# Uses `git clone` only, so it works anywhere git can reach github.com.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="$ROOT/CudaRayTracer/vendor"
MODELS="$ROOT/CudaRayTracer/scenes/models"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$VENDOR/tinyObjLoader" "$VENDOR/stb_image" "$MODELS"

if [ ! -f "$VENDOR/tinyObjLoader/tiny_obj_loader.h" ]; then
  git clone -q --depth 1 --branch v2.0.0rc13 https://github.com/tinyobjloader/tinyobjloader.git "$TMP/tol"
  cp "$TMP/tol/tiny_obj_loader.h" "$VENDOR/tinyObjLoader/"
fi

if [ ! -f "$VENDOR/stb_image/stb_image_write.h" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/nothings/stb.git "$TMP/stb"
  git -C "$TMP/stb" sparse-checkout set --no-cone /stb_image_write.h
  cp "$TMP/stb/stb_image_write.h" "$VENDOR/stb_image/"
fi

if [ ! -f "$MODELS/bunny.obj" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/alecjacobson/common-3d-test-models.git "$TMP/c3d"
  git -C "$TMP/c3d" sparse-checkout set --no-cone /data/stanford-bunny.obj
  cp "$TMP/c3d/data/stanford-bunny.obj" "$MODELS/bunny.obj"
fi

# Cornell boxes are generated (committed too, but regenerate if missing).
if [ ! -f "$MODELS/CornellBox-Original.obj" ]; then
  python3 "$ROOT/scripts/gen_cornell.py"
fi

echo "Assets ready:"
ls -la "$VENDOR/tinyObjLoader" "$VENDOR/stb_image" "$MODELS"
