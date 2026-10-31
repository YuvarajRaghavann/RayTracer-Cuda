"""OpenAPI 3.0 description of the public API (served at /api/v1/openapi.json)."""

_err = {"$ref": "#/components/schemas/Error"}


def _resp(desc, schema=None, ctype="application/json"):
    r = {"description": desc}
    if schema is not None:
        r["content"] = {ctype: {"schema": schema}}
    return r


_job = {"$ref": "#/components/schemas/Job"}
_id = [{"name": "jobId", "in": "path", "required": True, "schema": {"type": "string", "pattern": "^[0-9a-f]{32}$"}}]

OPENAPI = {
    "openapi": "3.0.3",
    "info": {"title": "CUDA Ray Tracer API", "version": "1.0.0",
             "description": "Submit path-tracing jobs to a real NVIDIA CUDA renderer. There is no CPU fallback: "
                            "when no GPU is available, render submissions return 503 cuda_unavailable."},
    "paths": {
        "/api/v1/health": {"get": {"summary": "API and GPU worker health", "responses": {"200": _resp("Health report")}}},
        "/api/v1/gpu": {"get": {"summary": "Verified GPU / CUDA information from the worker",
                                "responses": {"200": _resp("GPU info (cudaAvailable=false when none)")}}},
        "/api/v1/capabilities": {"get": {"summary": "Limits, formats and features", "responses": {"200": _resp("Capabilities")}}},
        "/api/v1/scenes": {"get": {"summary": "Scenes the renderer can build", "responses": {"200": _resp("Scene list")}}},
        "/api/v1/render": {"post": {
            "summary": "Submit an asynchronous render job",
            "requestBody": {"required": True, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/RenderRequest"}}}},
            "responses": {"202": _resp("Job accepted", _job), "400": _resp("Validation error", _err),
                          "409": _resp("Scene unavailable", _err), "429": _resp("Rate limited", _err),
                          "503": _resp("Queue full / CUDA unavailable / worker unreachable", _err)}}},
        "/api/v1/render/{jobId}": {
            "get": {"summary": "Job status and progress", "parameters": _id,
                    "responses": {"200": _resp("Job", _job), "404": _resp("Unknown job", _err)}},
            "delete": {"summary": "Cancel a queued or running job (terminates the renderer process)", "parameters": _id,
                       "responses": {"200": _resp("Cancelled job", _job), "409": _resp("Already finished", _err)}}},
        "/api/v1/render/{jobId}/image": {"get": {"summary": "Final PNG", "parameters": _id,
                                                 "responses": {"200": _resp("PNG image", {"type": "string", "format": "binary"}, "image/png"),
                                                               "409": _resp("Not ready", _err)}}},
        "/api/v1/render/{jobId}/preview": {"get": {"summary": "Latest progressive preview PNG", "parameters": _id,
                                                   "responses": {"200": _resp("PNG image", {"type": "string", "format": "binary"}, "image/png"),
                                                                 "404": _resp("No preview yet", _err)}}},
        "/api/v1/metrics": {"get": {"summary": "Real service counters", "responses": {"200": _resp("Metrics")}}},
    },
    "components": {"schemas": {
        "Error": {"type": "object", "properties": {"error": {"type": "object", "properties": {
            "code": {"type": "string"}, "message": {"type": "string"}, "details": {"type": "object"}}}}},
        "RenderRequest": {"type": "object", "required": ["scene"], "additionalProperties": False, "properties": {
            "scene": {"type": "string"},
            "width": {"type": "integer", "minimum": 16, "maximum": 2048},
            "height": {"type": "integer", "minimum": 16, "maximum": 2048},
            "samples": {"type": "integer", "minimum": 1, "maximum": 4096, "default": 64},
            "bounces": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
            "sky": {"type": "boolean", "nullable": True, "description": "null = scene default"},
            "heroMaterial": {"type": "string", "enum": ["default", "diffuse", "metal", "glass"]},
            "seed": {"type": "integer", "minimum": 0},
            "camera": {"type": "object", "additionalProperties": False, "properties": {
                "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "target": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "fov": {"type": "number", "minimum": 5, "maximum": 120},
                "aperture": {"type": "number", "minimum": 0, "maximum": 2},
                "focusDistance": {"type": "number", "minimum": 0.05}}}}},
        "Job": {"type": "object", "properties": {
            "id": {"type": "string"},
            "status": {"type": "string", "enum": ["queued", "running", "completed", "failed", "cancelled"]},
            "stage": {"type": "string"},
            "progress": {"type": "object"},
            "backend": {"type": "string", "enum": ["cuda"]},
            "device": {"type": "object", "nullable": True},
            "result": {"type": "object", "nullable": True},
            "error": {"type": "object", "nullable": True},
            "links": {"type": "object"}}},
    }},
}
