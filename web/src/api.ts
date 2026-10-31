// Typed client for the CUDA Ray Tracer API.

export interface ApiErrorBody {
  error: { code: string; message: string; details?: Record<string, unknown> };
}

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public details?: Record<string, unknown>) {
    super(message);
  }
}

export interface GpuDevice {
  index: number;
  name: string;
  computeCapability: string;
  multiprocessors?: number;
  totalMemoryBytes?: number;
  freeMemoryBytes?: number;
  clockRateKHz?: number;
  kernelExecTimeoutEnabled?: boolean;
}

export interface GpuInfo {
  cudaAvailable: boolean;
  deviceCount: number;
  devices?: GpuDevice[];
  runtimeVersion?: number;
  driverVersion?: number;
  error?: string;
  checkedAt?: string;
}

export interface Health {
  status: "ok" | "degraded";
  mode: "worker" | "gateway";
  version: string;
  gpu: { available: boolean; device: string | null; error?: string | null };
  worker?: { reachable: boolean };
  queue?: { queued: number; running: number };
}

export interface SceneCamera { position: number[]; target: number[]; fov: number; aperture: number }

export interface Scene {
  id: string;
  name: string;
  description: string;
  heroObject: string;
  skyByDefault: boolean;
  defaultWidth: number;
  defaultHeight: number;
  camera: SceneCamera;
  available: boolean;
  missingAssets?: string[];
}

export interface Capabilities {
  backend: string;
  cpuFallback: boolean;
  cudaAvailable: boolean;
  heroMaterials: string[];
  imageFormats: string[];
  limits: {
    minDimension: number; maxDimension: number; maxSamples: number; maxBounces: number;
    maxPixelSamples: number; maxQueue: number; jobTimeoutSec: number; jobTtlSec: number; rateLimitPerMinute: number;
  };
  features: Record<string, unknown>;
}

export interface RenderRequest {
  scene: string;
  width: number;
  height: number;
  samples: number;
  bounces: number;
  sky: boolean | null;
  heroMaterial: string;
  seed: number;
  camera?: { position?: number[]; target?: number[]; fov?: number; aperture?: number; focusDistance?: number };
}

export interface RenderResult {
  backend: string; device: string; computeCapability?: string; width: number; height: number; samples: number;
  bounces: number; samplesPerPass?: number; sceneBuildMs?: number; renderMs: number; gpuKernelMs?: number; totalMs?: number;
  samplesPerSecond?: number; triangles?: number; objects?: number; deviceMemoryUsedBytes?: number; deviceMemoryTotalBytes?: number;
}

export interface Job {
  id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  request: RenderRequest;
  progress: { samples: number; totalSamples: number; fraction: number };
  createdAt: string;
  startedAt: string | null;
  finishedAt: string | null;
  elapsedMs: number;
  backend: string;
  device: { name: string; computeCapability?: string } | null;
  scene: { buildMs: number; meshes: number; triangles: number; objects: number; materials: number } | null;
  result: RenderResult | null;
  error: { code: string; message: string } | null;
  links: { self: string; image: string | null; preview: string | null };
  queuePosition?: number;
  previewSamples?: number;
}

export class ApiClient {
  constructor(public readonly baseUrl: string) {}

  url(path: string): string {
    return this.baseUrl + path;
  }

  private async request<T>(method: string, path: string, body?: unknown, timeoutMs = 15000): Promise<T> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    let res: Response;
    try {
      res = await fetch(this.url(path), {
        method,
        headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: ctrl.signal,
      });
    } catch (e) {
      const aborted = (e as Error).name === "AbortError";
      throw new ApiError(0, aborted ? "timeout" : "network_error",
        aborted ? "The API did not respond in time" : "Could not reach the API (network error or CORS)");
    } finally {
      clearTimeout(timer);
    }
    const text = await res.text();
    let data: unknown = null;
    try { data = text ? JSON.parse(text) : null; } catch { /* non-JSON */ }
    if (!res.ok) {
      const err = (data as ApiErrorBody | null)?.error;
      throw new ApiError(res.status, err?.code ?? "http_" + res.status, err?.message ?? `HTTP ${res.status}`, err?.details);
    }
    return data as T;
  }

  health() { return this.request<Health>("GET", "/api/v1/health", undefined, 12000); }
  gpu(refresh = false) { return this.request<GpuInfo>("GET", "/api/v1/gpu" + (refresh ? "?refresh=1" : "")); }
  capabilities() { return this.request<Capabilities>("GET", "/api/v1/capabilities"); }
  scenes() { return this.request<{ scenes: Scene[] }>("GET", "/api/v1/scenes"); }
  submit(req: RenderRequest) { return this.request<Job>("POST", "/api/v1/render", req, 20000); }
  job(id: string) { return this.request<Job>("GET", `/api/v1/render/${id}`); }
  cancel(id: string) { return this.request<Job>("DELETE", `/api/v1/render/${id}`); }
}
