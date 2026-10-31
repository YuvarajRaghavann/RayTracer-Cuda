import { ApiClient, ApiError, Capabilities, GpuInfo, Health, Job, RenderRequest, Scene } from "./api.js";

declare global {
  interface Window { CRT_CONFIG?: { apiBaseUrl?: string | null; buildTime?: string } }
}

// ------------------------------------------------------------------ helpers
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const SPP_STEPS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];
const HISTORY_KEY = "crt.history.v1";
const ACTIVE_JOB_KEY = "crt.activeJob.v1";

function esc(s: unknown): string {
  return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!));
}
function fmtMs(ms?: number | null): string {
  if (ms == null || !isFinite(ms)) return "—";
  return ms < 1000 ? `${ms.toFixed(0)} ms` : ms < 60000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.floor(ms / 60000)}m ${((ms % 60000) / 1000).toFixed(0)}s`;
}
function fmtBytes(b?: number): string {
  if (b == null) return "Unavailable";
  return b >= 1 << 30 ? `${(b / (1 << 30)).toFixed(1)} GiB` : `${(b / (1 << 20)).toFixed(0)} MiB`;
}
function fmtCudaVersion(v?: number): string {
  if (!v) return "Unavailable";
  return `${Math.floor(v / 1000)}.${Math.floor((v % 1000) / 10)}`;
}
function fmtNum(n?: number): string {
  if (n == null || !isFinite(n)) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " G";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + " M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + " k";
  return String(Math.round(n));
}
function kv(rows: [string, string, string?][]): string {
  return rows.map(([k, v, cls]) => `<dt>${esc(k)}</dt><dd class="${cls ?? ""}">${esc(v)}</dd>`).join("");
}
const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));

// ------------------------------------------------------------------ state
interface HistoryEntry {
  id: string; api: string; scene: string; sceneName: string; width: number; height: number; samples: number;
  status: Job["status"]; renderMs?: number; device?: string; finishedAt?: string | null; error?: string;
}

const state = {
  client: null as ApiClient | null,
  health: null as Health | null,
  gpu: null as GpuInfo | null,
  caps: null as Capabilities | null,
  scenes: [] as Scene[],
  scene: null as Scene | null,
  hero: "default",
  sky: "default",
  job: null as Job | null,
  polling: false,
  imageUrl: null as string | null,
  zoom: 0, // 0 = fit
  lastPreviewSamples: 0,
};

// ------------------------------------------------------------------ status / banner
function setPill(id: string, s: "ok" | "warn" | "bad" | "pending", text: string, title = text) {
  const el = $(id);
  el.dataset.state = s;
  el.title = title;
  el.querySelector("span")!.textContent = text;
}
function banner(html: string | null, kind: "warn" | "error" = "warn") {
  const b = $("banner");
  if (!html) { b.hidden = true; return; }
  b.innerHTML = html;
  b.dataset.kind = kind;
  b.hidden = false;
}
function formError(msg: string | null) {
  const e = $("form-error");
  e.hidden = !msg;
  e.textContent = msg ?? "";
}

// ------------------------------------------------------------------ connection
function resolveApiBase(): string | null {
  const raw = window.CRT_CONFIG?.apiBaseUrl?.trim();
  if (!raw) return null;
  try {
    const u = new URL(raw);
    if (u.protocol !== "https:" && u.protocol !== "http:") return null;
    return u.origin + u.pathname.replace(/\/+$/, "");
  } catch { return null; }
}

async function connect() {
  const base = resolveApiBase();
  $("api-url").textContent = base ? `API: ${base}` : "";
  if (!base) {
    setPill("pill-api", "bad", "API: not configured");
    setPill("pill-gpu", "bad", "GPU: unknown");
    banner(`<strong>No API configured.</strong> This build has no public API URL. Set <code>CRT_API_BASE_URL</code>
      (or <code>VITE_API_BASE_URL</code>) to your deployed API, e.g. in Netlify → Site settings → Environment variables, then rebuild.
      See the README section “Environment variables”.`, "error");
    $("gpu-info").innerHTML = kv([["Status", "Unavailable (no API)"]]);
    renderScenes();
    return;
  }
  state.client = new ApiClient(base);
  setPill("pill-api", "pending", "API: connecting…");
  try {
    const health = await state.client.health();
    state.health = health;
    setPill("pill-api", "ok", `API: online (${health.mode})`);
    if (health.mode === "gateway" && health.worker && !health.worker.reachable) {
      setPill("pill-gpu", "bad", "GPU worker: unreachable");
      banner("<strong>The GPU rendering worker is offline.</strong> The public API is up, but it cannot reach the CUDA worker, so renders can't run right now.");
    } else if (health.gpu.available) {
      setPill("pill-gpu", "ok", `GPU: ${health.gpu.device ?? "available"}`);
      banner(null);
    } else {
      setPill("pill-gpu", "bad", "GPU: unavailable", health.gpu.error ?? "");
      banner(`<strong>No CUDA GPU available on the worker.</strong> ${esc(health.gpu.error ?? "")} Rendering is disabled — there is no CPU fallback.`);
    }
  } catch (e) {
    const err = e as ApiError;
    setPill("pill-api", "bad", "API: unreachable", err.message);
    setPill("pill-gpu", "bad", "GPU: unknown");
    banner(`<strong>Cannot reach the API</strong> at <code>${esc(base)}</code>: ${esc(err.message)}. It may be starting up (free hosting tiers sleep when idle) — use ↻ to retry.`, "error");
    $("gpu-info").innerHTML = kv([["Status", "Unavailable"]]);
    renderScenes();
    updateRenderButton();
    return;
  }
  const [gpu, caps, scenes] = await Promise.allSettled([state.client.gpu(), state.client.capabilities(), state.client.scenes()]);
  if (gpu.status === "fulfilled") state.gpu = gpu.value;
  if (caps.status === "fulfilled") state.caps = caps.value;
  if (scenes.status === "fulfilled") state.scenes = scenes.value.scenes;
  renderGpu();
  applyLimits();
  renderScenes();
  updateRenderButton();
  resumeActiveJob();
}

function renderGpu() {
  const g = state.gpu;
  const box = $("gpu-info");
  if (!g) { box.innerHTML = kv([["Status", "Unavailable"]]); return; }
  if (!g.cudaAvailable) {
    box.innerHTML = kv([["CUDA", "Not available", "bad"], ["Reason", g.error ?? "Unknown", "bad"],
      ["Runtime", fmtCudaVersion(g.runtimeVersion)]]);
    return;
  }
  const d = g.devices?.[0];
  box.innerHTML = kv([
    ["CUDA", "Available", "good"],
    ["Device", d?.name ?? "Unavailable"],
    ["Compute cap.", d?.computeCapability ?? "Unavailable"],
    ["SMs", d?.multiprocessors != null ? String(d.multiprocessors) : "Unavailable"],
    ["VRAM total", fmtBytes(d?.totalMemoryBytes)],
    ["VRAM free", fmtBytes(d?.freeMemoryBytes)],
    ["CUDA runtime", fmtCudaVersion(g.runtimeVersion)],
    ["Driver (CUDA)", fmtCudaVersion(g.driverVersion)],
    ["Devices", String(g.deviceCount)],
    ["Backend", "CUDA (no CPU fallback)"],
  ]);
}

// ------------------------------------------------------------------ form
function applyLimits() {
  const l = state.caps?.limits;
  const w = $<HTMLInputElement>("in-width"), h = $<HTMLInputElement>("in-height");
  const maxDim = l?.maxDimension ?? 2048;
  w.max = h.max = String(maxDim);
  const maxSpp = l?.maxSamples ?? 4096;
  const idx = SPP_STEPS.filter(s => s <= maxSpp).length - 1;
  $<HTMLInputElement>("in-spp").max = String(idx);
  $<HTMLInputElement>("in-bounces").max = String(l?.maxBounces ?? 50);
  document.querySelectorAll<HTMLButtonElement>("#res-presets button").forEach(b => {
    b.disabled = Number(b.dataset.w) > maxDim || Number(b.dataset.h) > maxDim;
  });
  document.querySelectorAll<HTMLButtonElement>("#quality button").forEach(b => {
    b.disabled = Number(b.dataset.spp) > maxSpp;
  });
  if (state.caps) {
    document.querySelectorAll<HTMLButtonElement>("#hero button").forEach(b => {
      b.disabled = !state.caps!.heroMaterials.includes(b.dataset.v!);
    });
  }
}

function renderScenes() {
  const list = $("scene-list");
  if (!state.scenes.length) {
    list.innerHTML = `<p class="hint">${state.client ? "No scenes reported by the renderer." : "Scenes load from the API."}</p>`;
    return;
  }
  list.innerHTML = state.scenes.map(s => `
    <button type="button" class="scene-card" role="radio" data-id="${esc(s.id)}" aria-checked="false" ${s.available ? "" : "disabled"}>
      <strong>${esc(s.name)}</strong>
      <span>${esc(s.description)}</span>
      ${s.available ? "" : `<em class="tag">Unavailable on worker: missing ${esc((s.missingAssets ?? []).join(", "))}</em>`}
    </button>`).join("");
  list.querySelectorAll<HTMLButtonElement>(".scene-card").forEach(b => b.addEventListener("click", () => selectScene(b.dataset.id!)));
  if (state.scene && state.scenes.some(s => s.id === state.scene!.id && s.available)) {
    // keep the user's current selection and camera edits
    list.querySelectorAll<HTMLButtonElement>(".scene-card").forEach(b => b.setAttribute("aria-checked", String(b.dataset.id === state.scene!.id)));
    return;
  }
  let saved: string | null = null;
  try { saved = localStorage.getItem("crt.scene"); } catch { /* storage unavailable */ }
  const first = state.scenes.find(s => s.id === saved && s.available) ?? state.scenes.find(s => s.available);
  if (first) selectScene(first.id, true);
}

function selectScene(id: string, resetOutput = true) {
  const s = state.scenes.find(x => x.id === id);
  if (!s) return;
  state.scene = s;
  try { localStorage.setItem("crt.scene", id); } catch { /* storage unavailable */ }
  document.querySelectorAll<HTMLButtonElement>(".scene-card").forEach(b => b.setAttribute("aria-checked", String(b.dataset.id === id)));
  $("hero-object").textContent = s.heroObject ? `(${s.heroObject})` : "";
  const w = $<HTMLInputElement>("in-width"), h = $<HTMLInputElement>("in-height");
  if (resetOutput || !w.value) { w.value = String(s.defaultWidth); h.value = String(s.defaultHeight); }
  setCamera(s);
  validate();
}

function setCamera(s: Scene) {
  const [px, py, pz] = s.camera.position, [tx, ty, tz] = s.camera.target;
  const set = (id: string, v: number | string) => { $<HTMLInputElement>(id).value = String(v); };
  set("cam-px", px); set("cam-py", py); set("cam-pz", pz);
  set("cam-tx", tx); set("cam-ty", ty); set("cam-tz", tz);
  set("cam-fov", s.camera.fov); set("cam-ap", s.camera.aperture); set("cam-focus", "");
}

function setSegmented(groupId: string, value: string) {
  document.querySelectorAll<HTMLButtonElement>(`#${groupId} button`).forEach(b =>
    b.setAttribute("aria-checked", String((b.dataset.v ?? b.dataset.spp) === value)));
}

function sppValue(): number { return SPP_STEPS[Number($<HTMLInputElement>("in-spp").value)] ?? 64; }

function syncQualityPreset() {
  const spp = sppValue(), bounces = Number($<HTMLInputElement>("in-bounces").value);
  document.querySelectorAll<HTMLButtonElement>("#quality button").forEach(b =>
    b.setAttribute("aria-checked", String(Number(b.dataset.spp) === spp && Number(b.dataset.bounces) === bounces)));
  $("out-spp").textContent = String(spp);
  $("out-bounces").textContent = String(bounces);
}

function readNum(id: string): number | null {
  const v = $<HTMLInputElement>(id).value.trim();
  if (v === "") return null;
  const n = Number(v);
  return isFinite(n) ? n : NaN;
}

function buildRequest(): { req?: RenderRequest; error?: string; field?: string } {
  const l = state.caps?.limits;
  if (!state.scene) return { error: "Select a scene." };
  const width = readNum("in-width"), height = readNum("in-height");
  const maxDim = l?.maxDimension ?? 2048;
  for (const [n, v, id] of [["Width", width, "in-width"], ["Height", height, "in-height"]] as const) {
    if (v == null || !Number.isInteger(v) || v < 16 || v > maxDim) return { error: `${n} must be a whole number from 16 to ${maxDim}.`, field: id };
  }
  const samples = sppValue(), bounces = Number($<HTMLInputElement>("in-bounces").value);
  const budget = width! * height! * samples;
  if (l && budget > l.maxPixelSamples) {
    return { error: `This workload (${fmtNum(budget)} pixel-samples) exceeds the worker limit of ${fmtNum(l.maxPixelSamples)}. Lower the resolution or samples.` };
  }
  const pos = ["cam-px", "cam-py", "cam-pz"].map(readNum), tgt = ["cam-tx", "cam-ty", "cam-tz"].map(readNum);
  if ([...pos, ...tgt].some(v => v == null || isNaN(v as number) || Math.abs(v as number) > 1000)) {
    return { error: "Camera position and target need three numbers each (|value| ≤ 1000).", field: "cam-px" };
  }
  if (pos.every((v, i) => Math.abs((v as number) - (tgt[i] as number)) < 1e-4)) return { error: "Camera position and target must differ.", field: "cam-px" };
  const fov = readNum("cam-fov"), ap = readNum("cam-ap"), focus = readNum("cam-focus");
  if (fov == null || isNaN(fov) || fov < 5 || fov > 120) return { error: "FOV must be between 5° and 120°.", field: "cam-fov" };
  if (ap == null || isNaN(ap) || ap < 0 || ap > 2) return { error: "Aperture must be between 0 and 2.", field: "cam-ap" };
  if (focus != null && (isNaN(focus) || focus < 0.05 || focus > 1000)) return { error: "Focus distance must be between 0.05 and 1000 (or empty for auto).", field: "cam-focus" };
  const seed = readNum("in-seed");
  if (seed != null && (isNaN(seed) || !Number.isInteger(seed) || seed < 0 || seed > 2147483647)) return { error: "Seed must be a non-negative integer.", field: "in-seed" };
  const camera: RenderRequest["camera"] = { position: pos as number[], target: tgt as number[], fov, aperture: ap };
  if (focus != null) camera.focusDistance = focus;
  return {
    req: {
      scene: state.scene.id, width: width!, height: height!, samples, bounces,
      sky: state.sky === "default" ? null : state.sky === "on",
      heroMaterial: state.hero, seed: seed ?? 1337, camera,
    },
  };
}

function validate(): boolean {
  document.querySelectorAll("#controls input").forEach(i => i.removeAttribute("aria-invalid"));
  const { req, error, field } = buildRequest();
  if (field) $(field).setAttribute("aria-invalid", "true");
  const l = state.caps?.limits;
  if (req && l) {
    const b = req.width * req.height * req.samples;
    $("workload").textContent = `${fmtNum(b)} pixel-samples · worker budget ${fmtNum(l.maxPixelSamples)} (${Math.round((b / l.maxPixelSamples) * 100)}%)`;
  } else if (req) {
    $("workload").textContent = `${fmtNum(req.width * req.height * req.samples)} pixel-samples`;
  } else {
    $("workload").textContent = "";
  }
  formError(error && state.scene ? error : null);
  updateRenderButton();
  return !error;
}

function busy(): boolean { return !!state.job && (state.job.status === "queued" || state.job.status === "running"); }

function updateRenderButton() {
  const gpuOk = !!state.health && state.health.gpu.available && (state.health.mode !== "gateway" || !!state.health.worker?.reachable);
  const btn = $<HTMLButtonElement>("btn-render");
  btn.disabled = !state.client || !gpuOk || !state.scene || busy() || !buildRequest().req;
  btn.title = !state.client ? "API not configured" : !gpuOk ? "No CUDA GPU available" : busy() ? "A render is in progress" : "";
  $("btn-cancel").hidden = !busy();
}

// ------------------------------------------------------------------ rendering
async function submit(ev?: Event) {
  ev?.preventDefault();
  if (!state.client || busy()) return;
  if (!validate()) return;
  const { req } = buildRequest();
  if (!req) return;
  const btn = $<HTMLButtonElement>("btn-render");
  btn.disabled = true;
  formError(null);
  try {
    const job = await state.client.submit(req);
    startJob(job);
  } catch (e) {
    const err = e as ApiError;
    const retry = err.details?.retryAfterSec ? ` Try again in ${err.details.retryAfterSec}s.` : "";
    formError(`${err.message}${retry}`);
    if (err.code === "cuda_unavailable") connect();
  } finally {
    updateRenderButton();
  }
}

function startJob(job: Job) {
  state.job = job;
  state.lastPreviewSamples = 0;
  try { sessionStorage.setItem(ACTIVE_JOB_KEY, job.id); } catch { /* ignore */ }
  showProgress(job);
  updateRenderButton();
  poll(job.id);
}

async function resumeActiveJob() {
  let id: string | null = null;
  try { id = sessionStorage.getItem(ACTIVE_JOB_KEY); } catch { /* ignore */ }
  if (!id || !state.client || state.polling) return;
  try {
    const job = await state.client.job(id);
    if (job.status === "queued" || job.status === "running") startJob(job);
    else { sessionStorage.removeItem(ACTIVE_JOB_KEY); }
  } catch { try { sessionStorage.removeItem(ACTIVE_JOB_KEY); } catch { /* ignore */ } }
}

async function poll(id: string) {
  if (state.polling) return;
  state.polling = true;
  let failures = 0;
  try {
    while (state.job && state.job.id === id) {
      await sleep(state.job.status === "queued" ? 1200 : 700);
      try {
        const job = await state.client!.job(id);
        failures = 0;
        state.job = job;
        showProgress(job);
        if (job.status === "running" && job.links.preview && (job.previewSamples ?? 0) > state.lastPreviewSamples) {
          state.lastPreviewSamples = job.previewSamples ?? 0;
          loadImage(state.client!.url(job.links.preview) + `?s=${state.lastPreviewSamples}`, true);
        }
        if (job.status === "completed" || job.status === "failed" || job.status === "cancelled") {
          await finishJob(job);
          break;
        }
      } catch (e) {
        const err = e as ApiError;
        if (err.status === 404) {
          $("p-status").textContent = "Job lost";
          $("caption").textContent = "The worker no longer knows this job (it may have restarted). Please render again.";
          state.job = null;
          $("progress").hidden = true;
          break;
        }
        failures++;
        $("p-stage").textContent = `Connection problem (${err.message}) — retrying…`;
        await sleep(Math.min(8000, 500 * 2 ** failures));
        if (failures > 12) {
          $("caption").textContent = "Lost contact with the API while rendering. Reload the page to resume tracking this job.";
          break;
        }
      }
    }
  } finally {
    state.polling = false;
    updateRenderButton();
  }
}

const STAGE_LABEL: Record<string, string> = {
  queued: "Waiting in queue", starting: "Starting renderer", initializing_gpu: "Initialising CUDA",
  building_scene: "Loading meshes & building BVH on GPU", rendering: "Path tracing on GPU",
};

function showProgress(job: Job) {
  const p = $("progress");
  p.hidden = !(job.status === "queued" || job.status === "running");
  $("empty").hidden = true;
  const bar = $("p-bar"), fill = $("p-fill");
  const determinate = job.status === "running" && job.stage === "rendering" && job.progress.totalSamples > 0;
  bar.classList.toggle("indeterminate", !determinate);
  if (determinate) {
    const pct = Math.round(job.progress.fraction * 100);
    fill.style.width = pct + "%";
    bar.setAttribute("aria-valuenow", String(pct));
  } else {
    fill.style.width = "";
    bar.removeAttribute("aria-valuenow");
  }
  $("p-status").textContent = job.status === "queued" ? `Queued${job.queuePosition ? ` (#${job.queuePosition})` : ""}` : job.status === "running" ? (determinate ? `${Math.round(job.progress.fraction * 100)}%` : "Running") : job.status;
  $("p-elapsed").textContent = fmtMs(job.elapsedMs);
  $("p-stage").textContent = (STAGE_LABEL[job.stage] ?? job.stage) + (job.device?.name ? ` · ${job.device.name}` : "");
  $("p-samples").textContent = determinate ? `${job.progress.samples} / ${job.progress.totalSamples} spp` : "";
}

async function finishJob(job: Job) {
  try { sessionStorage.removeItem(ACTIVE_JOB_KEY); } catch { /* ignore */ }
  $("progress").hidden = true;
  addHistory(job);
  if (job.status === "completed" && job.links.image) {
    await loadImage(state.client!.url(job.links.image), false, `crt-${job.request.scene}-${job.id.slice(0, 8)}.png`);
    renderStats(job);
    $("caption").textContent = `${job.request.width}×${job.request.height} · ${job.result?.samples ?? job.request.samples} spp · rendered by CUDA on ${job.result?.device ?? job.device?.name ?? "GPU"} in ${fmtMs(job.result?.renderMs)}`;
  } else if (job.status === "failed") {
    $("caption").textContent = "";
    formError(`Render failed: ${job.error?.message ?? "unknown error"}${job.error?.code ? ` (${job.error.code})` : ""}`);
    if (!state.imageUrl) $("empty").hidden = false;
  } else if (job.status === "cancelled") {
    $("caption").textContent = `Render cancelled after ${job.progress.samples} of ${job.progress.totalSamples} samples.`;
  }
  state.job = job;
  updateRenderButton();
}

async function loadImage(url: string, isPreview: boolean, filename?: string) {
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    if (blob.type && blob.type !== "image/png") throw new Error("unexpected content type " + blob.type);
    const objUrl = URL.createObjectURL(blob);
    const img = $<HTMLImageElement>("img");
    await new Promise<void>((resolve, reject) => { img.onload = () => resolve(); img.onerror = () => reject(new Error("image decode failed")); img.src = objUrl; });
    if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
    state.imageUrl = objUrl;
    img.hidden = false;
    img.alt = isPreview ? "Progressive preview from the CUDA renderer" : "Final render from the CUDA renderer";
    $("empty").hidden = true;
    applyZoom();
    const dl = $<HTMLAnchorElement>("btn-download");
    if (!isPreview && filename) { dl.href = objUrl; dl.download = filename; dl.hidden = false; }
    else if (isPreview) { dl.hidden = true; $("caption").textContent = `Live preview · ${state.lastPreviewSamples} spp so far`; }
  } catch (e) {
    if (!isPreview) formError(`Could not load the rendered image: ${(e as Error).message}`);
  }
}

function renderStats(job: Job) {
  const r = job.result;
  if (!r) return;
  $("render-info").innerHTML = kv([
    ["Backend", r.backend === "cuda" ? "CUDA GPU" : r.backend, "good"],
    ["Device", r.device ?? "—"],
    ["Resolution", `${r.width ?? job.request.width}×${r.height ?? job.request.height}`],
    ["Samples/pixel", String(r.samples ?? job.request.samples)],
    ["Max bounces", String(r.bounces ?? job.request.bounces)],
    ["Render time", fmtMs(r.renderMs)],
    ["GPU kernel time", fmtMs(r.gpuKernelMs)],
    ["Scene + BVH build", fmtMs(r.sceneBuildMs)],
    ["Total job", fmtMs(r.totalMs)],
    ["Samples/sec", r.samplesPerSecond ? fmtNum(r.samplesPerSecond) : "—"],
    ["Triangles", r.triangles != null ? fmtNum(r.triangles) : "—"],
    ["VRAM in use", fmtBytes(r.deviceMemoryUsedBytes)],
  ]);
}

// ------------------------------------------------------------------ zoom
function applyZoom() {
  const vp = $("viewport"), img = $<HTMLImageElement>("img");
  vp.classList.toggle("fit", state.zoom === 0);
  vp.classList.toggle("pixelated", state.zoom >= 2);
  img.style.width = state.zoom === 0 || !img.naturalWidth ? "" : `${img.naturalWidth * state.zoom}px`;
  $("z-fit").setAttribute("aria-pressed", String(state.zoom === 0));
  $("zoom-level").textContent = state.zoom === 0 ? "fit" : `${Math.round(state.zoom * 100)}%`;
}
function zoomBy(f: number) {
  const img = $<HTMLImageElement>("img");
  if (!img.naturalWidth) return;
  const current = state.zoom || img.clientWidth / img.naturalWidth;
  state.zoom = Math.min(8, Math.max(0.1, current * f));
  applyZoom();
}

// ------------------------------------------------------------------ history
function loadHistory(): HistoryEntry[] {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); } catch { return []; }
}
function saveHistory(h: HistoryEntry[]) {
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(h.slice(0, 15))); } catch { /* ignore */ }
}
function addHistory(job: Job) {
  const h = loadHistory().filter(e => e.id !== job.id);
  h.unshift({
    id: job.id, api: state.client!.baseUrl, scene: job.request.scene,
    sceneName: state.scenes.find(s => s.id === job.request.scene)?.name ?? job.request.scene,
    width: job.request.width, height: job.request.height, samples: job.request.samples, status: job.status,
    renderMs: job.result?.renderMs, device: job.result?.device ?? job.device?.name, finishedAt: job.finishedAt,
    error: job.error?.message,
  });
  saveHistory(h);
  renderHistory();
}
function renderHistory() {
  const h = loadHistory();
  const ol = $("history");
  if (!h.length) { ol.innerHTML = `<li class="hint">Renders from this browser appear here (metadata only; images expire on the worker).</li>`; return; }
  ol.innerHTML = h.map(e => `
    <li>
      <div class="h-top"><strong>${esc(e.sceneName)}</strong><span class="h-status" data-s="${esc(e.status)}">${esc(e.status)}</span></div>
      <span class="hint mono">${e.width}×${e.height} · ${e.samples} spp${e.renderMs ? " · " + esc(fmtMs(e.renderMs)) : ""}</span>
      ${e.device ? `<span class="hint">${esc(e.device)}</span>` : ""}
      ${e.status === "completed" ? `<button type="button" data-id="${esc(e.id)}">View image</button>` : e.error ? `<span class="hint">${esc(e.error)}</span>` : ""}
    </li>`).join("");
  ol.querySelectorAll<HTMLButtonElement>("button[data-id]").forEach(b => b.addEventListener("click", () => viewHistory(b.dataset.id!)));
}
async function viewHistory(id: string) {
  const e = loadHistory().find(x => x.id === id);
  if (!e || !state.client) return;
  if (e.api !== state.client.baseUrl) { formError("That render was made with a different API."); return; }
  try {
    const job = await state.client.job(id);
    if (job.links.image) {
      await loadImage(state.client.url(job.links.image), false, `crt-${job.request.scene}-${id.slice(0, 8)}.png`);
      renderStats(job);
      $("caption").textContent = `History: ${e.sceneName} · ${e.width}×${e.height} · ${e.samples} spp`;
    }
  } catch {
    formError("That image has expired on the worker (results are kept for a limited time).");
  }
}

// ------------------------------------------------------------------ wiring
function resetControls() {
  state.hero = "default"; state.sky = "default";
  setSegmented("hero", "default"); setSegmented("sky", "default");
  $<HTMLInputElement>("in-spp").value = String(SPP_STEPS.indexOf(128));
  $<HTMLInputElement>("in-bounces").value = "20";
  $<HTMLInputElement>("in-seed").value = "1337";
  if (state.scene) selectScene(state.scene.id, true);
  syncQualityPreset();
  validate();
}

function wire() {
  $("controls").addEventListener("submit", submit);
  $("controls").addEventListener("input", () => { syncQualityPreset(); validate(); });
  $("btn-reset").addEventListener("click", resetControls);
  $("btn-cancel").addEventListener("click", async () => {
    if (!state.job || !state.client) return;
    $<HTMLButtonElement>("btn-cancel").disabled = true;
    try { state.job = await state.client.cancel(state.job.id); showProgress(state.job); }
    catch (e) { formError(`Cancel failed: ${(e as ApiError).message}`); }
    finally { $<HTMLButtonElement>("btn-cancel").disabled = false; }
  });
  $("btn-refresh").addEventListener("click", () => connect());
  $("btn-clear-history").addEventListener("click", () => { saveHistory([]); renderHistory(); });
  document.querySelectorAll<HTMLButtonElement>("#res-presets button").forEach(b => b.addEventListener("click", () => {
    $<HTMLInputElement>("in-width").value = b.dataset.w!; $<HTMLInputElement>("in-height").value = b.dataset.h!; validate();
  }));
  document.querySelectorAll<HTMLButtonElement>("#quality button").forEach(b => b.addEventListener("click", () => {
    $<HTMLInputElement>("in-spp").value = String(SPP_STEPS.indexOf(Number(b.dataset.spp)));
    $<HTMLInputElement>("in-bounces").value = b.dataset.bounces!;
    syncQualityPreset(); validate();
  }));
  document.querySelectorAll<HTMLButtonElement>("#hero button").forEach(b => b.addEventListener("click", () => { state.hero = b.dataset.v!; setSegmented("hero", state.hero); }));
  document.querySelectorAll<HTMLButtonElement>("#sky button").forEach(b => b.addEventListener("click", () => { state.sky = b.dataset.v!; setSegmented("sky", state.sky); }));
  $("z-fit").addEventListener("click", () => { state.zoom = 0; applyZoom(); });
  $("z-1").addEventListener("click", () => { state.zoom = 1; applyZoom(); });
  $("z-in").addEventListener("click", () => zoomBy(1.25));
  $("z-out").addEventListener("click", () => zoomBy(0.8));
  $("viewport").addEventListener("keydown", e => {
    if (e.key === "+" || e.key === "=") zoomBy(1.25);
    else if (e.key === "-") zoomBy(0.8);
    else if (e.key === "0") { state.zoom = 0; applyZoom(); }
  });
  // keep health fresh (cheap); pauses while tab hidden
  setInterval(() => { if (!document.hidden && !busy() && state.client) connect(); }, 60000);
}

wire();
resetControls();
renderHistory();
connect();
