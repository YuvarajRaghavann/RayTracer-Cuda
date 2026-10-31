// Local development server on http://localhost:5173 (no dependencies).
// Compiles TypeScript in watch mode and serves web/public + compiled JS.
// The app talks to the PUBLIC API configured via CRT_API_BASE_URL /
// VITE_API_BASE_URL (env or web/.env) - no local backend is needed.
import { spawn } from "node:child_process";
import { createReadStream, existsSync, statSync, cpSync, mkdirSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { writeConfig } from "./build.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const dist = join(root, "dist");
const port = Number(process.env.PORT || 5173);

mkdirSync(dist, { recursive: true });
cpSync(join(root, "public"), dist, { recursive: true });
const api = writeConfig();

let tsc;
try { tsc = createRequire(import.meta.url).resolve("typescript/bin/tsc"); } catch { tsc = null; }
const args = ["-p", join(root, "tsconfig.json"), "--watch", "--preserveWatchOutput"];
const child = tsc ? spawn(process.execPath, [tsc, ...args], { stdio: "inherit" }) : spawn("tsc", args, { stdio: "inherit" });
process.on("exit", () => child.kill());
process.on("SIGINT", () => process.exit(0));

const types = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json", ".map": "application/json" };

createServer((req, res) => {
  const url = new URL(req.url, "http://localhost");
  let rel = normalize(decodeURIComponent(url.pathname)).replace(/^([/\\])+/, "");
  if (rel.includes("..")) { res.writeHead(400); return res.end(); }
  // static files from public/ are re-copied on each request so edits show up without restart
  const pub = join(root, "public", rel);
  let file = existsSync(pub) && statSync(pub).isFile() ? pub : join(dist, rel);
  if (!existsSync(file) || !statSync(file).isFile()) file = join(root, "public", "index.html"); // SPA fallback
  res.writeHead(200, { "Content-Type": types[extname(file)] || "application/octet-stream", "Cache-Control": "no-store" });
  createReadStream(file).pipe(res);
}).listen(port, () => {
  console.log(`\n  CUDA Ray Tracer UI → http://localhost:${port}`);
  console.log(api ? `  Using public API   → ${api}\n` : "  WARNING: no API URL set (CRT_API_BASE_URL / VITE_API_BASE_URL). The UI will show a configuration error.\n");
});
