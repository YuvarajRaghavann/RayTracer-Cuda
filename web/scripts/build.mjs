// Production build: type-check + compile TypeScript, copy static files and
// write dist/config.js with the public API URL.
//
// The API URL comes from CRT_API_BASE_URL (or VITE_API_BASE_URL for
// compatibility), from the environment or from web/.env. It is PUBLIC
// information (it ends up in the browser) - never put secrets in it.
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const dist = join(root, "dist");
const watch = process.argv.includes("--watch-config-only");

export function loadEnvFile() {
  const env = {};
  for (const f of [".env", ".env.local"]) {
    const p = join(root, f);
    if (!existsSync(p)) continue;
    for (const line of readFileSync(p, "utf8").split(/\r?\n/)) {
      const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$/);
      if (m) env[m[1]] = m[2].replace(/^["']|["']$/g, "");
    }
  }
  return env;
}

export function resolveApiUrl() {
  const fileEnv = loadEnvFile();
  const raw = process.env.CRT_API_BASE_URL || process.env.VITE_API_BASE_URL ||
    fileEnv.CRT_API_BASE_URL || fileEnv.VITE_API_BASE_URL || "";
  if (!raw) return null;
  let u;
  try { u = new URL(raw); } catch { throw new Error(`API base URL is not a valid URL: ${raw}`); }
  const isLocal = ["localhost", "127.0.0.1", "0.0.0.0", "[::1]"].includes(u.hostname) ||
    /^(10|192\.168|172\.(1[6-9]|2\d|3[01]))\./.test(u.hostname);
  const production = process.env.CONTEXT === "production" || process.env.NODE_ENV === "production";
  if (production && isLocal) throw new Error(`Refusing to build production with a local/private API URL (${raw})`);
  if (production && u.protocol !== "https:") throw new Error(`Production API URL must use https (${raw})`);
  return (u.origin + u.pathname).replace(/\/+$/, "");
}

export function writeConfig() {
  const apiBaseUrl = resolveApiUrl();
  mkdirSync(dist, { recursive: true });
  writeFileSync(join(dist, "config.js"),
    `// Generated at build time by web/scripts/build.mjs - public values only.\n` +
    `window.CRT_CONFIG = ${JSON.stringify({ apiBaseUrl, buildTime: new Date().toISOString() })};\n`);
  return apiBaseUrl;
}

function tscPath() {
  try {
    return createRequire(import.meta.url).resolve("typescript/bin/tsc");
  } catch {
    return null; // fall back to a globally installed tsc
  }
}

export function compile(extraArgs = []) {
  const tsc = tscPath();
  const args = ["-p", join(root, "tsconfig.json"), ...extraArgs];
  if (tsc) execFileSync(process.execPath, [tsc, ...args], { stdio: "inherit" });
  else execFileSync("tsc", args, { stdio: "inherit" });
}

if (import.meta.url === `file://${process.argv[1]}` && !watch) {
  rmSync(dist, { recursive: true, force: true });
  compile();
  cpSync(join(root, "public"), dist, { recursive: true });
  const api = writeConfig();
  console.log(api ? `Built dist/ with API ${api}` : "Built dist/ WITHOUT an API URL (the UI will show a configuration error).");
}
