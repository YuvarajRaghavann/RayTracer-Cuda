import { test } from "node:test";
import assert from "node:assert/strict";
import { resolveApiUrl } from "../scripts/build.mjs";

function withEnv(env, fn) {
  const keys = ["CRT_API_BASE_URL", "VITE_API_BASE_URL", "CONTEXT", "NODE_ENV"];
  const saved = Object.fromEntries(keys.map(k => [k, process.env[k]]));
  keys.forEach(k => delete process.env[k]);
  Object.assign(process.env, env);
  try { return fn(); } finally {
    keys.forEach(k => (saved[k] === undefined ? delete process.env[k] : (process.env[k] = saved[k])));
  }
}

test("normalises trailing slashes", () => {
  withEnv({ CRT_API_BASE_URL: "https://api.example.com/" }, () =>
    assert.equal(resolveApiUrl(), "https://api.example.com"));
});

test("accepts VITE_API_BASE_URL for compatibility", () => {
  withEnv({ VITE_API_BASE_URL: "https://x.example.com/base/" }, () =>
    assert.equal(resolveApiUrl(), "https://x.example.com/base"));
});

test("refuses localhost and private IPs for production builds", () => {
  for (const url of ["http://localhost:8000", "https://127.0.0.1", "https://192.168.1.5"]) {
    withEnv({ CRT_API_BASE_URL: url, CONTEXT: "production" }, () => assert.throws(() => resolveApiUrl()));
  }
});

test("refuses plain http in production", () => {
  withEnv({ CRT_API_BASE_URL: "http://api.example.com", CONTEXT: "production" }, () => assert.throws(() => resolveApiUrl()));
});

test("allows localhost for local development builds", () => {
  withEnv({ CRT_API_BASE_URL: "http://localhost:8000" }, () => assert.equal(resolveApiUrl(), "http://localhost:8000"));
});

test("rejects garbage", () => {
  withEnv({ CRT_API_BASE_URL: "not a url" }, () => assert.throws(() => resolveApiUrl()));
});
