import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  runKynSource,
  compileKynSource,
  runKynAsWasm,
  freezeKynSource,
  forkKynSnapshot,
  resumeKynSnapshot,
} from '../../playground/browser_runtime.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(here, '..', '..');

test('browser_runtime has zero node: imports', () => {
  const src = fs.readFileSync(path.join(rootDir, 'playground', 'browser_runtime.mjs'), 'utf8');
  assert.equal(/['"]node:/u.test(src), false);
});

test('browser_runtime compiles and executes Python-ergonomic Kyn source with steps and disassembly', () => {
  const code = `
def add(a, b):
    return a + b
print("Result:", add(20, 22))
`;
  const compiled = compileKynSource(code, { optimize: true });
  assert.equal(compiled.ok, true);
  assert.ok(compiled.disassembly.length > 0);
  const res = runKynSource(code, { optimize: true });
  assert.equal(res.ok, true);
  assert.match(res.stdout, /Result: 42/);
  assert.ok(res.steps > 0);
});

test('browser_runtime runs demo_modern_syntax.kyn cleanly', () => {
  const demo = fs.readFileSync(path.join(rootDir, 'demo_samples', 'demo_modern_syntax.kyn'), 'utf8');
  const res = runKynSource(demo);
  assert.equal(res.ok, true, res.error || '');
  assert.match(res.stdout, /Kyn/);
  assert.match(res.stdout, /Hello, Kyn!/);
});

test('browser_runtime runKynAsWasm compiles and runs Kyn code in WebAssembly', async () => {
  const res = await runKynAsWasm('def mul(a, b):\n    return a * b\nprint("WASM:", mul(6, 7))\n');
  assert.equal(res.ok, true, res.error);
  assert.equal(res.stdout, 'WASM:\n42');
  assert.ok(res.wasmBytes > 0);
});

test('browser_runtime supports @wasm offload, stats, and execution trace', async () => {
  const code = `
@wasm
def mul(a, b):
    return a * b

result = mul(100000, 100000)
print("Result:", result)
`;
  const res = runKynSource(code, { wasmOffload: true, trace: true, traceLimit: 50 });
  assert.equal(res.ok, true, res.error || '');
  assert.match(res.stdout, /Result: 10000000000/);
  assert.ok(res.stats && typeof res.stats.steps === 'number');
  assert.ok(typeof res.stats.memoryBytes === 'number');
  assert.ok(res.stats.wasmHits >= 1, `expected wasmHits >= 1, got ${res.stats.wasmHits}`);
  assert.ok(typeof res.stats.wallTimeMs === 'number');
  assert.ok(Array.isArray(res.trace) && res.trace.length > 0);
  assert.ok(res.trace.some((e) => e.wasm === true));
});

test('browser_runtime supports slim freeze, fork, and zero-replay resume', () => {
  const source = `
log = []
def workflow(x):
    defer log.append("defer_done")
    log.append("pre_freeze")
    print("ORIGIN_ONLY")
    choice = suspend("await_branch")
    log.append(f"post:{choice}")
    print(f"TARGET_ONLY:{x * choice}")
    return x * choice

print("FINAL:", workflow(10))
`;
  const frozen = freezeKynSource(source);
  assert.equal(frozen.ok, true, frozen.error || '');
  assert.equal(frozen.status, 'suspended');
  assert.equal(frozen.reason, 'suspend');
  assert.equal(frozen.suspendValue, 'await_branch');
  assert.match(frozen.stdout, /ORIGIN_ONLY/);
  assert.ok(frozen.ksnapBytes > 0 && frozen.ksnapBytes < 6000, `Expected slim .ksnap < 6KB, got ${frozen.ksnapBytes}`);
  assert.ok(frozen.fullBytes > frozen.ksnapBytes * 3);

  const forkA = forkKynSnapshot(frozen.snapshotJson);
  const forkB = forkKynSnapshot(frozen.snapshotJson);

  const resA = resumeKynSnapshot(forkA.snapshotJson, 7n, { source });
  const resB = resumeKynSnapshot(forkB.snapshotJson, 12n, { source });

  assert.equal(resA.ok, true, resA.error || '');
  assert.equal(resB.ok, true, resB.error || '');
  assert.equal(resA.status, 'completed');
  assert.equal(resB.status, 'completed');

  // Zero-replay: ORIGIN_ONLY must NOT appear in Target VM stdout
  assert.doesNotMatch(resA.stdout, /ORIGIN_ONLY/);
  assert.doesNotMatch(resB.stdout, /ORIGIN_ONLY/);
  assert.match(resA.stdout, /TARGET_ONLY:70/);
  assert.match(resA.stdout, /FINAL: 70/);
  assert.match(resB.stdout, /TARGET_ONLY:120/);
  assert.match(resB.stdout, /FINAL: 120/);
});
