#!/usr/bin/env node
// Quantitative Benchmark for Kyn:
// Measures compile time, Kyn Stack VM, Kyn WASM, Node.js native JS, Python 3 (if present), and peak memory.
// Usage: node scripts/bench/run_bench.mjs [samples] [--json]

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { compile, createRuntime, instantiateWasm, VERSION } from '../../engine/index.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const asJson = args.includes('--json');
const numArg = args.find((a) => /^\d+$/.test(a));
const samples = Number(numArg ?? 7);
const warmups = 3;

function jsFib(n) {
  return n <= 1 ? n : jsFib(n - 1) + jsFib(n - 2);
}

function jsLoop(n) {
  let total = 0;
  for (let i = 0; i < n; i++) total += i;
  return total;
}

function measurePythonMedian(pyCode) {
  try {
    const probe = spawnSync('python3', ['-c', 'import time,json;' + pyCode], { encoding: 'utf8', timeout: 15000 });
    if (probe.status !== 0) return null;
    const parsed = JSON.parse(probe.stdout.trim());
    return Number(parsed.medianMs.toFixed(2));
  } catch {
    return null;
  }
}

const benches = [
  {
    file: 'fib.kyn',
    label: 'fib(25) recursive',
    wasmFn: 'fib',
    wasmArg: 25,
    jsRun: () => jsFib(25),
    pyCode: `
def fib(n):
    return n if n <= 1 else fib(n - 1) + fib(n - 2)
for _ in range(${warmups}): fib(25)
ts = []
for _ in range(${samples}):
    t0 = time.perf_counter(); fib(25); ts.append((time.perf_counter() - t0) * 1000)
ts.sort()
print(json.dumps({"medianMs": ts[len(ts)//2]}))`,
  },
  {
    file: 'loop.kyn',
    label: 'sum(range(900_000)) loop',
    wasmFn: '__kyn_main',
    wasmArg: null,
    jsRun: () => jsLoop(900000),
    pyCode: `
def loop_sum():
    t = 0
    for i in range(900000): t += i
    return t
for _ in range(${warmups}): loop_sum()
ts = []
for _ in range(${samples}):
    t0 = time.perf_counter(); loop_sum(); ts.append((time.perf_counter() - t0) * 1000)
ts.sort()
print(json.dumps({"medianMs": ts[len(ts)//2]}))`,
  },
];

function medianOf(arr) {
  const sorted = [...arr].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

const results = [];

for (const item of benches) {
  const source = fs.readFileSync(path.join(here, item.file), 'utf8');

  const compileTimes = [];
  let code = null;
  for (let i = 0; i < warmups + samples; i++) {
    const t0 = performance.now();
    code = compile(source, item.file);
    const dt = performance.now() - t0;
    if (i >= warmups) compileTimes.push(dt);
  }

  const rt = createRuntime({ maxSteps: 500_000_000, stdout: () => {} });
  const vmTimes = [];
  let steps = 0;
  for (let i = 0; i < warmups + samples; i++) {
    rt.vm.steps = 0;
    const t0 = performance.now();
    rt.vm.run(code);
    const dt = performance.now() - t0;
    if (i >= warmups) vmTimes.push(dt);
    steps = rt.vm.steps;
  }

  const rtHybrid = createRuntime({ maxSteps: 500_000_000, wasmOffload: true, stdout: () => {} });
  const hybridSrc = item.file === 'loop.kyn'
    ? '@wasm\ndef loop_sum():\n    t = 0\n    for i in range(900000):\n        t += i\n    return t\nkq = loop_sum()\n'
    : source;
  const hybridCode = compile(hybridSrc, `hybrid_${item.file}`);
  const hybridTimes = [];
  for (let i = 0; i < warmups + samples; i++) {
    rtHybrid.vm.steps = 0;
    const t0 = performance.now();
    rtHybrid.vm.run(hybridCode);
    const dt = performance.now() - t0;
    if (i >= warmups) hybridTimes.push(dt);
  }
  const hybridWasmMedianMs = Number(medianOf(hybridTimes).toFixed(3));

  let wasmMedianMs = null;
  if (item.wasmFn) {
    const wasmSrc = source.replace(/\nin\([^\n]+\)\s*$/u, '\n');
    const { exports } = await instantiateWasm(wasmSrc, item.file);
    const fn = exports[item.wasmFn];
    if (typeof fn === 'function') {
      const wasmTimes = [];
      for (let i = 0; i < warmups + samples; i++) {
        const t0 = performance.now();
        if (item.wasmArg !== null) fn(item.wasmArg);
        else fn();
        const dt = performance.now() - t0;
        if (i >= warmups) wasmTimes.push(dt);
      }
      wasmMedianMs = Number(medianOf(wasmTimes).toFixed(3));
    }
  }

  let jsMedianMs = null;
  if (item.jsRun) {
    for (let i = 0; i < warmups; i++) item.jsRun();
    const jsTimes = [];
    for (let i = 0; i < samples; i++) {
      const t0 = performance.now();
      item.jsRun();
      jsTimes.push(performance.now() - t0);
    }
    jsMedianMs = Number(medianOf(jsTimes).toFixed(3));
  }

  const pythonMedianMs = item.pyCode ? measurePythonMedian(item.pyCode) : null;

  const mem = process.memoryUsage();
  results.push({
    file: item.file,
    label: item.label,
    compileMedianMs: Number(medianOf(compileTimes).toFixed(3)),
    vmMedianMs: Number(medianOf(vmTimes).toFixed(2)),
    steps,
    hybridWasmMedianMs,
    wasmMedianMs,
    nodeJsMedianMs: jsMedianMs,
    python3MedianMs: pythonMedianMs,
    rssMb: Number((mem.rss / (1024 * 1024)).toFixed(1)),
    heapUsedMb: Number((mem.heapUsed / (1024 * 1024)).toFixed(1)),
  });
}

if (asJson) {
  console.log(JSON.stringify({
    version: VERSION,
    node: process.version,
    platform: `${os.platform()} ${os.arch()}`,
    cpus: os.cpus()[0]?.model || 'unknown',
    samples,
    warmups,
    results,
  }, null, 2));
} else {
  console.log(`Kyn ${VERSION} | Node ${process.version} | ${os.platform()} ${os.arch()}`);
  for (const r of results) {
    const pyStr = r.python3MedianMs !== null ? ` py3=${r.python3MedianMs}ms` : '';
    console.log(`${r.file} (${r.label}): compile=${r.compileMedianMs}ms vm=${r.vmMedianMs}ms hybrid=${r.hybridWasmMedianMs}ms wasm=${r.wasmMedianMs}ms node=${r.nodeJsMedianMs}ms${pyStr} rss=${r.rssMb}MB`);
  }
}
