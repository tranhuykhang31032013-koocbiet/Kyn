#!/usr/bin/env node
/**
 * Benchmark tái lập cho lõi Kyn (lexer/parser/compiler/VM).
 * Chạy: node scripts/bench_engine.mjs [--json]
 * Có thể đo bản cũ bằng KYN_ROOT=/đường/dẫn/bản/cũ.
 */
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = process.env.KYN_ROOT
  ? path.resolve(process.env.KYN_ROOT)
  : path.resolve(here, '..');
const engine = pathToFileURL(path.join(root, 'engine', 'index.mjs')).href;
const { lex, parse, compile, run } = await import(engine);

const SOURCE = `
hàm fib(n):
    nếu n < 2:
        trả về n
    trả về fib(n - 1) + fib(n - 2)

tổng = 0
cho i trong phạm_vi(200):
    tổng += fib(i % 12) + i * i
in_ra(tổng)
`;

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function measure(action, iterations) {
  for (let i = 0; i < Math.min(3, iterations); i++) action();
  const samples = [];
  for (let i = 0; i < iterations; i++) {
    const start = performance.now();
    action();
    samples.push(performance.now() - start);
  }
  return { median: median(samples), min: Math.min(...samples), samples };
}

const tokens = lex(SOURCE, '<bench>');
const ast = parse(SOURCE, '<bench>');
const chunk = compile(SOURCE, '<bench>');
const results = {
  root,
  host: process.version,
  lex: measure(() => lex(SOURCE, '<bench>'), 21),
  parse: measure(() => parse(SOURCE, '<bench>'), 21),
  compile: measure(() => compile(SOURCE, '<bench>'), 21),
  vm: measure(() => run(SOURCE, { stdout: () => {} }), 9),
  counts: {
    tokens: tokens.length,
    statements: ast.body?.length ?? null,
    bytecode: chunk.code?.length ?? chunk.instructions?.length ?? null,
  },
};

if (process.argv.includes('--json')) {
  console.log(JSON.stringify(results, null, 2));
} else {
  for (const key of ['lex', 'parse', 'compile', 'vm']) {
    console.log(`${key.padEnd(8)} median=${results[key].median.toFixed(3)} ms min=${results[key].min.toFixed(3)} ms`);
  }
  console.log('counts', results.counts);
}
