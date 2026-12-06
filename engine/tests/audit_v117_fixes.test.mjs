import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import {
  compile,
  createRuntime,
  run,
  Snapshot,
  DurableAgentRunner,
} from '../index.mjs';
import { LiquidHostNode, createMigrateServer } from '../migrate_server.mjs';
import { verifySnapshotCustody, signSnapshot } from '../migrate.mjs';
import { compileKynSource, runKynSource } from '../../playground/browser_runtime.mjs';

test('1.1 browser_runtime formats diagnostics safely without Node process global', () => {
  const origProcess = globalThis.process;
  try {
    Object.defineProperty(globalThis, 'process', { value: undefined, configurable: true });
    const compRes = compileKynSource('def f(:');
    assert.equal(compRes.ok, false);
    assert.match(compRes.error, /E_LEX|SyntaxError|E_PARSE|E_SYNTAX/u);

    const runRes = runKynSource('print(unknown_var_xyz)');
    assert.equal(runRes.ok, false);
    assert.match(runRes.error, /NameError/u);
  } finally {
    Object.defineProperty(globalThis, 'process', { value: origProcess, configurable: true });
  }
});

test('1.2 autoPreempt + comprehension preempts cleanly without E_RECURSION_LIMIT', () => {
  const chunk = compile('x = [i for i in range(200)]\nprint(len(x))', '<comp-preempt>');
  const rt = createRuntime({ maxSteps: 50 });
  let res = rt.vm.runWithPreemption(chunk, {}, { includeChunks: true });
  let slices = 0;
  while (res.status === 'suspended') {
    slices++;
    assert.ok(slices < 200, 'too many preemption slices');
    res = rt.vm.resume(res.snapshot, null, { autoPreempt: true, includeChunks: true });
  }
  assert.equal(res.status, 'completed');
  assert.equal(res.env.get('x').length, 200);
});

test('1.3 vm.resume() preserves snapshot memoryBytes and enforces maxMemoryBytes', () => {
  const chunk = compile(`
a = [0] * 1000
suspend("halfway")
b = [0] * 1000
`, '<mem-resume>');
  const rt = createRuntime({ maxMemoryBytes: 10000, stdout: () => {} });
  rt.vm.run(chunk);
  assert.equal(rt.vm.isSuspended, true);
  const snap = rt.vm.freeze({ includeChunks: true });
  const rt2 = createRuntime({ maxMemoryBytes: 10000, stdout: () => {} });
  assert.throws(() => rt2.vm.resume(snap, null), (err) => err.code === 'E_MEMORY_LIMIT');
});

test('1.4 restoreSnapshot() handles subclass appearing before base class in arena', () => {
  const chunk = compile(`
class A:
    def greet(self):
        return "hi from A"
class B(A):
    pass
A = None
x = B()
suspend(x)
print(x.greet())
`, '<mro-order>');
  const out = [];
  const rt = createRuntime({ stdout: (s) => out.push(s) });
  rt.vm.run(chunk);
  assert.equal(rt.vm.isSuspended, true);
  const snap = Snapshot.deserialize(Snapshot.serialize(rt.vm.freeze({ includeChunks: true })));
  const rt2 = createRuntime({ stdout: (s) => out.push(s) });
  const res = rt2.vm.resume(snap, null);
  assert.equal(res.status, 'completed');
  assert.equal(out.join(''), 'hi from A\n');
});

test('1.5 optimizer --opt preserves NameError on self-assignment x = x', () => {
  assert.throws(() => {
    createRuntime({ optimize: true }).run('x = x\n');
  }, (err) => err.code === 'NameError');
});

test('1.6 functools.partial survives freeze/resume including suspend inside target', () => {
  const chunk = compile(`
import functools
def add(a, b):
    extra = suspend("need_extra")
    return a + b + extra
p = functools.partial(add, 10)
print(p(5))
`, '<partial-snap>');
  const out = [];
  const rt = createRuntime({ stdout: (s) => out.push(s) });
  rt.vm.run(chunk);
  assert.equal(rt.vm.isSuspended, true);
  const snap = Snapshot.deserialize(Snapshot.serialize(rt.vm.freeze({ includeChunks: true })));
  const rt2 = createRuntime({ stdout: (s) => out.push(s) });
  const res = rt2.vm.resume(snap, 7);
  assert.equal(res.status, 'completed');
  assert.equal(out.join(''), '22.0\n');
});

test('1.7 pipeline |> and map/filter handle suspend() with zero-replay', () => {
  const chunk = compile(`
def f(x):
    y = suspend(x)
    return y + 1
res = 10 |> f
print("res:", res)
`, '<pipe-suspend>');
  const out = [];
  const rt = createRuntime({ stdout: (s) => out.push(s) });
  rt.vm.run(chunk);
  assert.equal(rt.vm.isSuspended, true);
  assert.equal(out.join(''), '');
  const snap = rt.vm.freeze({ includeChunks: true });
  const rt2 = createRuntime({ stdout: (s) => out.push(s) });
  const res = rt2.vm.resume(snap, 42);
  assert.equal(res.status, 'completed');
  assert.equal(out.join(''), 'res: 43.0\n');
});

test('2.1 & 2.2 DurableAgentRunner moduleLoader, custody checks, and persistent WAL replay protection', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-wal-replay-'));
  try {
    const runner = new DurableAgentRunner({
      source: 'import helper\nprint(helper.val)',
      moduleLoader: (name) => name === 'helper' ? new Map([['val', 99n]]) : null,
      maxWallTimeMs: 2000,
      policy: { fs: { read: [] } },
    });
    const out = [];
    runner.stdout = (s) => out.push(s);
    const agentRes = await runner.start();
    assert.equal(agentRes.status, 'completed');
    assert.equal(out.join(''), '99\n');

    const src = 'x = switch_host("cloud:python")\nprint(x)';
    const chunk = compile(src, '<custody>');
    const rt = createRuntime({ hostId: 'browser:wasm' });
    rt.vm.run(chunk);
    const snap = signSnapshot(rt.vm.freeze(), 'sec');
    assert.equal(verifySnapshotCustody(snap, { hmacSecret: 'sec', chunk, expectedTargetHost: 'cloud:python' }).ok, true);

    const node1 = new LiquidHostNode({ hostId: 'cloud:python', hmacSecret: 'sec', walDir: tmpDir });
    const srv1 = createMigrateServer(node1);
    const { port } = await srv1.listen();
    try {
      const badHostStatus = await new Promise((resolve, reject) => {
        const req = http.request({ host: '127.0.0.1', port, path: '/kyn/health', headers: { Host: 'bad host name!' } }, (res) => {
          res.resume();
          resolve(res.statusCode);
        });
        req.on('error', reject);
        req.end();
      });
      assert.equal(badHostStatus, 400);
      node1.handleMigrate({ snapshot: snap, chunkSource: src, resumeValue: 1 });
    } finally {
      await srv1.close();
    }

    const node2 = new LiquidHostNode({ hostId: 'cloud:python', hmacSecret: 'sec', walDir: tmpDir });
    assert.throws(() => node2.handleMigrate({ snapshot: snap, chunkSource: src, resumeValue: 1 }), (e) => e.code === 'E_SNAPSHOT_REPLAY');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('2.4 & 2.5 @wasm print_f64 Python formatting, no duplicate stdout on fallback, and match capture scope', () => {
  const out = [];
  run(`
@wasm
def f(x: float) -> float:
    print(1.0)
    return x

print(f(float("nan")))

@wasm
def overflow_after_print(n: int) -> int:
    print(123)
    return n * n

print(overflow_after_print(10000000000))

def check_match(v):
    match v:
        case y:
            return y + 1
print(check_match(41))
`, { stdout: (s) => out.push(s) });
  assert.equal(out.join(''), '1.0\nnan\n123\n100000000000000000000\n42\n');
});

test('3. demo_functional_pipeline.kyn runs cleanly', () => {
  const src = fs.readFileSync(path.resolve('demo_samples/demo_functional_pipeline.kyn'), 'utf8');
  const out = [];
  run(src, { stdout: (s) => out.push(s) });
  assert.match(out.join(''), /Safe div fallback: -1/);
});
