import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createRuntime, createSandbox } from '../index.mjs';

test('@wasm decorator offloads pure numeric functions to WebAssembly with identical results and tracks wasmHits', () => {
  const vmSrc = `
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

def sum_loop(n):
    t = 0
    for i in range(n):
        t += i
    return t

res = [fib(15), sum_loop(1000)]
`;
  const wasmSrc = `
@wasm
def fib(n):
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

@wasm
def sum_loop(n):
    t = 0
    for i in range(n):
        t += i
    return t

res = [fib(15), sum_loop(1000)]
`;
  const rtVm = createRuntime({ stdout: () => {} });
  const envVm = rtVm.run(vmSrc);

  const rtWasm = createRuntime({ stdout: () => {} });
  const envWasm = rtWasm.run(wasmSrc);

  assert.deepEqual(envWasm.get('res'), envVm.get('res'));
  assert.equal(rtWasm.vm.getStats().wasmHits, 2);
});

test('wasmOffload: true auto-offloads eligible functions and smoothly falls back to Stack VM for unsupported constructs or BigInt > i64', () => {
  const sb = createSandbox({ wasmOffload: true, trace: true, traceLimit: 50 }, { stdout: () => {} });
  const env = sb.run(`
def sq(x):
    return x * x

def make_dict(k, v):
    d = {k: v}
    return d[k]

a = sq(12)
b = sq(100000)
c = make_dict("key", "val")
`);
  assert.equal(env.get('a'), 144n);
  assert.equal(env.get('b'), 10000000000n);
  // 10^12 * 10^12 = 10^24 exceeds signed i64 -> traps overflow & falls back to Stack VM BigInt
  assert.equal(sb.call('sq', [10n ** 12n]), 10n ** 24n);
  assert.equal(env.get('c'), 'val');
  const stats = sb.getStats();
  assert.ok(stats.wasmHits >= 1);
  assert.ok(sb.getTrace().some((e) => e.call === 'sq' && e.wasm === true));
});

test('@wasm and wasmOffload prevent silent i32 overflow for mul(100000, 100000) and 2 ** 40', () => {
  const vmRt = createRuntime({ stdout: () => {} });
  const vmEnv = vmRt.run(`
def mul(a, b):
    return a * b
def pow2_40():
    return 2 ** 40
r_mul = mul(100000, 100000)
r_pow = pow2_40()
`);

  const wasmRt = createRuntime({ stdout: () => {} });
  const wasmEnv = wasmRt.run(`
@wasm
def mul(a, b):
    return a * b
@wasm
def pow2_40():
    return 2 ** 40
r_mul = mul(100000, 100000)
r_pow = pow2_40()
`);

  const offloadSb = createSandbox({ wasmOffload: true }, { stdout: () => {} });
  const offloadEnv = offloadSb.run(`
def mul(a, b):
    return a * b
def pow2_40():
    return 2 ** 40
r_mul = mul(100000, 100000)
r_pow = pow2_40()
`);

  assert.equal(vmEnv.get('r_mul'), 10000000000n);
  assert.equal(wasmEnv.get('r_mul'), 10000000000n);
  assert.equal(offloadEnv.get('r_mul'), 10000000000n);

  assert.equal(vmEnv.get('r_pow'), 1099511627776n);
  assert.equal(wasmEnv.get('r_pow'), 1099511627776n);
  assert.equal(offloadEnv.get('r_pow'), 1099511627776n);
});

test('@wasm while True: pass with maxSteps: 5000 traps with E_STEP_LIMIT immediately (< 50ms)', () => {
  const sb = createSandbox({ limits: { maxSteps: 5000 } }, { stdout: () => {} });
  const t0 = performance.now();
  assert.throws(
    () => sb.run(`
@wasm
def spin():
    while True:
        pass
spin()
`),
    (err) => err?.code === 'E_STEP_LIMIT',
  );
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 50, `Expected immediate E_STEP_LIMIT trap (< 50ms), took ${elapsed.toFixed(2)}ms`);
});

test('CLI --wasm-jit runs numeric workloads with WASM offload cleanly', () => {
  const out = execFileSync(
    process.execPath,
    ['engine/cli.mjs', '--wasm-jit', '-c', 'def add3(a, b, c):\n    return a + b + c\nprint(add3(10, 20, 12))'],
    { encoding: 'utf8' },
  );
  assert.equal(out.trim(), '42');
});

test('@wasm function calling another @wasm function executes in WASM with shared fuel', () => {
  const sb = createSandbox({ wasmOffload: true, limits: { maxSteps: 500_000 } }, { stdout: () => {} });
  const env = sb.run(`
@wasm
def double(x):
    return x * 2

@wasm
def quad_plus_one(n):
    return double(double(n)) + 1

ans = quad_plus_one(100000)
`);
  assert.equal(env.get('ans'), 400001n);
  assert.equal(sb.getStats().wasmHits, 1);
});

test('@wasm handles -0.0, NaN, Infinity, and enforces maxWallTimeMs', () => {
  const sb = createSandbox({ limits: { maxSteps: 100_000_000, maxWallTimeMs: 40 } }, { stdout: () => {} });
  const env = sb.run(`
@wasm
def neg_zero() -> float:
    return -0.0

@wasm
def get_nan() -> float:
    return float("nan")

@wasm
def get_inf() -> float:
    return float("inf")

nz = neg_zero()
nv = get_nan()
iv = get_inf()
`);
  assert.equal(Object.is(env.get('nz'), -0.0), true);
  assert.equal(env.get('nv')?.constructor?.name, 'KynNaN');
  assert.equal(env.get('iv'), Infinity);

  // maxWallTimeMs must also trigger cleanly when @wasm is invoked in a tight loop or long run
  assert.throws(
    () => sb.run(`
@wasm
def spin_long():
    i = 0
    while i < 50000000:
        i += 1
    return i

while True:
    spin_long()
`),
    /maxWallTimeMs|E_TIMEOUT|E_STEP_LIMIT/,
  );
});

test('@wasm dynamic function rebinding avoids stale WASM cache', () => {
  const rt = createRuntime({ stdout: () => {} });
  const env = rt.run(`
def helper(x):
    return x + 1

@wasm
def f(n):
    return helper(n)

r1 = f(5)

def helper(x):
    return x + 100

r2 = f(5)
`);
  assert.equal(env.get('r1'), 6n);
  assert.equal(env.get('r2'), 105n);
});

test('@wasm builtin shadowing falls back to Stack VM instead of using stale WASM intrinsic', () => {
  const rt = createRuntime({ stdout: () => {} });
  const env = rt.run(`
@wasm
def g(n):
    return abs(n)

r1 = g(-5)

def abs(x):
    return -999

r2 = g(-5)
`);
  assert.equal(env.get('r1'), 5n);
  assert.equal(env.get('r2'), -999n);
});
