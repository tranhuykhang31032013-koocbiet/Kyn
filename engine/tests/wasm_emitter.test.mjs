import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { instantiateWasm } from '../wasm_emitter.mjs';

test('wasm_emitter compiles i32 arithmetic, loops and recursive functions to runnable WASM', async () => {
  const source = `
hàm giai_thừa(n):
    nếu n <= 1:
        trả về 1
    trả về n * giai_thừa(n - 1)

hàm tổng_chẵn(n):
    tổng = 0
    cho i trong range(1, n + 1):
        nếu i % 2 != 0:
            tiếp_tục
        tổng += i
    trả về tổng

hàm fib(n):
    a = 0
    b = 1
    i = 0
    trong_khi i < n:
        t = a + b
        a = b
        b = t
        i += 1
    trả về a
`;
  const { bytes, exports } = await instantiateWasm(source);
  assert.deepEqual([...bytes.slice(0, 4)], [0x00, 0x61, 0x73, 0x6d]);
  assert.equal(exports['giai_thừa'](6), 720);
  assert.equal(exports['tổng_chẵn'](10), 30);
  assert.equal(exports.fib(10), 55);
  assert.ok(exports.memory instanceof WebAssembly.Memory);
});

test('wasm_emitter supports f64 floats, Linear Memory UTF-8 strings and host print imports', async () => {
  const source = `
hàm diện_tích(r: số_thực) -> số_thực:
    trả về 3.14 * r * r

in("Xin chào Kyn WASM!")
in(diện_tích(2.0))
in(7 + 5)
`;
  const { exports, stdout } = await instantiateWasm(source);
  assert.ok(Math.abs(exports['diện_tích'](2.0) - 12.56) < 1e-9);
  assert.equal(stdout, 'Xin chào Kyn WASM!\n12.56\n12');
});

test('CLI build --target wasm emits a valid instantiable .wasm file', async () => {
  const cli = fileURLToPath(new URL('../cli.mjs', import.meta.url));
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-wasm-'));
  const srcFile = path.join(tmpDir, 'calc.kyn');
  const outFile = path.join(tmpDir, 'calc.wasm');
  fs.writeFileSync(srcFile, 'hàm nhân_đôi(x):\n    trả về x * 2 + 1\n', 'utf8');

  const res = spawnSync(process.execPath, [cli, 'build', srcFile, '--target', 'wasm', '-o', outFile], { encoding: 'utf8' });
  assert.equal(res.status, 0, res.stderr);
  const wasmBytes = fs.readFileSync(outFile);
  const { instance } = await WebAssembly.instantiate(wasmBytes, {
    env: { print_i32: () => {}, print_f64: () => {}, print_str: () => {} },
  });
  assert.equal(instance.exports['nhân_đôi'](20), 41);
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('wasm_emitter supports local i32 array buffers, indexing, mutation and len()', async () => {
  const source = `
hàm tổng_mảng():
    a = [10, 20, 30, 40]
    a[1] = 99
    s = 0
    cho i trong range(len(a)):
        s += a[i]
    trả về s
`;
  const { exports } = await instantiateWasm(source);
  assert.equal(exports['tổng_mảng'](), 10 + 99 + 30 + 40);
});

test('wasm_emitter supports logical and/or, ternary expressions, and 3-arg range(start, stop, step)', async () => {
  const src = `
def test_wasm(n):
    total = 0
    for i in range(10, 0, -2):
        total += i
    for j in range(0, n, 3):
        if j > 0 and j < 10:
            total += (100 if j == 3 or j == 6 else 1)
    return total
`;
  const { exports } = await instantiateWasm(src, '<wasm-extended>');
  // i: 10+8+6+4+2 = 30; j in range(0, 10, 3) => 0,3,6,9 -> j=3(+100), j=6(+100), j=9(+1) => 231
  assert.equal(exports.test_wasm(10), 231);
});

test('wasm_emitter supports dynamic [val] * n buffers, abs, min, max, int, float, and math intrinsics', async () => {
  const src = `
import math

def kernel(n):
    buf = [7] * n
    buf[0] = abs(-15)
    buf[1] = min(9, 4)
    buf[2] = max(3, 12)
    buf[3] = math.floor(3.9)
    buf[4] = math.ceil(2.1)
    total = 0
    for i in range(len(buf)):
        total += buf[i]
    return total + int(math.sqrt(81.0))
`;
  const { exports } = await instantiateWasm(src, '<wasm-intrinsics>');
  // buf = [15, 4, 12, 3, 3, 7] for n=6 -> sum = 44; + int(9.0) = 53
  assert.equal(exports.kernel(6), 53);
});

test('wasm_emitter supports subscript augmented assignment (buf[i] += val) and nested loops', async () => {
  const src = `
def hist_sum(n):
    buf = [1] * n
    for i in range(n):
        buf[i] += i * 2
        buf[i] *= 3
    total = 0
    for i in range(n):
        total += buf[i]
    return total
`;
  const { exports } = await instantiateWasm(src, '<wasm-aug-sub>');
  // i=0..3: [1, 3, 5, 7] * 3 = [3, 9, 15, 21] => sum = 48
  assert.equal(exports.hist_sum(4), 48);
});
