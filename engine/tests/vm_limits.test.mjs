import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createRuntime } from '../index.mjs';

function capture(source, options = {}) {
  let stdout = '';
  createRuntime({ ...options, stdout: (text) => { stdout += text; } }).run(source);
  return stdout;
}

test('Node VM supports generator functions with yield and yield from', () => {
  const out = capture(`
hàm đếm(n):
    cho i trong range(n):
        nhường i * 2
hàm gộp():
    nhường từ đếm(3)
    nhường 99
in(list(gộp()))
`);
  assert.equal(out.trim(), '[0, 2, 4, 99]');
});

test('Node VM supports async def, await and asyncio.run/gather', () => {
  const out = capture(`
nhập asyncio
bất_đồng_bộ hàm bước(x):
    trả về x + 5
bất_đồng_bộ hàm chính():
    a = chờ bước(10)
    b = chờ bước(20)
    trả về [a, b]
in(asyncio.run(chính()))
in(asyncio.gather(bước(1), bước(2)))
`);
  assert.equal(out.trim(), '[15, 25]\n[6, 7]');
});

test('Node VM supports match/case pattern matching with literal, sequence, mapping, OR and guard', () => {
  const out = capture(`
hàm phân_tích(x):
    khớp x:
        trường_hợp 0 | 1:
            trả về "nhị_phân"
        trường_hợp [a, b] nếu a < b:
            trả về f"tăng:{a}->{b}"
        trường_hợp {"tên": t}:
            trả về f"tên:{t}"
        trường_hợp _:
            trả về "khác"
in( phân_tích(1), phân_tích([2, 9]), phân_tích({"tên": "Kyn"}), phân_tích(42) )
`);
  assert.equal(out.trim(), 'nhị_phân tăng:2->9 tên:Kyn khác');
});

test('Node VM supports class metaclass keyword argument', () => {
  const out = capture(`
hàm TạoSiêuLớp(tên, cơ_sở, không_gian):
    không_gian["phiên_bản_meta"] = 101
    trả về không_gian

lớp MôHình(metaclass=TạoSiêuLớp):
    giá_trị = 7

in(MôHình["phiên_bản_meta"], MôHình["giá_trị"])
`);
  assert.equal(out.trim(), '101 7');
});

test('Node VM provides built-in ml, dataframe, and py_bridge modules', () => {
  const out = capture(`
nhập ml, dataframe, py_bridge
t = ml.tensor([[1, 2], [3, 4]])
in(t.sum(), t.mean())
in(ml.relu([-3, 0, 4]))
df = dataframe.KhungDữLiệu({"điểm": [10, 20, 30]})
in(df.tổng("điểm"), df.trung_bình("điểm"))
in(py_bridge.gọi_py("math", "factorial", 5))
`);
  assert.equal(out.trim(), '10.0 2.5\n[0.0, 0.0, 4.0]\n60.0 20.0\n120');
});

test('Node VM --sandbox blocks filesystem, web and py_bridge while allowing pure computation', () => {
  assert.equal(capture('nhập ml\nin(ml.relu([-2, 5]))\n', { sandbox: true }).trim(), '[0.0, 5.0]');
  assert.throws(() => capture('nhập py_bridge\n', { sandbox: true }), /PermissionError|--sandbox/);
  assert.throws(() => capture('đọc_tệp("README.md")\n', { sandbox: true }), /PermissionError|--sandbox/);
  assert.throws(() => capture('nhập web\n', { sandbox: true }), /PermissionError|--sandbox/);
  const cliOut = execFileSync(process.execPath, ['engine/cli.mjs', '--sandbox', '-c', 'in(2 + 3)'], { encoding: 'utf8' });
  assert.equal(cliOut.trim(), '5');
});

test('Node VM py_bridge enforces default module allowlist outside sandbox', () => {
  assert.throws(() => capture('nhập py_bridge\npy_bridge.gọi_py("os", "getpid")\n'), /PermissionError|allowlist/);
});
