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
def đếm(n):
    for i in range(n):
        yield i * 2
def gộp():
    yield from đếm(3)
    yield 99
print(list(gộp()))
`);
  assert.equal(out.trim(), '[0, 2, 4, 99]');
});

test('Node VM supports async def, await and asyncio.run/gather', () => {
  const out = capture(`
import asyncio
async def bước(x):
    return x + 5
async def chính():
    a = await bước(10)
    b = await bước(20)
    return [a, b]
print(asyncio.run(chính()))
print(asyncio.gather(bước(1), bước(2)))
`);
  assert.equal(out.trim(), '[15, 25]\n[6, 7]');
});

test('Node VM supports match/case pattern matching with literal, sequence, mapping, OR and guard', () => {
  const out = capture(`
def phân_tích(x):
    match x:
        case 0 | 1:
            return "nhị_phân"
        case [a, b] if a < b:
            return f"tăng:{a}->{b}"
        case {"tên": t}:
            return f"tên:{t}"
        case _:
            return "khác"
print( phân_tích(1), phân_tích([2, 9]), phân_tích({"tên": "Kyn"}), phân_tích(42) )
`);
  assert.equal(out.trim(), 'nhị_phân tăng:2->9 tên:Kyn khác');
});

test('Node VM supports class metaclass keyword argument', () => {
  const out = capture(`
def TạoSiêuLớp(tên, cơ_sở, không_gian):
    không_gian["phiên_bản_meta"] = 101
    return không_gian

class MôHình(metaclass=TạoSiêuLớp):
    giá_trị = 7

print(MôHình["phiên_bản_meta"], MôHình["giá_trị"])
`);
  assert.equal(out.trim(), '101 7');
});

test('Node VM --sandbox blocks filesystem and web while allowing pure computation', () => {
  const out = capture('print(2 ** 10 + sum(range(5)))', { sandbox: true });
  assert.equal(out.trim(), '1034');
  assert.throws(() => capture('import web', { sandbox: true }), /PermissionError|vô hiệu hóa|disabled/i);
  assert.throws(() => capture('read_file("package.json")', { sandbox: true }), /PermissionError|vô hiệu hóa|disabled/i);
});
