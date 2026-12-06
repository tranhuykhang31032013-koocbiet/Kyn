import test from 'node:test';
import assert from 'node:assert/strict';
import { compile, createRuntime, Snapshot, run } from '../index.mjs';
import { compileToWasmBytes } from '../wasm_emitter.mjs';

test('sorted(key=...) with maxSteps preemption completes without infinite replay loop', () => {
  const source = `
def key_fn(x):
    return -x

res = sorted([3, 1, 4, 2], key=key_fn)
print(res)
`;
  const chunk = compile(source, '<sort-preempt>');
  const rt = createRuntime({ autoPreempt: true, maxSteps: 3, stdout: () => {} });
  let stepRes = rt.vm.run(chunk);
  let hops = 0;
  let finalOut = '';
  while (stepRes.status === 'suspended') {
    assert.ok(++hops < 100, 'Infinite preemption loop detected in sorted(key=...)');
    const serialized = Snapshot.serialize(rt.vm.freeze());
    const rtNext = createRuntime({
      autoPreempt: true,
      maxSteps: 3,
      stdout: t => { finalOut += t; },
    });
    stepRes = rtNext.vm.resume(Snapshot.deserialize(serialized), null, { chunk });
    if (stepRes.status === 'suspended') {
      rt.vm = rtNext.vm;
    }
  }
  assert.equal(stepRes.status, 'completed');
  assert.equal(finalOut, '[4, 3, 2, 1]\n');
});

test('with Ctx() as c: preserves target binding when suspend() occurs inside __enter__', () => {
  const source = `
events = []
class Ctx:
    def __enter__(self):
        v = suspend("enter_wait")
        events.append("entered:" + str(v))
        return v * 2
    def __exit__(self, exc_type, exc_val, exc_tb):
        events.append("exited")
        return False

with Ctx() as c:
    events.append("body:" + str(c))
print(events)
`;
  const chunk = compile(source, '<with-enter-susp>');
  const rt1 = createRuntime({ stdout: () => {} });
  const r1 = rt1.vm.run(chunk);
  assert.equal(r1.status, 'suspended');
  assert.equal(r1.value, 'enter_wait');

  const raw = Snapshot.serialize(rt1.vm.freeze());
  let out = '';
  const rt2 = createRuntime({ stdout: t => { out += t; } });
  const r2 = rt2.vm.resume(Snapshot.deserialize(raw), 21, { chunk });
  assert.equal(r2.status, 'completed');
  assert.equal(out, "['entered:21', 'body:42', 'exited']\n");
});

test('class.__eq__ supports suspend() inside == comparison with exact execution order', () => {
  const source = `
log = []
class Box:
    def __init__(self, v):
        self.v = v
    def __eq__(self, other):
        x = suspend("eq_pause")
        log.append("inside_eq:" + str(x))
        return self.v == x

a = Box(42)
b = Box(42)
eq = (a == b)
log.append("after_eq:" + str(eq))
print(log)
`;
  const chunk = compile(source, '<eq-susp>');
  const rt1 = createRuntime({ stdout: () => {} });
  const r1 = rt1.vm.run(chunk);
  assert.equal(r1.status, 'suspended');
  assert.equal(r1.value, 'eq_pause');

  const raw = Snapshot.serialize(rt1.vm.freeze());
  let out = '';
  const rt2 = createRuntime({ stdout: t => { out += t; } });
  const r2 = rt2.vm.resume(Snapshot.deserialize(raw), 42, { chunk });
  assert.equal(r2.status, 'completed');
  assert.equal(out, "['inside_eq:42', 'after_eq:True']\n");
});

test('WASM emitter uses Python floor division (//) and modulo (%) semantics', async () => {
  let out = '';
  run(`
@wasm
def fdiv(a: int, b: int) -> int:
    return a // b

@wasm
def fmod(a: int, b: int) -> int:
    return a % b

print(fdiv(-7, 3), fmod(-7, 3), fdiv(7, -3), fmod(7, -3))
`, { stdout: t => { out += t; } });
  assert.equal(out, '-3 2 -3 -2\n');

  const { wasmBytes } = compileToWasmBytes(`
def fdiv(a: int, b: int) -> int:
    return a // b
def fmod(a: int, b: int) -> int:
    return a % b
`);
  const mod = await WebAssembly.instantiate(wasmBytes);
  assert.equal(mod.instance.exports.fdiv(-7, 3), -3);
  assert.equal(mod.instance.exports.fmod(-7, 3), 2);
  assert.equal(mod.instance.exports.fdiv(7, -3), -3);
  assert.equal(mod.instance.exports.fmod(7, -3), -2);
  assert.throws(() => mod.instance.exports.fdiv(7, 0), WebAssembly.RuntimeError);
});
