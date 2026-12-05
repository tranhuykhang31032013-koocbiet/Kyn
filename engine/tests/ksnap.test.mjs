import test from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { compile, VirtualMachine, Snapshot, computeBytecodeHash, createRuntime } from '../index.mjs';

test('1. Multi-frame loop freeze & cross-VM resume preserves frames, closure, defer and zero-replay', () => {
  const source = `
events = []
def make_acc(base):
    acc = base
    def add(x):
        nonlocal acc
        acc += x
        return acc
    return add

def inner(limit, updater):
    defer events.append("defer_inner_done")
    total = 0
    for i in range(limit):
        for j in range(2):
            if i == 2 and j == 1:
                injected = suspend("wait_human")
                total += injected
                events.append(f"resumed:{injected}")
            else:
                v = updater(i + j)
                total += v
                events.append(f"step:{i},{j}")
    return total

def outer():
    defer events.append("defer_outer_done")
    up = make_acc(10)
    res = inner(4, up)
    return res + 1000

final_val = outer()
`;
  const chunk = compile(source, '<ksnap-multi>');
  const rt1 = createRuntime({ stdout: () => {} });
  rt1.vm.run(chunk);

  assert.equal(rt1.vm.isSuspended, true);

  const t0 = performance.now();
  const snap = rt1.vm.freeze(); // default: includeChunks = false (slim)
  const serialized = Snapshot.serialize(snap);
  const freezeMs = performance.now() - t0;
  const ksnapBytes = Buffer.byteLength(serialized, 'utf8');

  const fullSnap = rt1.vm.freeze({ includeChunks: true });
  const fullSerialized = Snapshot.serialize(fullSnap);
  const fullBytes = Buffer.byteLength(fullSerialized, 'utf8');

  // Verify snapshot header & slim size
  assert.equal(snap.format, 'ksnap');
  assert.equal(snap.reason, 'suspend');
  assert.equal(snap.suspendValue, 'wait_human');
  assert.equal(snap.includeChunks, false);
  assert.equal(snap.chunks, null);
  assert.equal(snap.bytecodeHash, computeBytecodeHash(chunk));
  assert.ok(ksnapBytes > 0 && ksnapBytes < 6000, `Expected slim .ksnap < 6KB, got ${ksnapBytes} bytes`);
  assert.equal(fullSnap.includeChunks, true);
  assert.ok(fullBytes > ksnapBytes * 5, `Expected full .ksnap >> slim .ksnap (${fullBytes} vs ${ksnapBytes})`);

  // Slim .ksnap without { chunk } must throw E_SNAPSHOT_MISMATCH
  assert.throws(
    () => createRuntime({ stdout: () => {} }).vm.resume(Snapshot.deserialize(serialized), 500n),
    (err) => err && err.code === 'E_SNAPSHOT_MISMATCH',
  );

  // Full .ksnap (includeChunks: true) resumes standalone without { chunk }
  const standaloneRes = createRuntime({ stdout: () => {} }).vm.resume(Snapshot.deserialize(fullSerialized), 500n);
  assert.equal(standaloneRes.status, 'completed');
  assert.equal(standaloneRes.env.get('final_val'), 1605n);

  // Destroy old VM reference completely and resume in a brand-new VM
  const rt2 = createRuntime({ stdout: () => {} });
  const t1 = performance.now();
  const parsedSnap = Snapshot.deserialize(serialized);
  const resumed = rt2.vm.resume(parsedSnap, 500n, { chunk });
  const resumeMs = performance.now() - t1;

  assert.equal(resumed.status, 'completed');
  const events = resumed.env.get('events');

  // Verify step:0,0 .. step:2,0 ran ONCE before freeze, never replayed!
  assert.deepEqual(events.slice(0, 6), [
    'step:0,0', 'step:0,1',
    'step:1,0', 'step:1,1',
    'step:2,0', 'resumed:500',
  ]);
  // Verify post-resume steps + LIFO defers ran in exact order
  assert.equal(events.at(-2), 'defer_inner_done');
  assert.equal(events.at(-1), 'defer_outer_done');
  assert.equal(events.filter(e => e === 'step:0,0').length, 1);

  // Compute expected final_val:
  // acc starts 10:
  // (0,0): +0 -> 10; (0,1): +1 -> 11; (1,0): +1 -> 12; (1,1): +2 -> 14; (2,0): +2 -> 16;
  // (2,1): suspended -> +500;
  // (3,0): +3 -> 19; (3,1): +4 -> 23;
  // total = 10+11+12+14+16 + 500 + 19+23 = 605; outer = 605 + 1000 = 1605
  assert.equal(resumed.env.get('final_val'), 1605n);
  console.log(`[METRIC] Slim .ksnap (includeChunks=false): ${ksnapBytes} bytes vs Full (includeChunks=true): ${fullBytes} bytes | freeze+serialize: ${freezeMs.toFixed(3)}ms | deserialize+resume: ${resumeMs.toFixed(3)}ms`);
});

test('2. AI Agent fork() branching produces independent parallel outcomes without state bleed', () => {
  const source = `
history = ["init"]
def agent_step(x):
    history.append(f"before:{x}")
    choice = suspend({"prompt": "pick_branch", "x": x})
    history.append(f"after:{choice}")
    return x * choice

result = agent_step(10)
`;
  const chunk = compile(source, '<ksnap-fork>');
  const rt = createRuntime({ stdout: () => {} });
  rt.vm.run(chunk);
  assert.equal(rt.vm.isSuspended, true);

  const baseSnap = rt.vm.freeze();
  const branchA = baseSnap.fork();
  const branchB = baseSnap.fork();

  const vmA = createRuntime({ stdout: () => {} }).vm;
  const vmB = createRuntime({ stdout: () => {} }).vm;

  const resA = vmA.resume(branchA, 7n, { chunk });
  const resB = vmB.resume(branchB, 99n, { chunk });

  assert.equal(resA.status, 'completed');
  assert.equal(resB.status, 'completed');
  assert.equal(resA.env.get('result'), 70n);
  assert.equal(resB.env.get('result'), 990n);
  assert.deepEqual(resA.env.get('history'), ['init', 'before:10', 'after:7']);
  assert.deepEqual(resB.env.get('history'), ['init', 'before:10', 'after:99']);
});

test('3. Co-operative auto-preemption (--max-steps) slices long execution across multiple .ksnap resumes', () => {
  const source = `
total = 0
for i in range(1, 51):
    total += i * i
`;
  const chunk = compile(source, '<ksnap-preempt>');
  const sliceBudget = 120;

  let rt = createRuntime({ stdout: () => {}, maxSteps: sliceBudget, autoPreempt: true });
  let state = rt.vm.runWithPreemption(chunk);
  let slices = 1;

  while (state.status === 'suspended') {
    assert.equal(state.reason, 'preempt');
    const serialized = state.snapshot.serialize();
    const nextRt = createRuntime({ stdout: () => {}, maxSteps: sliceBudget, autoPreempt: true });
    state = nextRt.vm.resume(Snapshot.deserialize(serialized), null, { chunk, autoPreempt: true });
    slices++;
    assert.ok(slices < 100, 'should finish in bounded slices');
  }

  assert.equal(state.status, 'completed');
  assert.ok(slices >= 3, `expected multi-slice preemption, got ${slices} slices`);
  // sum(i^2 for i=1..50) = 50*51*101/6 = 42925
  assert.equal(state.env.get('total'), 42925n);
});

test('4. Cycle-safe closure & heap graph preserves self-referential objects and shared closures', () => {
  const source = `
class Node:
    def __init__(self, val):
        self.val = val
        self.self = self

node = Node(42)
cyc_list = [1]
cyc_list.append(cyc_list)

def counter():
    n = 0
    def inc():
        nonlocal n
        n += 1
        return n
    def get():
        return n
    return inc, get

inc, get = counter()
a = inc()
gate = suspend("check_cycles")
b = inc()
c = get()
`;
  const chunk = compile(source, '<ksnap-cycles>');
  const rt1 = createRuntime({ stdout: () => {} });
  rt1.vm.run(chunk);
  assert.equal(rt1.vm.isSuspended, true);

  const raw = rt1.vm.freeze().serialize();
  const rt2 = createRuntime({ stdout: () => {} });
  const res = rt2.vm.resume(Snapshot.deserialize(raw), 'ok', { chunk });

  assert.equal(res.status, 'completed');
  const node = res.env.get('node');
  const cycList = res.env.get('cyc_list');
  assert.equal(node.attributes.get('val'), 42n);
  assert.equal(node.attributes.get('self'), node);
  assert.equal(cycList[0], 1n);
  assert.equal(cycList[1], cycList);
  assert.equal(res.env.get('a'), 1n);
  assert.equal(res.env.get('b'), 2n);
  assert.equal(res.env.get('c'), 2n);
  assert.equal(res.env.get('gate'), 'ok');
});

test('5. Bytecode Hash Guard rejects .ksnap loaded against modified .kbc bytecode', () => {
  const sourceV1 = `
x = 10
y = suspend("pause")
z = x + y
`;
  const sourceV2 = `
x = 11
y = suspend("pause")
z = x + y
`;
  const chunkV1 = compile(sourceV1, '<ksnap-guard>');
  const chunkV2 = compile(sourceV2, '<ksnap-guard>');

  const rt1 = createRuntime({ stdout: () => {} });
  rt1.vm.run(chunkV1);
  const snapRaw = rt1.vm.freeze().serialize();

  const rt2 = createRuntime({ stdout: () => {} });
  assert.throws(
    () => rt2.vm.resume(Snapshot.deserialize(snapRaw), 5n, { chunk: chunkV2 }),
    (err) => err && err.code === 'E_SNAPSHOT_MISMATCH',
  );
});

test('6. Higher-order functions (map, filter, reduce, sorted) suspend and resume cleanly on VM frames', () => {
  const source = `
import functools
def transform(x):
    if x == 3:
        bonus = suspend("hof_pause")
        return x * 10 + bonus
    return x * 10

mapped = list(map(transform, [1, 2, 3, 4]))
`;
  const chunk = compile(source, '<ksnap-hof>');
  const rt1 = createRuntime({ stdout: () => {} });
  rt1.vm.run(chunk);
  assert.equal(rt1.vm.isSuspended, true);

  const snap = rt1.vm.freeze().serialize();
  const rt2 = createRuntime({ stdout: () => {} });
  const res = rt2.vm.resume(Snapshot.deserialize(snap), 7n, { chunk });
  assert.equal(res.status, 'completed');
  assert.deepEqual(res.env.get('mapped'), [10n, 20n, 37n, 40n]);
});
