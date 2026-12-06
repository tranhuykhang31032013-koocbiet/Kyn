import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DurableAgentRunner, MemorySnapshotStore, FileSnapshotStore } from '../agent.mjs';

test('1. DurableAgentRunner human-in-the-loop ask_human() freeze & zero-replay resume', async () => {
  const source = `
trace = []
def workflow(amount):
    trace.append("step1:validate")
    if amount > 100:
        decision = ask_human("Approve payment?", ["yes", "no"])
        trace.append(f"step2:{decision}")
        return decision
    return "auto"

res = workflow(250)
`;
  const store = new MemorySnapshotStore();
  const runner1 = new DurableAgentRunner({ source, filename: '<hitl>', store });
  const paused = await runner1.start({}, 'run-hitl-1');

  assert.equal(paused.status, 'suspended');
  assert.equal(paused.kind, 'human_approval');
  assert.equal(paused.prompt, 'Approve payment?');
  assert.deepEqual(paused.options, ['yes', 'no']);
  assert.ok(paused.bytes > 0 && paused.bytes < 8192);

  // Resume from a completely separate runner instance sharing only the store
  const runner2 = new DurableAgentRunner({ source, filename: '<hitl>', store });
  const done = await runner2.resume('run-hitl-1', 'yes');

  assert.equal(done.status, 'completed');
  assert.equal(done.env.get('res'), 'yes');
  const trace = done.env.get('trace');
  assert.deepEqual(trace, ['step1:validate', 'step2:yes']);
});

test('2. DurableAgentRunner durable_call() executes host effect once without replay', async () => {
  let llmCalls = 0;
  const source = `
answer = durable_call("llm", {"prompt": "2+2?"})
approved = ask_human("Send answer?")
final = f"{answer}:{approved}"
`;
  const store = new MemorySnapshotStore();
  const runner = new DurableAgentRunner({
    source,
    store,
    effectHandlers: {
      llm: async (payload) => {
        llmCalls++;
        return `4_for_${payload.prompt}`;
      },
    },
  });

  const paused = await runner.start({}, 'run-effect-1');
  assert.equal(paused.status, 'suspended');
  assert.equal(llmCalls, 1);

  const done = await runner.resume('run-effect-1', 'ok');
  assert.equal(done.status, 'completed');
  assert.equal(llmCalls, 1); // never replayed!
  assert.equal(done.env.get('final'), '4_for_2+2?:ok');
});

test('3. DurableAgentRunner fork() creates isolated parallel branches', async () => {
  const source = `
log = ["start"]
choice = ask_human("Pick path")
log.append(f"picked:{choice}")
score = 100 if choice == "A" else 200
`;
  const store = new MemorySnapshotStore();
  const runner = new DurableAgentRunner({ source, store });
  await runner.start({}, 'base-run');

  const resA = await runner.fork('base-run', 'branch-A', 'A', { autoResume: true });
  const resB = await runner.fork('base-run', 'branch-B', 'B', { autoResume: true });

  assert.equal(resA.status, 'completed');
  assert.equal(resB.status, 'completed');
  assert.equal(resA.env.get('score'), 100n);
  assert.equal(resB.env.get('score'), 200n);
  assert.deepEqual(resA.env.get('log'), ['start', 'picked:A']);
  assert.deepEqual(resB.env.get('log'), ['start', 'picked:B']);
});

test('4. DurableAgentRunner checkpoint() + rewind() Time-Travel', async () => {
  const source = `
checkpoint("cp0")
x = ask_human("First value?")
y = x + 10
`;
  const store = new MemorySnapshotStore();
  const runner = new DurableAgentRunner({ source, store });
  const paused = await runner.start({}, 'run-tt');
  assert.equal(paused.status, 'suspended');

  const done1 = await runner.resume('run-tt', 5);
  assert.equal(done1.env.get('y'), 15n);

  // Rewind back to stepIndex 1 (the ask_human suspension) on a new branch and inject 90
  const rewound = await runner.rewind('run-tt', 1, 90, { targetRunId: 'run-tt-rewound' });
  assert.equal(rewound.status, 'completed');
  assert.equal(rewound.env.get('y'), 100n);
});

test('5. FileSnapshotStore persists .ksnap runs across disk restarts', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-agent-store-'));
  try {
    const source = `
v = ask_human("Enter code")
out = v * 2
`;
    const store1 = new FileSnapshotStore(tmpDir);
    const r1 = new DurableAgentRunner({ source, store: store1 });
    const paused = await r1.start({}, 'disk-run-1');
    assert.equal(paused.status, 'suspended');
    assert.ok(store1.list().includes('disk-run-1'));

    const store2 = new FileSnapshotStore(tmpDir);
    const r2 = new DurableAgentRunner({ source, store: store2 });
    const done = await r2.resume('disk-run-1', 21);
    assert.equal(done.status, 'completed');
    assert.equal(done.env.get('out'), 42n);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
