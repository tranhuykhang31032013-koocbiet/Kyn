import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  compile,
  createRuntime,
  Snapshot,
  HostResourceRegistry,
  signSnapshot,
  verifySnapshotCustody,
  sealValue,
  unsealValue,
} from '../index.mjs';
import { LiquidHostNode, createMigrateServer } from '../migrate_server.mjs';

test('1. current_host() and idempotent switch_host() across browser <-> cloud:python with zero-replay & try/finally', () => {
  const source = `
events = []
def run_flow():
    defer events.append(f"defer:{current_host()}")
    try:
        events.append(f"start:{current_host()}")
        switch_host("browser")
        events.append("still_browser_noop")
        for i in range(3):
            switch_host("cloud:python")
            events.append(f"cloud_step:{i}:{current_host()}")
            if i == 1:
                switch_host("browser")
                events.append(f"browser_confirm:{i}:{current_host()}")
        switch_host("cloud:python")
        events.append(f"cloud_commit:{current_host()}")
        switch_host("browser")
        events.append(f"browser_done:{current_host()}")
    finally:
        events.append(f"finally:{current_host()}")

run_flow()
`;
  const chunk = compile(source, '<liquid-flow>');
  const browserRt = createRuntime({ hostId: 'browser', stdout: () => {} });
  const runEnv1 = browserRt.vm.run(chunk);
  let res = browserRt.vm.isSuspended ? { status: 'suspended', reason: browserRt.vm._suspended.reason, targetHost: browserRt.vm._suspended.targetHost, snapshot: browserRt.vm.freeze() } : { status: 'completed', env: runEnv1 };
  let hops = 0;

  while (res.status === 'suspended') {
    assert.equal(res.reason, 'migrate');
    const serialized = Snapshot.serialize(res.snapshot);
    assert.ok(Buffer.byteLength(serialized, 'utf8') < 6500, `Expected slim .ksnap < 6.5KB, got ${Buffer.byteLength(serialized, 'utf8')}`);
    hops++;
    const nextHost = res.targetHost;
    const nextRt = createRuntime({ hostId: nextHost, stdout: () => {} });
    res = nextRt.vm.resume(Snapshot.deserialize(serialized), null, { chunk, hostId: nextHost });
  }

  assert.equal(hops, 4);
  assert.equal(res.status, 'completed');
  const events = res.env.get('events');
  assert.deepEqual(events, [
    'start:browser',
    'still_browser_noop',
    'cloud_step:0:cloud:python',
    'cloud_step:1:cloud:python',
    'browser_confirm:1:browser',
    'cloud_step:2:cloud:python',
    'cloud_commit:cloud:python',
    'browser_done:browser',
    'finally:browser',
    'defer:browser',
  ]);
  assert.equal(events.filter(e => e === 'cloud_step:0:cloud:python').length, 1);
});

test('2. HostRef isolates local capabilities across hosts and enforces TTL lease expiry', async () => {
  const cloudRegistry = new HostResourceRegistry();
  const source = `
switch_host("cloud:python")
conn = host_ref({"db": "prod-pg", "secret_handle": 123}, 5000, "PgPool")
switch_host("browser")
`;
  const chunk = compile(source, '<hostref>');
  const rt1 = createRuntime({ hostId: 'browser', stdout: () => {} });
  rt1.vm.run(chunk);
  const r1 = { status: rt1.vm.isSuspended ? 'suspended' : 'completed', targetHost: rt1.vm._suspended?.targetHost, snapshot: rt1.vm.freeze() };
  assert.equal(r1.targetHost, 'cloud:python');

  const rt2 = createRuntime({ hostId: 'cloud:python', hostRegistry: cloudRegistry, stdout: () => {} });
  const r2 = rt2.vm.resume(Snapshot.deserialize(Snapshot.serialize(r1.snapshot)), null, {
    chunk,
    hostId: 'cloud:python',
    hostRegistry: cloudRegistry,
  });
  assert.equal(r2.targetHost, 'browser');

  const rt3 = createRuntime({ hostId: 'browser', stdout: () => {} });
  const r3 = rt3.vm.resume(Snapshot.deserialize(Snapshot.serialize(r2.snapshot)), null, { chunk, hostId: 'browser' });
  assert.equal(r3.status, 'completed');
  const connRef = r3.env.get('conn');
  assert.throws(() => new HostResourceRegistry().resolve(connRef, 'browser'), /E_HOST_CAPABILITY/);

  const resolved = cloudRegistry.resolve(connRef, 'cloud:python');
  assert.equal(resolved.get('db'), 'prod-pg');

  const shortRef = cloudRegistry.register('cloud:python', { temp: true }, 5, 'Temp');
  await new Promise(r => setTimeout(r, 20));
  assert.throws(() => cloudRegistry.resolve(shortRef, 'cloud:python'), /E_LEASE_EXPIRED/);
});

test('3. SealedBox AEAD protects server secrets across untrusted browser hop and rejects tampering', () => {
  const secretKey = 'super-secret-cloud-aead-key';
  const source = `
switch_host("cloud:python")
box = seal_box({"user": "alice", "tier": "vip", "score": 99}, "k1")
switch_host("browser")
seen_key = box.key_id
switch_host("cloud:python")
opened = unseal_box(box)
`;
  const chunk = compile(source, '<sealedbox>');
  let rt = createRuntime({ hostId: 'browser', sealedKey: secretKey, stdout: () => {} });
  const runEnv = rt.vm.run(chunk);
  let res = rt.vm.isSuspended ? { status: 'suspended', reason: rt.vm._suspended.reason, sourceHost: rt.vm._suspended.sourceHost, targetHost: rt.vm._suspended.targetHost, snapshot: rt.vm.freeze() } : { status: 'completed', env: runEnv };
  while (res.status === 'suspended') {
    const ser = Snapshot.serialize(res.snapshot);
    if (res.sourceHost === 'cloud:python' && res.targetHost === 'browser') {
      assert.equal(ser.includes('alice'), false);
      assert.equal(ser.includes('vip'), false);
    }
    const nextHost = res.targetHost;
    rt = createRuntime({
      hostId: nextHost,
      sealedKey: nextHost === 'cloud:python' ? secretKey : 'wrong-browser-key',
      stdout: () => {},
    });
    res = rt.vm.resume(Snapshot.deserialize(ser), null, { chunk, hostId: nextHost });
  }
  assert.equal(res.status, 'completed');
  assert.equal(res.env.get('seen_key'), 'k1');
  const opened = res.env.get('opened');
  assert.equal(opened.get('user'), 'alice');
  assert.equal(opened.get('score'), 99n);

  const box = sealValue({ ok: true }, secretKey, 'k1');
  box.ciphertext = 'AAAA' + box.ciphertext.slice(4);
  assert.throws(() => unsealValue(box, secretKey), (err) => err.code === 'E_SEALED_BOX_INVALID');
});

test('4. Split-Custody Verification validates HMAC signature, rejects tampered IP, and flags client entry', () => {
  const hmacSecret = 'hmac-split-custody-secret';
  const source = `
x = 10
switch_host("cloud:python")
y = x + 32
`;
  const chunk = compile(source, '<custody>');
  const rt = createRuntime({ hostId: 'browser', stdout: () => {} });
  rt.vm.run(chunk);
  const r1 = { status: rt.vm.isSuspended ? 'suspended' : 'completed', snapshot: rt.vm.freeze() };

  const clientRes = verifySnapshotCustody(r1.snapshot, {
    hmacSecret,
    chunk,
    expectedTargetHost: 'cloud:python',
    allowClientEntry: true,
  });
  assert.equal(clientRes.tainted, true);

  assert.throws(() => verifySnapshotCustody(r1.snapshot, {
    hmacSecret,
    chunk,
    expectedTargetHost: 'cloud:python',
    allowClientEntry: false,
  }), (err) => err.code === 'E_CUSTODY_INVALID');

  const signed = signSnapshot(r1.snapshot.fork(), hmacSecret);
  const verified = verifySnapshotCustody(signed, { hmacSecret, chunk, expectedTargetHost: 'cloud:python' });
  assert.equal(verified.tainted, false);

  const tampered = Snapshot.deserialize(Snapshot.serialize(signed));
  tampered.frames[0].ip = 0;
  assert.throws(() => verifySnapshotCustody(tampered, { hmacSecret, chunk }), (err) => err.code === 'E_CUSTODY_INVALID');
});

test('5. @wasm pure-leaf static guard rejects switch_host and suspend at compile time', () => {
  assert.throws(() => compile(`
@wasm
def bad_leaf(x):
    switch_host("cloud:python")
    return x + 1
`, '<bad-wasm>'), /pure-leaf.*switch_host/i);

  assert.throws(() => compile(`
@wasm
def bad_suspend(x):
    return suspend(x)
`, '<bad-wasm-2>'), /pure-leaf.*suspend/i);
});

test('6. Live HTTP /kyn/migrate server + WAL recovery survives simulated kill -9 with zero-replay', async () => {
  const walDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-liquid-wal-'));
  const hmacSecret = 'server-hmac-secret';
  const source = fs.readFileSync(path.resolve('demo_samples/demo_liquid_hybrid_audit.kyn'), 'utf8') + `
out = hybrid_audit_pipeline("DOC-1", ["SSN:123 clause", "SSN:456 clause"], [20, 95], {1: "approve"})
`;
  const chunk = compile(source, '<http-demo>');

  const node = new LiquidHostNode({
    hostId: 'cloud:python',
    hmacSecret,
    walDir,
    allowClientEntry: true,
  });
  node.registerSource(source, '<http-demo>');
  const srv = createMigrateServer(node);
  const { port } = await srv.listen();

  try {
    const browserRt = createRuntime({ hostId: 'browser', stdout: () => {} });
    browserRt.vm.run(chunk);
    const res = { status: 'suspended', targetHost: browserRt.vm._suspended?.targetHost, snapshot: browserRt.vm.freeze() };
    assert.equal(res.targetHost, 'cloud:python');

    const resp1 = await fetch(`http://127.0.0.1:${port}/kyn/migrate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        runId: 'run-demo-1',
        snapshot: JSON.parse(Snapshot.serialize(res.snapshot)),
      }),
    });
    const data1 = await resp1.json();
    assert.equal(data1.ok, true);
    assert.equal(data1.tainted, true);
    assert.equal(data1.targetHost, 'browser');
    assert.ok(data1.snapBytes > 0 && data1.snapBytes < 8000);

    const walRecord = node.walStore.load('run-demo-1');
    assert.equal(walRecord.status, 'suspended');
    assert.ok(walRecord.snapshotJson);

    const browserRt2 = createRuntime({ hostId: 'browser', stdout: () => {} });
    const res2 = browserRt2.vm.resume(Snapshot.deserialize(JSON.stringify(data1.snapshot)), null, { chunk, hostId: 'browser' });
    assert.equal(res2.targetHost, 'cloud:python');

    const nodeRestarted = new LiquidHostNode({
      hostId: 'cloud:python',
      hmacSecret,
      walDir,
      allowClientEntry: true,
    });
    nodeRestarted.registerSource(source, '<http-demo>');
    const res3 = nodeRestarted.handleMigrate({
      runId: 'run-demo-1',
      snapshot: res2.snapshot,
    });
    assert.equal(res3.tainted, true);
    assert.equal(res3.targetHost, 'browser');

    const browserRt3 = createRuntime({ hostId: 'browser', stdout: () => {} });
    const finalRes = browserRt3.vm.resume(Snapshot.deserialize(JSON.stringify(res3.snapshot)), null, { chunk, hostId: 'browser' });
    assert.equal(finalRes.status, 'completed');
    const out = finalRes.env.get('out');
    assert.equal(out.get('status'), 'committed');
    assert.deepEqual(out.get('log'), [
      'cloud:score:0:20',
      'cloud:score:1:95',
      'browser:confirm:1:approve',
      'cloud:commit:DOC-1',
      'browser:receipt:DOC-1',
      'finally:browser',
    ]);
  } finally {
    await srv.close();
    fs.rmSync(walDir, { recursive: true, force: true });
  }
});

test('7. Slim .ksnap custody check catches tampered nested function frame IP via indexChunkTree.idToChunk', () => {
  const hmacSecret = 'nested-ip-secret';
  const source = `
def inner():
    switch_host("cloud:python")
    return 42

res = inner()
`;
  const chunk = compile(source, '<nested-ip>');
  const rt = createRuntime({ hostId: 'browser', stdout: () => {} });
  rt.vm.run(chunk);
  const signed = signSnapshot(rt.vm.freeze({ includeChunks: false }), hmacSecret);
  assert.equal(signed.chunks, null);
  assert.ok(signed.frames.length >= 2);

  const tampered = Snapshot.deserialize(Snapshot.serialize(signed));
  tampered.frames[tampered.frames.length - 1].ip = 999;
  assert.throws(
    () => verifySnapshotCustody(tampered, { hmacSecret, chunk, expectedTargetHost: 'cloud:python' }),
    (err) => err.code === 'E_CUSTODY_INVALID',
  );
});

test('8. Suspend/resume inside except E as e cleans up bound handler var and vm._exceptions stack', () => {
  const source = `
out = []
try:
    raise ValueError("boom")
except ValueError as err:
    out.append(str(err))
    switch_host("cloud:python")
    out.append(current_host())

after_has_err = "err" in globals()
`;
  const chunk = compile(source, '<except-suspend>');
  const rt1 = createRuntime({ hostId: 'browser', stdout: () => {} });
  rt1.vm.run(chunk);
  assert.equal(rt1.vm.isSuspended, true);
  const ser = Snapshot.serialize(rt1.vm.freeze({ includeChunks: false }));

  const rt2 = createRuntime({ hostId: 'cloud:python', stdout: () => {} });
  const r2 = rt2.vm.resume(Snapshot.deserialize(ser), null, { chunk, hostId: 'cloud:python' });
  assert.equal(r2.status, 'completed');
  assert.deepEqual(r2.env.get('out'), ['boom', 'cloud:python']);
  assert.equal(r2.env.get('after_has_err'), false);
  assert.equal(rt2.vm._exceptions.length, 0);
});
