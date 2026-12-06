import test from 'node:test';
import assert from 'node:assert/strict';
import { compile, createRuntime, Snapshot, run } from '../index.mjs';
import { signSnapshot } from '../migrate.mjs';
import { LiquidHostNode, createMigrateServer } from '../migrate_server.mjs';

test('web.fetch blocks SSRF loopback even when domain is explicitly listed in allowDomains', () => {
  assert.throws(() => run(`
import web
print(web.get("http://localhost:1/"))
`, {
    sandbox: true,
    policy: { net: { allowDomains: ['localhost'] } },
    stdout: () => {},
  }), /SSRF blocked|OSError|PermissionError/u);
});

test('LiquidHostNode & createMigrateServer enforce authToken, maxBodyBytes, sandbox budgets, and replay protection', async () => {
  const secret = 'test-hmac-secret';
  const node = new LiquidHostNode({
    hostId: 'cloud:python',
    hmacSecret: secret,
    authToken: 'secret-bearer',
    maxSteps: 50,
    allowClientEntry: true,
  });
  const srv = createMigrateServer(node, { maxBodyBytes: 8192 });
  const { port } = await srv.listen();

  try {
    const unauth = await fetch(`http://127.0.0.1:${port}/kyn/migrate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    assert.equal(unauth.status, 401);

    const tooBig = await fetch(`http://127.0.0.1:${port}/kyn/migrate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer secret-bearer',
      },
      body: JSON.stringify({ pad: 'x'.repeat(9000) }),
    });
    assert.equal(tooBig.status, 413);

    const src = `
x = switch_host("cloud:python")
print("migrated:", x)
`;
    const chunk = compile(src, '<mig-sec>');
    const rt = createRuntime({ hostId: 'browser:wasm', stdout: () => {} });
    rt.vm.run(chunk);
    assert.equal(rt.vm.isSuspended, true);
    const signed = signSnapshot(rt.vm.freeze(), secret);
    const payload = JSON.stringify({
      snapshot: JSON.parse(Snapshot.serialize(signed)),
      chunkSource: src,
      resumeValue: 77,
    });

    const okRes = await fetch(`http://127.0.0.1:${port}/kyn/migrate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer secret-bearer',
      },
      body: payload,
    });
    assert.equal(okRes.status, 200);
    const okJson = await okRes.json();
    assert.equal(okJson.output, 'migrated: 77.0\n');

    const replayRes = await fetch(`http://127.0.0.1:${port}/kyn/migrate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer secret-bearer',
      },
      body: payload,
    });
    assert.equal(replayRes.status, 409);
  } finally {
    await srv.close();
  }
});

test('suspend() inside generator next() does not falsely mark generator done', () => {
  const src = `
def g():
    x = suspend("gen_pause")
    yield x + 1
gen = g()
print(next(gen))
`;
  const chunk = compile(src, '<gen-susp>');
  const rt = createRuntime({ stdout: () => {} });
  rt.vm.run(chunk);
  assert.equal(rt.vm.isSuspended, true);
  const snap = rt.vm.freeze();
  assert.equal(snap.suspendValue, 'gen_pause');
  const genObj = rt.vm.frames[0].env.get('gen');
  assert.equal(genObj._done, false);
});
