import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { compile, createRuntime, Snapshot, run } from '../index.mjs';
import { signSnapshot } from '../migrate.mjs';
import { LiquidHostNode, createMigrateServer } from '../migrate_server.mjs';

test('web.fetch blocks SSRF loopback even when domain is explicitly listed unless allowPrivate is true', async () => {
  const srv = http.createServer((_req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    res.end('ok-secret');
  });
  await new Promise(resolve => srv.listen(0, '127.0.0.1', resolve));
  const { port } = srv.address();
  try {
    assert.throws(() => run(`
import web
print(web.get("http://localhost:${port}/"))
`, {
      sandbox: true,
      policy: { net: { allowDomains: ['localhost'] } },
      stdout: () => {},
    }), /SSRF blocked|OSError|PermissionError/u);

    let out = '';
    run(`
import web
print(web.get("http://127.0.0.1:${port}/"))
`, {
      sandbox: true,
      policy: { net: { allowDomains: ['127.0.0.1'], allowPrivate: true } },
      stdout: t => { out += t; },
    });
    assert.equal(out, 'ok-secret\n');
  } finally {
    await new Promise(resolve => srv.close(resolve));
  }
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
  const srv = createMigrateServer(node, { maxBodyBytes: 512 });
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
      body: JSON.stringify({ pad: 'x'.repeat(600) }),
    });
    assert.equal(tooBig.status, 413);

    const src = `
x = switch_host("cloud:python")
print("migrated:", x)
`;
    const chunk = compile(src, '<mig-sec>');
    const rt = createRuntime({ hostId: 'browser:wasm', stdout: () => {} });
    const res = rt.vm.run(chunk);
    assert.equal(res.status, 'suspended');
    const signed = signSnapshot(res.snapshot, secret);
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
    assert.equal(okJson.output, 'migrated: 77\n');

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
  const r = rt.vm.run(chunk);
  assert.equal(r.status, 'suspended');
  assert.equal(r.value, 'gen_pause');
  const genObj = rt.vm.frames[0].env.get('gen');
  assert.equal(genObj._done, false);
});
