import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawn } from 'node:child_process';
import { createSandbox, isPrivateOrLoopbackHost } from '../index.mjs';

function withTempDirs(fn) {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-policy-'));
  const allowed = path.join(base, 'allowed');
  const secret = path.join(base, 'secret');
  fs.mkdirSync(allowed);
  fs.mkdirSync(secret);
  try {
    return fn({ base, allowed, secret });
  } finally {
    fs.rmSync(base, { recursive: true, force: true });
  }
}

test('createSandbox enforces fs.read/fs.write allowlist, blocks ../ traversal, symlink escape, and path.exists leaks', () => {
  withTempDirs(({ allowed, secret }) => {
    const okFile = path.join(allowed, 'ok.txt');
    const secretFile = path.join(secret, 'top_secret.txt');
    fs.writeFileSync(okFile, 'hello-kyn', 'utf8');
    fs.writeFileSync(secretFile, 'classified', 'utf8');

    const linkFile = path.join(allowed, 'escape.txt');
    let hasSymlink = false;
    try {
      fs.symlinkSync(secretFile, linkFile);
      hasSymlink = true;
    } catch {
      hasSymlink = false;
    }

    const sb = createSandbox({
      fs: { read: [allowed], write: [allowed] },
    });

    const outFile = path.join(allowed, 'out.txt');
    sb.run(`
import path
import fs
content = đọc_tệp(${JSON.stringify(okFile)})
ghi_tệp(${JSON.stringify(outFile)}, content + "-ok")
exists_ok = path.exists(${JSON.stringify(okFile)})
`);
    assert.equal(fs.readFileSync(outFile, 'utf8'), 'hello-kyn-ok');

    const traversal = path.join(allowed, '..', 'secret', 'top_secret.txt');
    assert.throws(() => sb.run(`đọc_tệp(${JSON.stringify(traversal)})`), /PermissionError/);
    assert.throws(() => sb.run(`ghi_tệp(${JSON.stringify(traversal)}, "pwn")`), /PermissionError/);
    assert.throws(() => sb.run(`import path\npath.exists(${JSON.stringify(secretFile)})`), /PermissionError/);
    assert.throws(() => sb.run(`import fs\nfs.read(${JSON.stringify(secretFile)})`), /PermissionError/);

    if (hasSymlink) {
      assert.throws(() => sb.run(`đọc_tệp(${JSON.stringify(linkFile)})`), /PermissionError/);
    }

    const strictSb = createSandbox({ fs: { read: [], write: [] } });
    assert.throws(() => strictSb.run(`đọc_tệp(${JSON.stringify(okFile)})`), /PermissionError/);
  });
});

test('createSandbox enforces net.allowDomains and net.maxRequests against real local HTTP server', async () => {
  const serverProc = spawn(process.execPath, ['-e', `
    const http = require('node:http');
    const s = http.createServer((req, res) => {
      if (req.url === '/redir') {
        res.writeHead(302, { Location: 'http://169.254.169.254/latest/meta-data/' });
        res.end('redirecting');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'text/plain' });
      res.end('ok:' + req.url);
    });
    s.listen(0, '127.0.0.1', () => {
      console.log(JSON.stringify({ port: s.address().port }));
    });
  `], { stdio: ['ignore', 'pipe', 'pipe'] });
  const port = await new Promise((resolve, reject) => {
    let buf = '';
    serverProc.stdout.on('data', (d) => {
      buf += d.toString('utf8');
      const nl = buf.indexOf('\n');
      if (nl !== -1) resolve(JSON.parse(buf.slice(0, nl)).port);
    });
    serverProc.on('error', reject);
  });

  try {
    const sb = createSandbox({
      net: { allowDomains: ['127.0.0.1'], maxRequests: 3, timeoutMs: 3000 },
    });

    const env = sb.run(`
import web
r1 = web.get("http://127.0.0.1:${port}/one")
r2 = web.fetch("http://127.0.0.1:${port}/two")
r3 = web.fetch("http://127.0.0.1:${port}/redir")
`);
    assert.equal(env.get('r1'), 'ok:/one');
    assert.equal(env.get('r2').get('status'), 200n);
    assert.equal(env.get('r2').get('body'), 'ok:/two');
    // 3xx redirect must NOT be followed automatically
    assert.equal(env.get('r3').get('status'), 302n);

    // 4th request exceeds maxRequests=3
    assert.throws(() => sb.run(`import web\nweb.get("http://127.0.0.1:${port}/four")`), /PermissionError/);

    // Domain outside allowDomains is blocked immediately
    assert.throws(() => sb.run('import web\nweb.get("https://evil.example.com/leak")'), /PermissionError/);
  } finally {
    serverProc.kill();
  }
});

test('createSandbox blocks non-http(s) protocols and private/metadata SSRF IPs even when allowDomains is ["*"]', () => {
  const sbWildcard = createSandbox({
    net: { allowDomains: ['*'], maxRequests: 10, timeoutMs: 2000 },
  });

  assert.throws(() => sbWildcard.run('import web\nweb.fetch("file:///etc/passwd")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("ftp://example.com/a.txt")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://169.254.169.254/latest/meta-data/")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://127.0.0.1:8080/")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://localhost:8080/")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://10.0.0.1/")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://172.16.0.1/")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://192.168.1.1/")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://[::1]:8080/")'), /PermissionError/);
  assert.throws(() => sbWildcard.run('import web\nweb.fetch("http://[fc00::1]/")'), /PermissionError/);
});

test('createSandbox enforces pyBridge.allowModules, wallTimeMs, trace ring buffer, and CLI --policy', () => {
  withTempDirs(({ allowed }) => {
    const sbNoPy = createSandbox({ pyBridge: { allowModules: [] } });
    assert.throws(() => sbNoPy.run('import py_bridge'), (err) => err?.code === 'PermissionError');

    const sbMathPy = createSandbox({ pyBridge: { allowModules: ['math'] } });
    const envPy = sbMathPy.run('import py_bridge\nval = py_bridge.call_py("math", "factorial", 6)');
    assert.equal(envPy.get('val'), 720n);
    assert.throws(() => sbMathPy.run('import py_bridge\npy_bridge.call_py("json", "dumps", [1, 2])'), /PermissionError/);

    const sbTimeout = createSandbox({ limits: { maxSteps: 100_000_000, maxWallTimeMs: 40 } });
    assert.throws(() => sbTimeout.run('while True:\n    pass\n'), /maxWallTimeMs|E_TIMEOUT/);

    const sbTrace = createSandbox({ trace: true, traceLimit: 12, limits: { maxSteps: 100_000 } }, { stdout: () => {} });
    sbTrace.run(`
def add(a, b):
    return a + b
total = 0
for i in range(20):
    total += add(i, 1)
print(total)
`);
    const trace = sbTrace.getTrace();
    const stats = sbTrace.getStats();
    assert.ok(trace.length > 0 && trace.length <= 12, `trace length ${trace.length} must respect traceLimit=12`);
    assert.ok(stats.steps > 20);
    assert.ok(stats.wallTimeMs >= 0);
    assert.equal(sbTrace.call('add', [10n, 32n]), 42n);
    sbTrace.reset();
    assert.equal(sbTrace.getTrace().length, 0);
    assert.equal(sbTrace.getStats().steps, 0);

    const policyFile = path.join(allowed, 'policy.json');
    const dataFile = path.join(allowed, 'msg.txt');
    fs.writeFileSync(dataFile, 'policy-ok', 'utf8');
    fs.writeFileSync(policyFile, JSON.stringify({ fs: { read: [allowed], write: [] } }), 'utf8');
    const cliOut = execFileSync(
      process.execPath,
      ['engine/cli.mjs', '--policy', policyFile, '-c', `in(đọc_tệp(${JSON.stringify(dataFile)}))`],
      { encoding: 'utf8' },
    );
    assert.equal(cliOut.trim(), 'policy-ok');
  });
});

test('createSandbox blocks advanced SSRF IP/hostname bypass variants (trailing dot, ::ffff:, decimal/hex/octal IP, IPv6 zone ID)', () => {
  const sbWildcard = createSandbox({
    net: { allowDomains: ['*'], maxRequests: 20, timeoutMs: 2000 },
  });

  const bypassUrls = [
    'http://localhost./',
    'http://sub.localhost./',
    'http://[::ffff:127.0.0.1]/',
    'http://[::ffff:7f00:1]/',
    'http://[0:0:0:0:0:ffff:7f00:1]/',
    'http://2130706433/',
    'http://0x7f000001/',
    'http://0177.0.0.1/',
    'http://[fe80::1%25eth0]/',
  ];
  for (const url of bypassUrls) {
    assert.throws(
      () => sbWildcard.run(`import web\nweb.fetch(${JSON.stringify(url)})`),
      /PermissionError|URL không hợp lệ/,
      `Expected SSRF block for ${url}`,
    );
  }
  assert.equal(isPrivateOrLoopbackHost('localhost.'), true);
  assert.equal(isPrivateOrLoopbackHost('::ffff:127.0.0.1'), true);
  assert.equal(isPrivateOrLoopbackHost('::ffff:7f00:1'), true);
  assert.equal(isPrivateOrLoopbackHost('2130706433'), true);
  assert.equal(isPrivateOrLoopbackHost('0x7f000001'), true);
  assert.equal(isPrivateOrLoopbackHost('0177.0.0.1'), true);
  assert.equal(isPrivateOrLoopbackHost('fe80::1%eth0'), true);
});


test('createSandbox blocks ReDoS and enforces maxWallTimeMs without hanging', () => {
  const sb = createSandbox({
    limits: { maxWallTimeMs: 50 },
  });
  const t0 = performance.now();
  assert.throws(
    () => sb.run(`import re\nre.search("(a+)+$", "a" * 30 + "!")`),
    /ValueError|TimeoutError|E_WALL_TIME_LIMIT|ReDoS/,
  );
  const elapsed = performance.now() - t0;
  assert.ok(elapsed < 500, `Expected fast fail on ReDoS, got ${elapsed.toFixed(1)}ms`);

  const t1 = performance.now();
  assert.throws(
    () => sb.run(`import re\nre.search("(a|aa)+$", "a" * 30 + "!")`),
    /TimeoutError|E_WALL_TIME_LIMIT|maxWallTimeMs|ValueError/,
  );
  const elapsed2 = performance.now() - t1;
  assert.ok(elapsed2 < 500, `Expected fast fail on alternation ReDoS, got ${elapsed2.toFixed(1)}ms`);
});

test('createSandbox enforces maxMemoryBytes on fs.read and updates vm.memoryBytes', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-mem-fs-'));
  try {
    const bigFile = path.join(dir, 'big.txt');
    const smallFile = path.join(dir, 'small.txt');
    fs.writeFileSync(bigFile, 'x'.repeat(2 * 1024 * 1024), 'utf8');
    fs.writeFileSync(smallFile, 'a'.repeat(512), 'utf8');

    const sbTight = createSandbox({
      fs: { read: [dir] },
      limits: { maxMemoryBytes: 1024 },
    });
    assert.throws(
      () => sbTight.run(`import fs\nfs.read(${JSON.stringify(bigFile)})`),
      /E_MEMORY_LIMIT|MemoryError|VM memory limit exceeded|Vượt giới hạn bộ nhớ/,
    );

    const sbRoomy = createSandbox({
      fs: { read: [dir] },
      limits: { maxMemoryBytes: 1024 * 1024 },
    });
    const env = sbRoomy.run(`import fs\ns = fs.read(${JSON.stringify(smallFile)})\nn = len(s)`);
    assert.equal(env.get('n'), 512n);
    assert.ok(sbRoomy.vm.memoryBytes >= 512, `Expected memoryBytes >= 512, got ${sbRoomy.vm.memoryBytes}`);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});


test('CLI supports short flags (-s, -W, --mem, --steps, --time) and short subcommands (s, b -j, -v)', () => {
  const cliPath = path.resolve('engine/cli.mjs');
  const verOut = execFileSync(process.execPath, [cliPath, '-v'], { encoding: 'utf8' });
  assert.match(verOut, /^Kyn \d+\.\d+\.\d+/);

  const benchOut = execFileSync(process.execPath, [cliPath, 'b', '-j'], { encoding: 'utf8' });
  const benchJson = JSON.parse(benchOut);
  assert.match(String(benchJson.engine), /^\d+\.\d+\.\d+/);

  const runOut = execFileSync(
    process.execPath,
    [cliPath, '-s', '-W', '--mem', '2m', '--steps', '500k', '--time', '500ms', '-c', 'print(6 * 7)'],
    { encoding: 'utf8' },
  );
  assert.equal(runOut.trim(), '42');

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-cli-short-'));
  try {
    const f = path.join(dir, 'hi.kyn');
    fs.writeFileSync(f, 'print("short-ok")\n', 'utf8');
    const sbOut = execFileSync(process.execPath, [cliPath, 's', f], { encoding: 'utf8' });
    assert.equal(sbOut.trim(), 'short-ok');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
