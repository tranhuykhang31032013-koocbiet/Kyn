import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { isPrivateOrLoopbackHost } from '../policy.mjs';

test('CLI hỗ trợ -e / --eval và stdin -', () => {
  const evalRes = spawnSync(process.execPath, ['engine/cli.mjs', '-e', 'print(6 * 7)'], { encoding: 'utf8' });
  assert.equal(evalRes.status, 0);
  assert.equal(evalRes.stdout.trim(), '42');

  const stdinRes = spawnSync(process.execPath, ['engine/cli.mjs', '-'], {
    input: 'print(10 + 5)\n',
    encoding: 'utf8',
  });
  assert.equal(stdinRes.status, 0);
  assert.equal(stdinRes.stdout.trim(), '15');

  const helpRes = spawnSync(process.execPath, ['engine/cli.mjs', 'h'], { encoding: 'utf8' });
  assert.equal(helpRes.status, 0);
  assert.match(helpRes.stdout, /Kyn/);
});

test('isPrivateOrLoopbackHost chặn CGNAT, IPv6 multicast và IPv4-compatible', () => {
  assert.equal(isPrivateOrLoopbackHost('100.64.0.1'), true);
  assert.equal(isPrivateOrLoopbackHost('100.127.255.254'), true);
  assert.equal(isPrivateOrLoopbackHost('100.128.0.1'), false);
  assert.equal(isPrivateOrLoopbackHost('ff02::1'), true);
  assert.equal(isPrivateOrLoopbackHost('::127.0.0.1'), true);
});

test('CLI hỗ trợ version --json (v -j)', () => {
  const res = spawnSync(process.execPath, ['engine/cli.mjs', 'v', '-j'], { encoding: 'utf8' });
  assert.equal(res.status, 0);
  const data = JSON.parse(res.stdout);
  assert.equal(data.name, 'kyn-engine');
  assert.match(String(data.version), /^1\.\d+\.\d+/);
});
