import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRuntime } from '../index.mjs';

test('VM enforces maxMemoryBytes on huge list repetition [0] * 10**8 with E_MEMORY_LIMIT', () => {
  const rt = createRuntime({ maxMemoryBytes: 1024 * 1024 });
  assert.throws(
    () => rt.run('x = [0] * (10 ** 8)\n'),
    (err) => err.code === 'E_MEMORY_LIMIT',
  );
});

test('VM enforces maxMemoryBytes on exponential string multiplication with E_MEMORY_LIMIT', () => {
  const rt = createRuntime({ maxMemoryBytes: 65_536 });
  assert.throws(
    () => rt.run('s = "abcd"\ncho i trong range(20):\n    s = s + s\n'),
    (err) => err.code === 'E_MEMORY_LIMIT',
  );
});

test('CLI --max-memory rejects excessive container allocation with E_MEMORY_LIMIT', () => {
  const cli = fileURLToPath(new URL('../cli.mjs', import.meta.url));
  const res = spawnSync(process.execPath, [cli, '--max-memory', '1024', '-c', 'a = [1] * 500'], { encoding: 'utf8' });
  assert.notEqual(res.status, 0);
  assert.match(res.stderr, /E_MEMORY_LIMIT/);
});
