import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRuntime } from '../index.mjs';

test('CLI kyn init scaffolds kyn.toml and main.kyn and runs cleanly', () => {
  const cli = fileURLToPath(new URL('../cli.mjs', import.meta.url));
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-init-'));
  const initRes = spawnSync(process.execPath, [cli, 'init', tmpDir], { encoding: 'utf8' });
  assert.equal(initRes.status, 0, initRes.stderr);
  assert.ok(fs.existsSync(path.join(tmpDir, 'kyn.toml')));
  assert.ok(fs.existsSync(path.join(tmpDir, 'main.kyn')));

  const runRes = spawnSync(process.execPath, [cli, path.join(tmpDir, 'main.kyn')], { encoding: 'utf8' });
  assert.equal(runRes.status, 0, runRes.stderr);
  assert.match(runRes.stdout, /Hello from Kyn, World/);
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('Runtime resolves modules from kyn_modules/ and kyn.toml path dependencies', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-mod-'));
  const kmDir = path.join(tmpDir, 'kyn_modules');
  const libDir = path.join(tmpDir, 'vendor', 'mathx');
  fs.mkdirSync(kmDir, { recursive: true });
  fs.mkdirSync(libDir, { recursive: true });
  fs.writeFileSync(path.join(kmDir, 'greeter.kyn'), 'def chào(tên):\n    return "Hi " + tên\n', 'utf8');
  fs.writeFileSync(path.join(libDir, 'calc.kyn'), 'def gấp_đôi(x):\n    return x * 2\n', 'utf8');
  fs.writeFileSync(path.join(tmpDir, 'kyn.toml'), '[package]\nname = "demo"\nversion = "0.1.0"\n\n[dependencies]\ncalc = { path = "vendor/mathx" }\n', 'utf8');
  const entry = path.join(tmpDir, 'app.kyn');
  const src = 'import greeter\nimport calc\nprint(greeter.chào("Kyn"), calc.gấp_đôi(21))\n';
  fs.writeFileSync(entry, src, 'utf8');

  const out = [];
  const rt = createRuntime({ stdout: (line) => out.push(line) });
  rt.run(src, { filename: entry });
  assert.equal(out.join('\n').trim(), 'Hi Kyn 42');
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('CLI lint, wasm, and doctor commands work end-to-end', async () => {
  const { execFileSync } = await import('node:child_process');
  const fs = await import('node:fs');
  const os = await import('node:os');
  const path = await import('node:path');
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-cli-'));
  const kynFile = path.join(tmpDir, 'calc.kyn');
  const wasmFile = path.join(tmpDir, 'calc.wasm');
  fs.writeFileSync(kynFile, 'def add(a, b):\n    return a + b\n', 'utf8');

  const lintOut = execFileSync(process.execPath, ['engine/cli.mjs', 'lint', kynFile, '--json'], { encoding: 'utf8' });
  const lintJson = JSON.parse(lintOut);
  assert.equal(lintJson.ok, true);

  const wasmOut = execFileSync(process.execPath, ['engine/cli.mjs', 'wasm', kynFile, '-o', wasmFile], { encoding: 'utf8' });
  assert.match(wasmOut, /Built WASM:/);
  assert.equal(fs.existsSync(wasmFile), true);

  const docOut = execFileSync(process.execPath, ['engine/cli.mjs', 'doctor', '--json'], { encoding: 'utf8' });
  const docJson = JSON.parse(docOut);
  assert.equal(docJson.ok, true);
});
