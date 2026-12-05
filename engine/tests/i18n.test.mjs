import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { getLocale, setLocale, t } from '../i18n.mjs';
import { emitWasm } from '../wasm_emitter.mjs';

test('i18n defaults to English and switches to Vietnamese cleanly', () => {
  const prev = getLocale();
  try {
    setLocale(null);
    assert.equal(getLocale(), 'en');
    assert.match(t('vm.memory_limit', 200, 100), /VM memory limit exceeded/);
    assert.throws(() => emitWasm(''), /At least one function or statement/);

    setLocale('vi');
    assert.equal(getLocale(), 'vi');
    assert.match(t('vm.memory_limit', 200, 100), /Vượt giới hạn bộ nhớ VM/);
    assert.throws(() => emitWasm(''), /Cần ít nhất một hàm hoặc câu lệnh/);
  } finally {
    setLocale(prev === 'vi' ? 'vi' : null);
  }
});

test('CLI respects default en and --lang vi / KYN_LANG=vi', () => {
  const cli = fileURLToPath(new URL('../cli.mjs', import.meta.url));
  const enHelp = spawnSync(process.execPath, [cli, '--help'], { encoding: 'utf8', env: { ...process.env, KYN_LANG: '' } });
  assert.equal(enHelp.status, 0);
  assert.match(enHelp.stdout, /Independent Polyglot Programming Language/);

  const viHelp = spawnSync(process.execPath, [cli, '--lang', 'vi', '--help'], { encoding: 'utf8' });
  assert.equal(viHelp.status, 0);
  assert.match(viHelp.stdout, /Ngôn ngữ lập trình độc lập đa ngữ/);
});
