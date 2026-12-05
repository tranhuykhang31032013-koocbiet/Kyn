#!/usr/bin/env node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { createInterface } from 'node:readline/promises';
import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';
import { Environment } from './values.mjs';
import { emitWasm } from './wasm_emitter.mjs';
import { t, setLocale } from './i18n.mjs';
import {
  createRuntime, compile, parse, lex, disassemble, formatDiagnostic,
  serializeArtifact, deserializeArtifact, optimizeBytecode, VERSION, BYTECODE_VERSION, KynError,
} from './index.mjs';

const HELP = `Kyn ${VERSION} — lõi ngôn ngữ độc lập, không cần Python

  kyn <tệp.kyn> [-- đối_số...]    Chạy tệp nguồn hoặc bytecode .kbc
  kyn -c "mã tiếng Việt" [--check] Chạy mã trực tiếp (như python -c)
  kyn check <tệp.kyn>              Chỉ kiểm tra cú pháp, không thực thi
  kyn compile <tệp.kyn> -o <tệp.kbc>
                                    Biên dịch sang bytecode có kiểm tra
  kyn run <tệp.kyn|tệp.kbc>        Chạy rõ ràng (tương đương mặc định)
  kyn dis <tệp.kyn|tệp.kbc>        Disassemble bytecode ra màn hình
  kyn tokens|ast <tệp.kyn>         Xuất tokens/AST dạng JSON (cho tool)
  kyn fmt <tệp.kyn> [--check] [--write]
                                    Định dạng nhẹ (LF, 4 spaces, newline cuối)
  kyn repl                         REPL tương tác (lịch sử + Tab completion)
  kyn lsp                          Máy chủ ngôn ngữ (stdio, JSON-RPC)
  kyn build <tệp.kyn> --target wasm [-o out.wasm]
                                    Biên dịch tập con số học/vòng lặp sang WebAssembly (.wasm)
  kyn bench [--json]               Benchmark VM (trung vị, 3 warmups + 7 samples)
  kyn doctor [--json]              Bác sĩ chẩn đoán lõi (Node, compile, artifact)
  kyn info                         Thông tin phiên bản/tính năng (JSON)
  kyn version                      In phiên bản (alias --version)

  --max-steps N       Ngân sách opcode mỗi lần chạy (mặc định 10000000)
  --max-frames N      Giới hạn lời gọi lồng nhau (mặc định 256)
  --max-memory N      Giới hạn bộ nhớ VM tính theo byte (mặc định 134217728 = 128MB)
  --check             Biên dịch nhưng không thực thi
  --opt               Gấp hằng số + loại bỏ mã chết bytecode (an toàn)
  --json              Xuất JSON cho bench/doctor
  --version           Phiên bản lõi

REPL: :help xem lệnh, :clear xóa màn hình, :info thông tin, :quit thoát.
Bridge hệ sinh thái cũ: python -m kyn <tệp.kyn>
Lõi mới không tự chuyển sang Python khi gặp tính năng chưa hỗ trợ.
`;

function atomicWrite(filename, content) {
  const target = path.resolve(filename);
  const temp = path.join(path.dirname(target), `.${path.basename(target)}.${randomUUID()}.tmp`);
  try {
    fs.writeFileSync(temp, content, { encoding: 'utf8', flag: 'wx' });
    fs.renameSync(temp, target);
  } finally {
    if (fs.existsSync(temp)) fs.unlinkSync(temp);
  }
}

function parseScaledInt(raw, arg, multipliers) {
  const m = /^([1-9][0-9]*)([a-zA-Z]*)$/u.exec(String(raw).trim());
  if (!m) throw new KynError('E_CLI', t('cli.invalid_positive_int', arg));
  const num = Number(m[1]);
  const suffix = m[2].toLowerCase();
  const mult = suffix === '' ? 1 : multipliers[suffix];
  if (!mult || !Number.isSafeInteger(num * mult)) throw new KynError('E_CLI', t('cli.invalid_positive_int', arg));
  return num * mult;
}

const CLI_CMD_ALIASES = {
  r: 'run',
  c: 'compile',
  f: 'fmt',
  l: 'lint',
  t: 'test',
  d: 'doctor',
  b: 'bench',
  i: 'init',
  v: 'version',
};

function argumentsOf(argv) {
  const options = { check: false, optimize: false, sandbox: false, policyFile: null, policy: null, wasmOffload: false, trace: false, traceLimit: 1000, maxWallTimeMs: null, maxSteps: 10_000_000, maxFrames: 256, maxMemoryBytes: 128 * 1024 * 1024, target: null, output: null, command: null, json: false, write: false, programArgs: [] };
  const positional = [];
  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index];
    if (arg === '--') { options.programArgs = argv.slice(index + 1); break; }
    if (arg === '--check') { options.check = true; continue; }
    if (arg === '--opt' || arg === '-O') { options.optimize = true; continue; }
    if (arg === '--sandbox' || arg === '-s') { options.sandbox = true; continue; }
    if (arg === '--wasm-jit' || arg === '-W') { options.wasmOffload = true; continue; }
    if (arg === '--trace' || arg === '-T') { options.trace = true; continue; }
    if (arg === '--policy' || arg === '-p') {
      const next = argv[++index];
      if (!next) throw new KynError('E_CLI', 'Missing path after --policy');
      options.policyFile = next;
      options.sandbox = true;
      continue;
    }
    if (arg.startsWith('--policy=')) {
      options.policyFile = arg.slice('--policy='.length);
      options.sandbox = true;
      continue;
    }
    if (arg === '--json' || arg === '-j') { options.json = true; continue; }
    if (arg === '--write' || arg === '-w') { options.write = true; continue; }
    if (['-c', '--command', '-e', '--eval', '-o', '--output', '--max-steps', '--steps', '--max-frames', '--frames', '--max-memory', '--mem', '--max-wall-time', '--time', '--timeout', '--target', '--lang'].includes(arg)) {
      if (index + 1 >= argv.length) throw new KynError('E_CLI', t('cli.missing_value', arg));
      const value = argv[++index];
      if (arg === '-c' || arg === '--command' || arg === '-e' || arg === '--eval') options.command = value;
      else if (arg === '-o' || arg === '--output') options.output = value;
      else if (arg === '--target') options.target = value;
      else if (arg === '--lang') {
        if (!['en', 'vi'].includes(value.toLowerCase())) throw new KynError('E_CLI', t('cli.invalid_lang', value));
        setLocale(value.toLowerCase());
      }
      else if (arg === '--max-memory' || arg === '--mem') {
        options.maxMemoryBytes = parseScaledInt(value, arg, { b: 1, k: 1024, kb: 1024, m: 1024 * 1024, mb: 1024 * 1024, g: 1024 ** 3, gb: 1024 ** 3 });
      }
      else if (arg === '--max-wall-time' || arg === '--time' || arg === '--timeout') {
        options.maxWallTimeMs = parseScaledInt(value, arg, { ms: 1, s: 1000, sec: 1000 });
      }
      else if (arg === '--max-steps' || arg === '--steps') {
        options.maxSteps = parseScaledInt(value, arg, { k: 1000, m: 1_000_000 });
      }
      else {
        options.maxFrames = parseScaledInt(value, arg, { k: 1000 });
      }
      continue;
    }
    if (arg !== '-' && arg.startsWith('-')) throw new KynError('E_CLI', t('cli.unknown_option', arg));
    positional.push(arg);
  }
  if (options.policyFile) {
    options.policy = JSON.parse(fs.readFileSync(path.resolve(options.policyFile), 'utf8'));
  }
  return { options, positional };
}

// --- REPL helpers: history + completion (1.0.0) ---
function historyPath() {
  const home = process.env.HOME || process.env.USERPROFILE || os.homedir();
  return path.join(home, '.kyn_history');
}
function loadHistory() {
  try {
    return fs.readFileSync(historyPath(), 'utf8').split('\n').filter(Boolean).slice(-500);
  } catch { return []; }
}
function saveHistory(lines) {
  try {
    fs.writeFileSync(historyPath(), [...new Set(lines)].slice(-500).join('\n') + '\n', { encoding: 'utf8' });
  } catch { /* REPL không được chết do ghi history */ }
}
const REPL_COMPLETIONS = [
  'nếu', 'nếu_khác', 'không_thì', 'trong_khi', 'cho', 'trong', 'hàm', 'trả_về', 'lớp',
  'thử', 'bắt', 'cuối_cùng', 'ném', 'khẳng_định', 'nhập', 'từ', 'như', 'với', 'dừng',
  'tiếp_tục', 'bỏ_qua', 'và', 'hoặc', 'không', 'là', 'toàn_cục', 'phi_cục_bộ', 'xóa',
  'hằng', 'trì_hoãn', 'bất_đồng_bộ', 'đợi', 'sinh', 'khớp', 'trường_hợp',
  'print', 'in', 'len', 'độ_dài', 'range', 'phạm_vi', 'int', 'số_nguyên', 'float', 'số_thực',
  'str', 'chuỗi', 'repr', 'bool', 'đúng_sai', 'list', 'danh_sách', 'tuple', 'bộ',
  'dict', 'từ_điển', 'set', 'tập_hợp', 'sum', 'tổng', 'min', 'max', 'sorted', 'sắp_xếp',
  'map', 'ánh_xạ', 'filter', 'lọc', 'zip', 'ghép', 'enumerate', 'liệt_kê', 'any', 'all',
  'type', 'kiểu', 'isinstance', 'là_đối_tượng', 'callable', 'gọi_được',
  'bin', 'hex', 'oct', 'id', 'nhận_diện', 'hash', 'băm', 'dir', 'slice', 'format', 'định_dạng',
  'globals', 'locals', 'vars', 'help',
  'true', 'false', 'null', 'True', 'False', 'None', 'Đúng', 'Sai', 'Không',
];
function completer(line, globals) {
  const word = String(line).split(/\W+/u).at(-1) || '';
  const scopeNames = [...(globals?.bindings?.keys?.() ?? [])].filter((n) => typeof n === 'string' && !n.startsWith('\u0000'));
  const candidates = [...new Set([...REPL_COMPLETIONS, ...scopeNames])].filter((c) => c.startsWith(word));
  return [candidates, word];
}

async function repl(options) {
  const runtime = createRuntime(options);
  const globals = new Environment();
  const interactive = Boolean(process.stdin.isTTY && process.stdout.isTTY);
  const history = loadHistory();
  const terminal = createInterface({
    input: process.stdin, output: process.stdout, terminal: interactive,
    completer: interactive ? (line) => completer(line, globals) : undefined,
  });
  process.stdout.write(`Kyn ${VERSION}; gõ :help để xem lệnh, :quit để thoát, dòng trống kết thúc khối lệnh.\n`);
  let source = '';
  const prompt = () => {
    if (interactive) { terminal.setPrompt(source ? '... ' : '>>> '); terminal.prompt(); }
  };
  prompt();
  try {
    for await (const line of terminal) {
      const trimmed = line.trim();
      if (!source && [':quit', ':thoát', ':exit'].includes(trimmed)) break;
      if (!source && trimmed === ':help') {
        process.stdout.write('Lệnh REPL: :help | :clear (xóa màn hình) | :info (phiên bản) | :quit (thoát)\n');
        prompt(); continue;
      }
      if (!source && trimmed === ':clear') {
        process.stdout.write('\u001b[2J\u001b[H');
        prompt(); continue;
      }
      if (!source && trimmed === ':info') {
        process.stdout.write(`Kyn ${VERSION} (bytecode v${BYTECODE_VERSION}, ${process.version})\n`);
        prompt(); continue;
      }
      history.push(line);
      source += `${line}\n`;
      if ((line.trimEnd().endsWith(':') || /^[ \t]/u.test(line)) && line.trim()) { prompt(); continue; }
      if (!trimmed && !source.trim()) { source = ''; prompt(); continue; }
      let code;
      try { code = compile(source, '<repl>'); } catch (error) {
        if (line.trim() && (error.code === 'E_INDENT' || /chưa.*đóng|expected.*(?:INDENT|DEDENT)|cần.*(?:khối|thụt)/iu.test(error.message))) { prompt(); continue; }
        const { knownNamesFromSource } = await import('./diagnostics.mjs');
        process.stderr.write(formatDiagnostic(error, source, { knownNames: knownNamesFromSource(source) }) + '\n');
        source = '';
        prompt();
        continue;
      }
      try {
        runtime.runBytecode(code, globals);
      } catch (error) {
        const { knownNamesFromSource } = await import('./diagnostics.mjs');
        process.stderr.write(formatDiagnostic(error, source, { knownNames: knownNamesFromSource(source) }) + '\n');
      }
      source = '';
      prompt();
    }
  } finally {
    terminal.close();
    if (history.length) saveHistory(history);
  }
  return 0;
}

function benchmark(json) {
  const source = 'tổng = 0\ncho i trong range(10000):\n    tổng += i * i\n';
  const code = compile(source, '<benchmark>');
  const runtime = createRuntime({ stdout: () => {} });
  for (let count = 0; count < 3; count++) runtime.runBytecode(code);
  const times = [];
  for (let count = 0; count < 7; count++) {
    const start = performance.now();
    const env = runtime.runBytecode(code);
    const elapsed = performance.now() - start;
    if (env.get('tổng') !== 333283335000n) throw new KynError('E_BENCH', 'Kết quả benchmark sai.');
    times.push(elapsed);
  }
  const ordered = [...times].sort((a, b) => a - b);
  const report = {
    engine: VERSION, host: process.version, platform: process.platform,
    workload: 'sum(i*i for i in range(10000)); BigInt, 3 warmups, 7 samples',
    medianMs: ordered[3], minMs: ordered[0], maxMs: ordered.at(-1), samplesMs: times,
    note: 'Đo riêng VM Kyn; không phải bằng chứng nhanh hơn CPython, native AOT hoặc JIT bytecode.',
  };
  process.stdout.write(json ? JSON.stringify(report, null, 2) + '\n' : `Kyn VM / ${process.version}: trung vị ${report.medianMs.toFixed(3)} ms; min ${report.minMs.toFixed(3)}; max ${report.maxMs.toFixed(3)}\n${report.note}\n`);
  return 0;
}

function doctor(json) {
  const checks = [];
  const add = (name, ok, detail) => { checks.push({ name, ok, detail }); return ok; };
  add('node-version', Number(process.version.slice(1).split('.')[0]) >= 18, process.version);
  let versionOk = false;
  try { versionOk = typeof VERSION === 'string' && /^\d+\.\d+\.\d+/u.test(VERSION); } catch { versionOk = false; }
  add('engine-version', versionOk, VERSION);
  let compileOk = false;
  try {
    const demo = compile('in("Xin chào", 2 ** 100)\n', '<doctor>');
    const artifact = serializeArtifact(demo, 'in("Xin chào", 2 ** 100)\n');
    const back = deserializeArtifact(artifact);
    compileOk = back.version === BYTECODE_VERSION && back.instructions.length > 0;
  } catch (error) { compileOk = false; }
  add('compile-artifact-roundtrip', compileOk, `bytecode v${BYTECODE_VERSION}`);
  let optOk = false;
  try {
    const fast = optimizeBytecode(compile('x = (2 + 3) * 4\n', '<doctor-opt>'));
    optOk = fast.stats.foldedExpressions >= 1;
  } catch { optOk = false; }
  add('optimizer-fold', optOk, 'CONST folding');
  let runOk = false;
  try {
    const rt = createRuntime({ stdout: () => {} });
    const env = rt.run('tổng = 0\ncho i trong range(10):\n    tổng += i\n');
    runOk = env.get('tổng') === 45n;
  } catch { runOk = false; }
  add('vm-smoke', runOk, 'sum range(10)=45');
  const passed = checks.filter((c) => c.ok).length;
  const report = { engine: VERSION, host: process.version, platform: process.platform, checks, passed, total: checks.length, ok: passed === checks.length };
  process.stdout.write(json ? JSON.stringify(report, null, 2) + '\n' : checks.map((c) => `${c.ok ? '✓' : '✗'} ${c.name}: ${c.detail}`).join('\n') + `\nĐiểm: ${passed}/${checks.length}\n`);
  return report.ok ? 0 : 1;
}

export async function main(argv = process.argv.slice(2)) {
  let source = '';
  try {
    const langIdx = argv.indexOf('--lang');
    if (langIdx !== -1 && argv[langIdx + 1]) {
      const lv = argv[langIdx + 1].toLowerCase();
      if (lv === 'en' || lv === 'vi') setLocale(lv);
    }
    if (['--help', '-h', 'help', 'h'].includes(argv[0]) || (argv.includes('--help') && !argv.some((a) => a === '-c' || a === '-e' || a === '--eval'))) {
      process.stdout.write(t('cli.help', VERSION) + '\n');
      return 0;
    }
    const helpable = new Set(['fmt', 'lint', 'test', 'doctor', 'bench', 'check', 'compile', 'wasm', 'build', 'init', 'dis', 'tokens', 'ast', 'run', 'repl', 'lsp', 'info']);
    if (argv.length >= 2 && helpable.has(argv[0]) && ['--help', '-h', 'help'].includes(argv[1])) { process.stdout.write(t('cli.help', VERSION) + '\n'); return 0; }
    if (argv.length === 1 && ['--version', '-V', '-v', 'version', 'v'].includes(argv[0])) { process.stdout.write(`Kyn ${VERSION}\n`); return 0; }
    const { options, positional } = argumentsOf(argv);
    let rawCmd = options.command !== null ? 'run' : positional[0] ?? 'repl';
    if (rawCmd === 's' || rawCmd === 'sb') {
      options.sandbox = true;
      rawCmd = 'run';
    } else if (rawCmd === 'w') {
      options.wasmOffload = true;
      rawCmd = 'run';
    }
    const command = CLI_CMD_ALIASES[rawCmd] ?? rawCmd;
    if (command === 'info') {
      process.stdout.write(JSON.stringify({ version: VERSION, bytecodeVersion: BYTECODE_VERSION, host: process.version, architecture: 'Unicode lexer → own AST → verified bytecode → stack VM', requiresPython: false, bridge: 'python -m kyn', features: ['Unicode packages and relative/circular imports', 'lazy iterators and itertools', 'positional-only parameters', 'inplace operators and slice mutation', 'C3 super, descriptors, property and metaclasses', 'async/await and generators/yield', 'match/case pattern matching', 'built-in ml, dataframe, web, asyncio and py_bridge', 'optional --sandbox isolation mode', 'preexecution operand/stack verification'], unsupported: ['type annotations', 'starred collection/unpacking targets', 'NotImplemented operator negotiation', 'native AOT'], sandbox: Boolean(options.sandbox), sandboxModeSupported: true }, null, 2) + '\n');
      return 0;
    }
    if (command === 'init') {
      const targetDir = path.resolve(positional[1] || '.');
      fs.mkdirSync(targetDir, { recursive: true });
      const manifestPath = path.join(targetDir, 'kyn.toml');
      const mainPath = path.join(targetDir, 'main.kyn');
      if (fs.existsSync(manifestPath)) throw new KynError('E_CLI', t('cli.init_exists', manifestPath));
      const pkgName = path.basename(targetDir).toLowerCase().replace(/[^a-z0-9_-]/g, '-') || 'kyn-app';
      fs.writeFileSync(manifestPath, `[package]\nname = "${pkgName}"\nversion = "0.1.0"\nentry = "main.kyn"\n\n[dependencies]\n`, 'utf8');
      if (!fs.existsSync(mainPath)) {
        fs.writeFileSync(mainPath, 'def greet(name):\n    print("Hello from Kyn,", name)\n\ngreet("World")\n', 'utf8');
      }
      process.stdout.write(t('cli.init_created', targetDir) + '\n');
      return 0;
    }
    if (command === 'version') { process.stdout.write(options.json ? JSON.stringify({ name: 'kyn-engine', version: VERSION }) + '\n' : `Kyn ${VERSION}\n`); return 0; }
    if (command === 'bench') return benchmark(options.json);
    if (command === 'doctor') return doctor(options.json);
    if (command === 'lsp') {
      const { startLSP } = await import('./lsp.mjs');
      startLSP();
      return 0;
    }
    if (command === 'repl') return await repl(options);
    if (command === 'fmt') {
      const { formatSource, checkStyle } = await import('./formatter.mjs');
      const filename = positional[1];
      if (!filename) throw new KynError('E_CLI', 'fmt yêu cầu <tệp.kyn>. Dùng --help để xem cách chạy.');
      const text = fs.readFileSync(filename, 'utf8');
      if (options.check) {
        const issues = checkStyle(text);
        if (issues.length) { process.stderr.write(issues.join('\n') + '\n'); return 1; }
        process.stdout.write(t('cli.style_ok', filename) + '\n');
        return 0;
      }
      const formatted = formatSource(text);
      if (options.write || options.output) {
        const dest = filename;
        atomicWrite(dest, formatted);
        process.stdout.write((formatted !== text ? t('cli.formatted', dest) : t('cli.unchanged', dest)) + '\n');
      } else {
        process.stdout.write(formatted);
      }
      return 0;
    }
    if (command === 'lint') {
      const { checkStyle } = await import('./formatter.mjs');
      const filename = positional[1];
      if (!filename) throw new KynError('E_CLI', t('cli.missing_file'));
      const text = fs.readFileSync(filename, 'utf8');
      source = text;
      const styleIssues = checkStyle(text);
      const compiled = compile(text, filename);
      const optStats = optimizeBytecode(compiled).stats;
      if (options.json) {
        process.stdout.write(JSON.stringify({ file: filename, ok: styleIssues.length === 0, styleIssues, optStats }, null, 2) + '\n');
      } else if (styleIssues.length) {
        process.stderr.write(styleIssues.join('\n') + '\n');
      } else {
        process.stdout.write(t('cli.lint_ok', filename) + '\n');
      }
      return styleIssues.length ? 1 : 0;
    }
    if (command === 'test') {
      const { spawnSync } = await import('node:child_process');
      const target = positional[1];
      if (target && target.endsWith('.kyn')) {
        const text = fs.readFileSync(target, 'utf8');
        source = text;
        createRuntime(options).run(text, { filename: target });
        process.stdout.write(`PASS: ${target}\n`);
        return 0;
      }
      const testArgs = target ? ['--test', target] : ['--test', 'engine/tests/*.test.mjs'];
      const res = spawnSync(process.execPath, testArgs, { stdio: 'inherit', shell: process.platform === 'win32' });
      return res.status ?? 1;
    }
    const commands = new Set(['run', 'check', 'compile', 'dis', 'tokens', 'ast', 'build', 'wasm']);
    // 'fmt'/'doctor' đã xử lý ở trên (dùng positional[1] cho tệp)
    if (command === 'fmt' || command === 'doctor') return 1;
    const action = commands.has(command) ? command : 'run';
    const filename = options.command !== null ? '<command>' : commands.has(command) ? positional[1] : positional[0];
    if (!filename) throw new KynError('E_CLI', t('cli.missing_file'));
    if (options.command === null && positional.length > (commands.has(command) ? 2 : 1)) throw new KynError('E_CLI', t('cli.args_after_sep'));
    if (options.command !== null && positional.length) throw new KynError('E_CLI', t('cli.combine_c_file'));
    const isStdin = options.command === null && filename === '-';
    const displayFilename = isStdin ? '<stdin>' : filename;
    source = options.command !== null ? options.command : (isStdin ? fs.readFileSync(0, 'utf8') : fs.readFileSync(filename, 'utf8'));
    if (action === 'build' || action === 'wasm') {
      const target = (options.target || 'wasm').toLowerCase();
      if (target !== 'wasm') throw new KynError('E_CLI', t('cli.unsupported_target', options.target));
      const outPath = options.output || filename.replace(/\.kyn$/iu, '') + '.wasm';
      const bytes = emitWasm(source, filename);
      fs.writeFileSync(path.resolve(outPath), Buffer.from(bytes));
      process.stdout.write(t('cli.built_wasm', outPath, bytes.length) + '\n');
      return 0;
    }
    if (action === 'tokens' || action === 'ast') {
      const result = action === 'tokens' ? lex(source, filename) : parse(source, filename);
      process.stdout.write(JSON.stringify(result, (_key, value) => typeof value === 'bigint' ? value.toString() + 'n' : value, 2) + '\n');
      return 0;
    }
    const compiled = options.command === null && !isStdin && path.extname(filename) === '.kbc' ? deserializeArtifact(source) : compile(source, displayFilename);
    const code = options.optimize ? optimizeBytecode(compiled).code : compiled;
    if (action === 'dis') { process.stdout.write(disassemble(code) + '\n'); return 0; }
    if (action === 'compile' || options.output) {
      if (!options.output) throw new KynError('E_CLI', t('cli.compile_needs_o'));
      if (options.command === null && path.resolve(options.output) === path.resolve(filename)) throw new KynError('E_CLI', t('cli.no_overwrite_source'));
      atomicWrite(options.output, serializeArtifact(code, source));
      process.stdout.write(t('cli.wrote_bytecode', options.output) + '\n');
      return 0;
    }
    if (action === 'check' || options.check) { process.stdout.write(t('cli.valid', filename) + '\n'); return 0; }
    createRuntime(options).runBytecode(code, { __file__: displayFilename, argv: [displayFilename, ...options.programArgs] });
    return 0;
  } catch (error) {
    process.stderr.write(formatDiagnostic(error, source) + '\n');
    return 1;
  }
}

if (process.argv[1] && typeof import.meta !== 'undefined' && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().then((code) => { process.exitCode = code; });
}
