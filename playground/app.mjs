import { runKynSource, compileKynSource, runKynAsWasm } from './browser_runtime.mjs';

const DEFAULT_SAMPLE = `hằng TÊN = "Kyn Browser VM"

hàm giai_thừa(n):
    nếu n <= 1:
        trả về 1
    trả về n * giai_thừa(n - 1)

kết_quả = [giai_thừa(i) cho i trong range(1, 8)]
in(TÊN)
in("Giai thừa 1..7:", kết_quả)
in("Tổng:", 100 |> (x => x * 2))
`;

const WASM_OFFLOAD_SAMPLE = `# @wasm Hybrid Offload: hàm thuần số chạy trong WebAssembly i64 có Fuel Metering
# Khi vượt ngưỡng 64-bit, VM tự động fallback sạch về BigInt!

@wasm
hàm fib(n):
    nếu n <= 1:
        trả về n
    trả về fib(n - 1) + fib(n - 2)

@wasm
hàm nhân_lớn(a, b):
    trả về a * b

in("fib(16) qua @wasm:", fib(16))
in("100000 * 100000 (không tràn i32):", nhân_lớn(100000, 100000))
in("2 ** 80 (tự động fallback BigInt):", nhân_lớn(2 ** 40, 2 ** 40))
`;

const AI_SANDBOX_SAMPLE = `# AI Sandbox Policy: giới hạn bước (maxSteps), bộ nhớ & ghi Execution Trace
# Thử chọn "maxSteps: 5,000 (Strict)" trên thanh công cụ để xem ngắt vòng lặp tức thì!

hàm tính_tổng(n):
    tổng = 0
    cho i trong range(n):
        tổng += i
    trả về tổng

in("Tổng 0..99:", tính_tổng(100))
in("Tổng 0..999:", tính_tổng(1000))
`;

const PRESETS = {
  __hello__: DEFAULT_SAMPLE,
  __wasm_offload__: WASM_OFFLOAD_SAMPLE,
  __ai_sandbox__: AI_SANDBOX_SAMPLE,
};

const editor = document.getElementById('editor');
const sampleSelect = document.getElementById('sampleSelect');
const runBtn = document.getElementById('runBtn');
const compileBtn = document.getElementById('compileBtn');
const wasmBtn = document.getElementById('wasmBtn');
const clearBtn = document.getElementById('clearBtn');
const optToggle = document.getElementById('optToggle');
const wasmOffloadToggle = document.getElementById('wasmOffloadToggle');
const traceToggle = document.getElementById('traceToggle');
const maxStepsSelect = document.getElementById('maxStepsSelect');
const outputPre = document.getElementById('outputPre');
const statusText = document.getElementById('statusText');
const versionBadge = document.getElementById('versionBadge');
const statSteps = document.getElementById('statSteps');
const statMemory = document.getElementById('statMemory');
const statWasmHits = document.getElementById('statWasmHits');
const statTime = document.getElementById('statTime');
const statTokens = document.getElementById('statTokens');
const editorMeta = document.getElementById('editorMeta');
const tabButtons = [...document.querySelectorAll('.tab-btn')];

let activeTab = 'stdout';
let lastStdout = '';
let lastTrace = '';
let lastDisassembly = '';

function formatBytes(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatTrace(entries) {
  if (!entries || !entries.length) {
    return '(Chưa có Execution Trace — hãy bật "Execution Trace" và nhấn Run)';
  }
  return entries
    .map((entry, idx) => {
      const tag = entry.wasm ? '[WASM]' : '[VM]  ';
      const detail = entry.call
        ? `call ${entry.call}(${Array.isArray(entry.args) ? entry.args.join(', ') : ''})`
        : entry.stdout !== undefined
          ? `stdout: ${JSON.stringify(entry.stdout)}`
          : `line ${entry.line ?? '-'}`;
      return `#${String(idx + 1).padStart(3, '0')} ${tag} step=${entry.step ?? 0} mem=${formatBytes(entry.memoryBytes || 0)} | ${detail}`;
    })
    .join('\n');
}

function renderOutput() {
  if (activeTab === 'stdout') outputPre.textContent = lastStdout;
  else if (activeTab === 'trace') outputPre.textContent = lastTrace;
  else outputPre.textContent = lastDisassembly;
  tabButtons.forEach((btn) => btn.classList.toggle('active', btn.dataset.tab === activeTab));
}

function updateMeta() {
  const lines = editor.value ? editor.value.split('\n').length : 0;
  editorMeta.textContent = `${lines} lines · ${editor.value.length} chars`;
}

function setStatus(ok, label) {
  statusText.textContent = label;
  statusText.className = ok ? 'status-ok' : 'status-err';
}

function executeRun() {
  const optimize = optToggle.checked;
  const wasmOffload = wasmOffloadToggle.checked;
  const trace = traceToggle.checked;
  const maxSteps = Number(maxStepsSelect.value) || 1_000_000;
  const res = runKynSource(editor.value, { optimize, wasmOffload, trace, traceLimit: 200, maxSteps });
  const compiled = compileKynSource(editor.value, { optimize });
  if (compiled.ok && compiled.version && versionBadge) {
    versionBadge.textContent = `v${compiled.version} · ESM + @wasm JIT`;
  }
  statTokens.textContent = compiled.ok ? String(compiled.tokensCount) : '-';
  statSteps.textContent = String(res.stats?.steps ?? res.steps ?? 0);
  statMemory.textContent = formatBytes(res.stats?.memoryBytes ?? 0);
  statWasmHits.textContent = String(res.stats?.wasmHits ?? 0);
  statTime.textContent = `${res.stats?.wallTimeMs ?? res.durationMs} ms`;
  lastDisassembly = res.disassembly || compiled.disassembly || '';
  lastTrace = formatTrace(res.trace);
  if (res.ok) {
    lastStdout = res.stdout || '(no stdout)';
    setStatus(true, 'OK');
  } else {
    lastStdout = (res.stdout ? res.stdout + '\n' : '') + 'ERROR:\n' + res.error;
    setStatus(false, 'Error');
  }
  activeTab = 'stdout';
  renderOutput();
}

function executeCompile() {
  const optimize = optToggle.checked;
  const res = compileKynSource(editor.value, { optimize });
  statTokens.textContent = res.ok ? String(res.tokensCount) : '-';
  if (res.ok) {
    lastDisassembly = res.disassembly;
    setStatus(true, `Compiled (${res.astStatements} stmts)`);
  } else {
    lastDisassembly = 'COMPILE ERROR:\n' + res.error;
    setStatus(false, 'SyntaxError');
  }
  activeTab = 'bytecode';
  renderOutput();
}

sampleSelect.addEventListener('change', async () => {
  const choice = sampleSelect.value;
  if (Object.hasOwn(PRESETS, choice)) {
    editor.value = PRESETS[choice];
    updateMeta();
    executeRun();
    return;
  }
  try {
    const resp = await fetch(`../demo_samples/${choice}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    editor.value = await resp.text();
  } catch (err) {
    editor.value = `# Không tải được ${choice}: ${err.message}\n` + DEFAULT_SAMPLE;
  }
  updateMeta();
  executeRun();
});

tabButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    renderOutput();
  });
});

editor.addEventListener('input', updateMeta);
editor.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    executeRun();
  } else if (e.key === 'Tab') {
    e.preventDefault();
    const start = editor.selectionStart;
    const end = editor.selectionEnd;
    editor.value = editor.value.slice(0, start) + '    ' + editor.value.slice(end);
    editor.selectionStart = editor.selectionEnd = start + 4;
    updateMeta();
  }
});

runBtn.addEventListener('click', executeRun);
compileBtn.addEventListener('click', executeCompile);
wasmBtn.addEventListener('click', async () => {
  const res = await runKynAsWasm(editor.value);
  statSteps.textContent = res.ok ? `${res.wasmBytes} B` : '0';
  statMemory.textContent = '-';
  statWasmHits.textContent = res.ok ? '1' : '0';
  statTime.textContent = `${res.durationMs} ms`;
  if (res.ok) {
    lastStdout = res.stdout || `(WASM executed cleanly: ${res.wasmBytes} bytes)`;
    setStatus(true, `WASM OK (${res.wasmBytes} B)`);
  } else {
    lastStdout = 'WASM ERROR:\n' + res.error;
    setStatus(false, 'WASM Error');
  }
  activeTab = 'stdout';
  renderOutput();
});
clearBtn.addEventListener('click', () => {
  lastStdout = '';
  lastTrace = '';
  lastDisassembly = '';
  statSteps.textContent = '0';
  statMemory.textContent = '0 B';
  statWasmHits.textContent = '0';
  statTime.textContent = '0 ms';
  setStatus(true, 'Cleared');
  renderOutput();
});

editor.value = DEFAULT_SAMPLE;
updateMeta();
executeRun();
