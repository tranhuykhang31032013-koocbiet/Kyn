import {
  compileKynSource,
  freezeKynSource,
  forkKynSnapshot,
  resumeKynSnapshot,
  runKynAsWasm,
} from './browser_runtime.mjs';

const MULTIFRAME_SAMPLE = `# Multi-frame loop with closure, LIFO defer, and suspend()
# Steps 0..4 run ONCE on Origin VM, then resume on a brand-new Target VM!

def make_acc(base):
    acc = base
    def add(x):
        nonlocal acc
        acc += x
        return acc
    return add

def inner(limit, updater):
    defer print("defer: inner cleanup")
    total = 0
    for i in range(limit):
        if i == 2:
            print("-> suspending at i=2, waiting for resumeValue")
            injected = suspend("wait_human")
            total += injected
            print(f"-> resumed with {injected}, continuing i=2")
        else:
            v = updater(i)
            total += v
            print(f"step i={i}, acc={v}, total={total}")
    return total

def outer():
    defer print("defer: outer cleanup")
    up = make_acc(10)
    return inner(4, up)

print("final:", outer())
`;

const AGENT_FORK_SAMPLE = `# AI Agent Forking: run up to suspend(), fork .ksnap into Branch A & B
history = ["init"]

def agent_step(x):
    history.append(f"before:{x}")
    print(f"Origin ran: before:{x}")
    choice = suspend({"prompt": "choose_multiplier", "x": x})
    history.append(f"after:{choice}")
    print(f"Resumed branch -> choice={choice}, result={x * choice}, history={history}")
    return x * choice

agent_step(10)
`;

const PREEMPT_SAMPLE = `# Co-operative Auto-Preemption: select maxSteps=120 & click "Preempt (Slice)"
total = 0
for i in range(1, 51):
    total += i * i
print("Sum of squares 1..50:", total)
`;

const PRESETS = {
  __multiframe__: MULTIFRAME_SAMPLE,
  __agent_fork__: AGENT_FORK_SAMPLE,
  __preempt__: PREEMPT_SAMPLE,
};

const editor = document.getElementById('editor');
const sampleSelect = document.getElementById('sampleSelect');
const runFreezeBtn = document.getElementById('runFreezeBtn');
const preemptBtn = document.getElementById('preemptBtn');
const compileBtn = document.getElementById('compileBtn');
const wasmBtn = document.getElementById('wasmBtn');
const optToggle = document.getElementById('optToggle');
const includeChunksToggle = document.getElementById('includeChunksToggle');
const maxStepsSelect = document.getElementById('maxStepsSelect');
const originPre = document.getElementById('originPre');
const originStatus = document.getElementById('originStatus');
const targetStatus = document.getElementById('targetStatus');
const versionBadge = document.getElementById('versionBadge');
const slimBadge = document.getElementById('slimBadge');
const statSteps = document.getElementById('statSteps');
const statMemory = document.getElementById('statMemory');
const statSlimBytes = document.getElementById('statSlimBytes');
const statFullBytes = document.getElementById('statFullBytes');
const statTime = document.getElementById('statTime');
const editorMeta = document.getElementById('editorMeta');
const snapInput = document.getElementById('snapInput');
const valA = document.getElementById('valA');
const valB = document.getElementById('valB');
const resumeABtn = document.getElementById('resumeABtn');
const resumeBBtn = document.getElementById('resumeBBtn');
const forkResumeBtn = document.getElementById('forkResumeBtn');
const outA = document.getElementById('outA');
const outB = document.getElementById('outB');
const stepsA = document.getElementById('stepsA');
const stepsB = document.getElementById('stepsB');
const tabButtons = [...document.querySelectorAll('.tab-btn')];

let activeTab = 'stdout';
let lastStdout = '';
let lastKsnap = '';
let lastDisassembly = '';

function formatBytes(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(2)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function parseResumeInput(raw) {
  const s = String(raw ?? '').trim();
  if (!s || s === 'None' || s === 'null') return null;
  if (s === 'True' || s === 'true') return true;
  if (s === 'False' || s === 'false') return false;
  if (/^[+-]?\d+$/u.test(s)) return BigInt(s);
  if (/^[+-]?\d+\.\d+$/u.test(s)) return Number(s);
  try { return JSON.parse(s); } catch { return s; }
}

function renderOrigin() {
  if (activeTab === 'stdout') originPre.textContent = lastStdout;
  else if (activeTab === 'ksnap') originPre.textContent = lastKsnap;
  else originPre.textContent = lastDisassembly;
  tabButtons.forEach((btn) => btn.classList.toggle('active', btn.dataset.tab === activeTab));
}

function updateMeta() {
  const lines = editor.value ? editor.value.split('\n').length : 0;
  editorMeta.textContent = `${lines} lines · ${editor.value.length} chars`;
}

function setStatus(el, cls, label) {
  el.textContent = label;
  el.className = cls;
}

function runOrigin({ autoPreempt = false } = {}) {
  const optimize = optToggle.checked;
  const includeChunks = includeChunksToggle.checked;
  const maxSteps = Number(maxStepsSelect.value) || 1_000_000;
  const res = freezeKynSource(editor.value, { optimize, maxSteps, autoPreempt, includeChunks });
  const compiled = compileKynSource(editor.value, { optimize });
  if (compiled.ok && compiled.version && versionBadge) {
    versionBadge.textContent = `v${compiled.version} · Trampoline VM`;
  }
  statSteps.textContent = String(res.stats?.steps ?? res.steps ?? 0);
  statMemory.textContent = formatBytes(res.stats?.memoryBytes ?? 0);
  statTime.textContent = `${res.stats?.wallTimeMs ?? res.durationMs} ms`;
  lastDisassembly = res.disassembly || compiled.disassembly || '';

  if (!res.ok) {
    lastStdout = (res.stdout ? res.stdout + '\n' : '') + 'ERROR:\n' + res.error;
    lastKsnap = '';
    setStatus(originStatus, 'status-err', 'Error');
    renderOrigin();
    return;
  }

  lastStdout = res.stdout || '(no stdout before suspend)';
  if (res.status === 'suspended') {
    lastKsnap = JSON.stringify(JSON.parse(res.snapshotJson), null, 2);
    snapInput.value = res.snapshotJson;
    statSlimBytes.textContent = formatBytes(res.ksnapBytes);
    statFullBytes.textContent = formatBytes(res.fullBytes);
    slimBadge.textContent = `Slim .ksnap: ${formatBytes(res.ksnapBytes)}`;
    setStatus(originStatus, 'status-warn', `Frozen (${res.reason})`);
    setStatus(targetStatus, 'status-ok', 'Ready to Resume / Fork');
  } else {
    lastKsnap = '(Program completed without suspend or preemption)';
    statSlimBytes.textContent = '-';
    statFullBytes.textContent = '-';
    slimBadge.textContent = 'Completed';
    setStatus(originStatus, 'status-ok', 'Completed');
  }
  activeTab = 'stdout';
  renderOrigin();
}

function resumeBranch(branchLabel, inputEl, outEl, stepsEl) {
  const snapJson = snapInput.value.trim();
  if (!snapJson) {
    outEl.textContent = 'No .ksnap payload loaded. Click "Run / Freeze" on Origin VM first.';
    return;
  }
  try {
    const forked = forkKynSnapshot(snapJson);
    const val = parseResumeInput(inputEl.value);
    const maxSteps = Number(maxStepsSelect.value) || 1_000_000;
    const res = resumeKynSnapshot(forked.snapshotJson, val, {
      source: editor.value,
      optimize: optToggle.checked,
      maxSteps,
      includeChunks: includeChunksToggle.checked,
    });
    stepsEl.textContent = String(res.steps ?? 0);
    if (!res.ok) {
      outEl.textContent = `ERROR:\n${res.error}`;
      setStatus(targetStatus, 'status-err', `${branchLabel} Error`);
      return;
    }
    if (res.status === 'suspended') {
      outEl.textContent = `${res.stdout}\n[Suspended again: ${res.reason} (${formatBytes(res.ksnapBytes)})]`;
      setStatus(targetStatus, 'status-warn', `${branchLabel} Suspended`);
    } else {
      outEl.textContent = res.stdout || '(completed with no stdout)';
      setStatus(targetStatus, 'status-ok', `${branchLabel} Completed (${res.durationMs} ms)`);
    }
  } catch (err) {
    outEl.textContent = `ERROR: ${err.message}`;
    setStatus(targetStatus, 'status-err', `${branchLabel} Error`);
  }
}

sampleSelect.addEventListener('change', async () => {
  const choice = sampleSelect.value;
  if (Object.hasOwn(PRESETS, choice)) {
    editor.value = PRESETS[choice];
    if (choice === '__preempt__') maxStepsSelect.value = '120';
    else maxStepsSelect.value = '1000000';
    updateMeta();
    runOrigin({ autoPreempt: choice === '__preempt__' });
    return;
  }
  try {
    const resp = await fetch(`../demo_samples/${choice}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    editor.value = await resp.text();
  } catch (err) {
    editor.value = `# Failed to load ${choice}: ${err.message}\n` + MULTIFRAME_SAMPLE;
  }
  updateMeta();
  runOrigin();
});

tabButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    renderOrigin();
  });
});

editor.addEventListener('input', updateMeta);
runFreezeBtn.addEventListener('click', () => runOrigin({ autoPreempt: false }));
preemptBtn.addEventListener('click', () => runOrigin({ autoPreempt: true }));
compileBtn.addEventListener('click', () => {
  const res = compileKynSource(editor.value, { optimize: optToggle.checked });
  lastDisassembly = res.ok ? res.disassembly : `COMPILE ERROR:\n${res.error}`;
  setStatus(originStatus, res.ok ? 'status-ok' : 'status-err', res.ok ? `Compiled (${res.astStatements} stmts)` : 'SyntaxError');
  activeTab = 'bytecode';
  renderOrigin();
});
wasmBtn.addEventListener('click', async () => {
  const res = await runKynAsWasm(editor.value);
  lastStdout = res.ok ? (res.stdout || `(WASM OK: ${res.wasmBytes} B)`) : `WASM ERROR:\n${res.error}`;
  setStatus(originStatus, res.ok ? 'status-ok' : 'status-err', res.ok ? `WASM OK (${res.wasmBytes} B)` : 'WASM Error');
  activeTab = 'stdout';
  renderOrigin();
});

resumeABtn.addEventListener('click', () => resumeBranch('Branch A', valA, outA, stepsA));
resumeBBtn.addEventListener('click', () => resumeBranch('Branch B', valB, outB, stepsB));
forkResumeBtn.addEventListener('click', () => {
  resumeBranch('Branch A', valA, outA, stepsA);
  resumeBranch('Branch B', valB, outB, stepsB);
});

editor.value = MULTIFRAME_SAMPLE;
updateMeta();
runOrigin();
resumeBranch('Branch A', valA, outA, stepsA);
resumeBranch('Branch B', valB, outB, stepsB);
