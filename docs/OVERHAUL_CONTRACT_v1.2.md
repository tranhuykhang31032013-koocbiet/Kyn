# Kyn v1.2.0 Overhaul Interface Contract

## 1. Scope & Architecture
Kyn v1.2.0 ("Durable Agent & Time-Travel Edition") builds directly on Kyn's Zero-Replay Continuation VM (`engine/vm.mjs`, `engine/snapshot.mjs`) without breaking zero-dependency Node.js/Browser compatibility.

## 2. Dependency Waves
- **Wave 1 (Core — Tech Lead):**
  - `docs/OVERHAUL_CONTRACT_v1.2.md`
  - `engine/agent.mjs` (`DurableAgentRunner`, `MemorySnapshotStore`, `FileSnapshotStore`, `createAgentBuiltins`, `toJsPlain`, `toKynValue`)
- **Wave 2 (CLI, Exports, Python Host Bridge, Version Bump — Parallel Workers):**
  - `engine/index.mjs` (re-export `engine/agent.mjs` + `VERSION = '1.2.0'`)
  - `engine/protocol.mjs` (`VERSION = '1.2.0'`)
  - `engine/cli.mjs` (`kyn snap inspect`, `kyn snap fork`, clean English CLI help)
  - `python/kyn_vm/__init__.py` & `python/README.md` (Zero-dependency Python Host Bridge wrapping `kyn` CLI)
  - `package.json`, `editors/vscode/package.json`, `CHANGELOG.md`, `README.md`
- **Wave 3 (Tests & Demos — Workers + Tech Lead Verification):**
  - `engine/tests/agent_runner.test.mjs`
  - `demo_samples/demo_agent_hitl.kyn`

## 3. Interface Contracts

### 3.1 `engine/agent.mjs`
Exports:
- `toJsPlain(val)`: Converts Kyn values (`BigInt`, `Map`, `KynTuple`, `Set`, `Array`, primitives) into plain JSON-safe JS values (`BigInt` -> `Number` when safe integer else `String`, `Map` -> plain `Object`, `KynTuple`/`Set` -> `Array`).
- `toKynValue(val)`: Converts plain JS values (`number` integer -> `BigInt`, plain `Object` -> `Map`, `Array` -> `Array`) into Kyn VM values.
- `class MemorySnapshotStore`:
  - `save(runId, record)`
  - `load(runId)` -> `record | null`
  - `delete(runId)`
  - `list()` -> `string[]`
- `class FileSnapshotStore`:
  - `constructor(dirPath)`
  - `save(runId, record)` (atomic write JSON to `<dirPath>/<safeRunId>.json`)
  - `load(runId)` -> `record | null`
  - `delete(runId)`
  - `list()` -> `string[]`
- `createAgentBuiltins()`: Returns `{ ask_human, checkpoint, durable_call }` `NativeFunction`s:
  - `ask_human(prompt, options=None)` -> `vm.suspend({ __kynAgentOp: 'human_approval', prompt, options })`
  - `checkpoint(label=None)` -> `vm.suspend({ __kynAgentOp: 'checkpoint', label })`
  - `durable_call(name, payload=None)` -> `vm.suspend({ __kynAgentOp: 'host_effect', name, payload })`
- `class DurableAgentRunner`:
  - `constructor({ source, chunk, filename = '<agent>', policy = null, maxSteps = 10_000_000, autoPreempt = false, includeChunks = false, store = new MemorySnapshotStore(), effectHandlers = {}, autoExecuteEffects = true, stdout = () => {} })`
  - `async start(globals = {}, runId = randomUUID())` -> `{ status: 'completed' | 'suspended', runId, kind?, payload?, effectName?, prompt?, options?, snapshot?, env?, result?, timeline }`
  - `async resume(runId, resumeValue = null)` -> `{ status: 'completed' | 'suspended', runId, ... }`
  - `async fork(runId, branchRunId, resumeValue = null, { autoResume = false } = {})` -> `{ runId: branchRunId, snapshot, ... }` (or full resume result if `autoResume: true`)
  - `async rewind(runId, stepIndex, newResumeValue = null, { targetRunId } = {})` -> `{ status, runId, ... }`
  - `getTimeline(runId)` -> `Array<{ stepIndex, kind, label, createdAt, bytes }>`

### 3.2 `engine/cli.mjs` (`kyn snap`)
- `kyn snap inspect <file.ksnap> [--json]` -> Prints `format`, `version`, `bytecodeVersion`, `bytecodeHash`, `reason`, `suspendValue`, `includeChunks`, `frameCount`, `arenaCount`, `bytes`, `stats`. Exit `0`.
- `kyn snap fork <file.ksnap> -o <branch.ksnap>` -> Deserializes `<file.ksnap>`, calls `.fork()`, writes `<branch.ksnap>` atomically. Exit `0`.

### 3.3 `python/kyn_vm/__init__.py`
- `@dataclass class KynRunResult`: `status: str`, `stdout: str`, `stderr: str`, `exit_code: int`, `snapshot_path: Optional[str]`, `suspend_value: Any`, `bytes: Optional[int]`
- `class KynVM`:
  - `__init__(self, node_bin: str = "node", cli_path: Optional[str] = None, timeout: int = 30)`
  - `run(self, source: str, *, max_steps: Optional[int] = None, preempt: bool = False, freeze_path: Optional[str] = None, sandbox: bool = False) -> KynRunResult`
  - `resume(self, snapshot_path: str, *, source_path: Optional[str] = None, resume_val: Any = None, freeze_path: Optional[str] = None) -> KynRunResult`
  - `fork(self, snapshot_path: str, out_path: str) -> str`
  - `inspect(self, snapshot_path: str) -> dict`

## 4. Failure Modes & Mitigations
1. **NativeFunction resolution across `resume()`**: Every brand-new `VirtualMachine` created during `start`/`resume`/`fork`/`rewind` must inject `createAgentBuiltins()` into `builtins` so `restoreSnapshot()` resolves `ask_human`, `checkpoint`, `durable_call` cleanly.
2. **Checkpoint loop**: `checkpoint()` suspends the VM, so `DurableAgentRunner` must loop internally to save the `.ksnap` into `timeline` and immediately resume with `label ?? true` without returning `'suspended'` to the caller.
3. **Cross-run state bleed on `fork`/`rewind`**: Always deserialize a fresh `Snapshot` from `snapshotJson` before resuming a forked or rewound branch.
4. **Path traversal in `FileSnapshotStore`**: Sanitize `runId` (`[^a-zA-Z0-9_-]`) before forming file paths.
