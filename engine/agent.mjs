import fs from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { compile } from './compiler.mjs';
import { VirtualMachine } from './vm.mjs';
import { Snapshot } from './snapshot.mjs';
import { KynError } from './diagnostics.mjs';
import { createBuiltins, createStandardModules } from './stdlib.mjs';
import { createPolicyChecker } from './policy.mjs';
import { NativeFunction, KynTuple, KynInstance, Environment } from './values.mjs';

export function toJsPlain(val, seen = new WeakSet()) {
  if (val === null || val === undefined) return null;
  if (typeof val === 'boolean' || typeof val === 'string' || typeof val === 'number') return val;
  if (typeof val === 'bigint') {
    return val >= BigInt(Number.MIN_SAFE_INTEGER) && val <= BigInt(Number.MAX_SAFE_INTEGER)
      ? Number(val)
      : val.toString();
  }
  if (typeof val !== 'object') return String(val);
  if (seen.has(val)) return '[Circular]';
  seen.add(val);

  if (Array.isArray(val)) return val.map((item) => toJsPlain(item, seen));
  if (val instanceof KynTuple) return val.items.map((item) => toJsPlain(item, seen));
  if (val instanceof Set) return Array.from(val).map((item) => toJsPlain(item, seen));
  if (val instanceof Map) {
    const obj = {};
    for (const [k, v] of val.entries()) {
      obj[String(toJsPlain(k, seen))] = toJsPlain(v, seen);
    }
    return obj;
  }
  if (val instanceof KynInstance) {
    const obj = { __class__: val.cls?.name || 'Instance' };
    if (val.attributes instanceof Map) {
      for (const [k, v] of val.attributes.entries()) {
        obj[String(k)] = toJsPlain(v, seen);
      }
    }
    return obj;
  }
  return val;
}

export function toKynValue(val) {
  if (val === null || val === undefined) return null;
  if (typeof val === 'boolean' || typeof val === 'string' || typeof val === 'bigint') return val;
  if (typeof val === 'number') {
    if (Number.isInteger(val) && Number.isSafeInteger(val)) return BigInt(val);
    return val;
  }
  if (Array.isArray(val)) return val.map(toKynValue);
  if (typeof val === 'object') {
    if (val instanceof Map || val instanceof Set || val instanceof KynTuple) return val;
    const m = new Map();
    for (const [k, v] of Object.entries(val)) {
      m.set(k, toKynValue(v));
    }
    return m;
  }
  return val;
}

export class MemorySnapshotStore {
  constructor() {
    this._records = new Map();
  }

  save(runId, record) {
    this._records.set(String(runId), structuredClone(record));
  }

  load(runId) {
    const rec = this._records.get(String(runId));
    return rec ? structuredClone(rec) : null;
  }

  delete(runId) {
    return this._records.delete(String(runId));
  }

  list() {
    return Array.from(this._records.keys());
  }
}

export class FileSnapshotStore {
  constructor(dirPath) {
    this.dirPath = path.resolve(dirPath);
    fs.mkdirSync(this.dirPath, { recursive: true });
  }

  _fileFor(runId) {
    const safe = String(runId).replace(/[^a-zA-Z0-9_.-]/g, '_');
    if (!safe || safe === '.' || safe === '..') {
      throw new KynError('E_AGENT_STORE', `Invalid runId: ${runId}`);
    }
    return path.join(this.dirPath, `${safe}.json`);
  }

  save(runId, record) {
    const target = this._fileFor(runId);
    const temp = path.join(this.dirPath, `.${path.basename(target)}.${randomUUID()}.tmp`);
    fs.writeFileSync(temp, JSON.stringify(record, null, 2), 'utf8');
    fs.renameSync(temp, target);
  }

  load(runId) {
    const target = this._fileFor(runId);
    if (!fs.existsSync(target)) return null;
    return JSON.parse(fs.readFileSync(target, 'utf8'));
  }

  delete(runId) {
    const target = this._fileFor(runId);
    if (!fs.existsSync(target)) return false;
    fs.unlinkSync(target);
    return true;
  }

  list() {
    if (!fs.existsSync(this.dirPath)) return [];
    return fs.readdirSync(this.dirPath)
      .filter((f) => f.endsWith('.json') && !f.startsWith('.'))
      .map((f) => f.slice(0, -5));
  }
}

export function createAgentBuiltins() {
  const askHuman = new NativeFunction('ask_human', (args, _kw, vm) => {
    const prompt = args.length > 0 ? toJsPlain(args[0]) : 'Approval required';
    const options = args.length > 1 ? toJsPlain(args[1]) : null;
    vm.suspend(toKynValue({ __kynAgentOp: 'human_approval', prompt, options }));
    return null;
  });

  const checkpoint = new NativeFunction('checkpoint', (args, _kw, vm) => {
    const label = args.length > 0 ? toJsPlain(args[0]) : null;
    vm.suspend(toKynValue({ __kynAgentOp: 'checkpoint', label }));
    return null;
  });

  const durableCall = new NativeFunction('durable_call', (args, _kw, vm) => {
    const name = args.length > 0 ? String(toJsPlain(args[0])) : 'default';
    const payload = args.length > 1 ? toJsPlain(args[1]) : null;
    vm.suspend(toKynValue({ __kynAgentOp: 'host_effect', name, payload }));
    return null;
  });

  return { ask_human: askHuman, checkpoint, durable_call: durableCall };
}

export class DurableAgentRunner {
  constructor({
    source = null,
    chunk = null,
    filename = '<agent>',
    policy = null,
    sandbox = false,
    maxSteps = 10_000_000,
    maxFrames = 256,
    maxMemoryBytes = 128 * 1024 * 1024,
    maxWallTimeMs = null,
    moduleLoader = null,
    autoPreempt = false,
    includeChunks = false,
    store = new MemorySnapshotStore(),
    effectHandlers = {},
    autoExecuteEffects = true,
    stdout = () => {},
  } = {}) {
    if (!chunk && typeof source !== 'string') {
      throw new KynError('E_AGENT', 'DurableAgentRunner requires either source or chunk');
    }
    this.source = source;
    this.chunk = chunk || compile(source, filename);
    this.filename = filename;
    this.policy = policy;
    this.sandbox = Boolean(sandbox);
    this.maxSteps = maxSteps;
    this.maxFrames = maxFrames;
    this.maxMemoryBytes = maxMemoryBytes;
    this.maxWallTimeMs = maxWallTimeMs;
    this.moduleLoader = moduleLoader;
    this.autoPreempt = Boolean(autoPreempt);
    this.includeChunks = Boolean(includeChunks);
    this.store = store;
    this.effectHandlers = effectHandlers || {};
    this.autoExecuteEffects = Boolean(autoExecuteEffects);
    this.stdout = stdout;
  }

  _createVm() {
    const agentBuiltins = createAgentBuiltins();
    const builtins = { ...createBuiltins({ stdout: this.stdout }), ...agentBuiltins };
    const vm = new VirtualMachine({
      builtins,
      stdout: this.stdout,
      maxSteps: this.maxSteps,
      maxFrames: this.maxFrames,
      maxMemoryBytes: this.maxMemoryBytes,
      maxWallTimeMs: this.maxWallTimeMs,
      moduleLoader: this.moduleLoader,
      sandbox: this.sandbox,
      policy: this.policy,
      policyChecker: this.policy ? createPolicyChecker(this.policy) : null,
      autoPreempt: this.autoPreempt,
    });
    vm.registerNativeModules(createStandardModules());
    return vm;
  }

  async _drive(runId, vm, initialStatus, initialEnv, initialResult, record) {
    let status = initialStatus;
    let env = initialEnv;
    let result = initialResult;

    while (status === 'suspended' || vm.isSuspended) {
      const rawVal = toJsPlain(vm._suspended?.value);
      const snap = vm.freeze({ includeChunks: this.includeChunks });
      const snapJson = snap.serialize();
      const op = rawVal && typeof rawVal === 'object' ? rawVal.__kynAgentOp : null;

      if (op === 'checkpoint') {
        const entry = {
          stepIndex: record.timeline.length,
          kind: 'checkpoint',
          label: rawVal.label ?? `checkpoint_${record.timeline.length}`,
          snapshotJson: snapJson,
          bytes: Buffer.byteLength(snapJson, 'utf8'),
          createdAt: new Date().toISOString(),
        };
        record.timeline.push(entry);
        record.snapshotJson = snapJson;
        record.status = 'running';
        this.store.save(runId, record);

        const nextVm = this._createVm();
        const resumeArg = toKynValue(rawVal.label ?? true);
        const res = nextVm.resume(Snapshot.deserialize(snapJson), resumeArg, {
          chunk: this.chunk,
          autoPreempt: this.autoPreempt,
          includeChunks: this.includeChunks,
        });
        vm = nextVm;
        status = res.status;
        env = res.env ?? null;
        result = res.result ?? null;
        continue;
      }

      if (op === 'host_effect' && this.autoExecuteEffects && typeof this.effectHandlers[rawVal.name] === 'function') {
        const entry = {
          stepIndex: record.timeline.length,
          kind: 'host_effect',
          label: rawVal.name,
          payload: rawVal.payload ?? null,
          snapshotJson: snapJson,
          bytes: Buffer.byteLength(snapJson, 'utf8'),
          createdAt: new Date().toISOString(),
        };
        record.timeline.push(entry);
        this.store.save(runId, record);

        const effectOutput = await this.effectHandlers[rawVal.name](rawVal.payload, { runId, stepIndex: entry.stepIndex });
        const nextVm = this._createVm();
        const res = nextVm.resume(Snapshot.deserialize(snapJson), toKynValue(effectOutput), {
          chunk: this.chunk,
          autoPreempt: this.autoPreempt,
          includeChunks: this.includeChunks,
        });
        vm = nextVm;
        status = res.status;
        env = res.env ?? null;
        result = res.result ?? null;
        continue;
      }

      const kind = op || snap.reason || 'suspend';
      const entry = {
        stepIndex: record.timeline.length,
        kind,
        label: op === 'human_approval' ? rawVal.prompt : (op === 'host_effect' ? rawVal.name : snap.reason),
        snapshotJson: snapJson,
        bytes: Buffer.byteLength(snapJson, 'utf8'),
        createdAt: new Date().toISOString(),
      };
      record.timeline.push(entry);
      record.snapshotJson = snapJson;
      record.status = 'suspended';
      record.lastSuspend = toJsPlain(rawVal);
      this.store.save(runId, record);

      return {
        status: 'suspended',
        runId,
        kind,
        prompt: op === 'human_approval' ? rawVal.prompt : undefined,
        options: op === 'human_approval' ? rawVal.options : undefined,
        effectName: op === 'host_effect' ? rawVal.name : undefined,
        payload: op === 'host_effect' ? rawVal.payload : toJsPlain(rawVal),
        snapshot: snap,
        bytes: entry.bytes,
        timeline: record.timeline.map(({ stepIndex, kind: k, label, bytes, createdAt }) => ({stepIndex, kind: k, label, bytes, createdAt })),
      };
    }

    record.status = 'completed';
    record.snapshotJson = null;
    this.store.save(runId, record);

    return {
      status: 'completed',
      runId,
      env,
      result: toJsPlain(result),
      timeline: record.timeline.map(({ stepIndex, kind, label, bytes, createdAt }) => ({ stepIndex, kind, label, bytes, createdAt })),
    };
  }

  async start(globals = {}, runId = randomUUID()) {
    const vm = this._createVm();
    const record = {
      runId,
      filename: this.filename,
      status: 'running',
      snapshotJson: null,
      timeline: [],
      createdAt: new Date().toISOString(),
    };
    const kynGlobals = globals instanceof Environment
      ? globals
      : Object.fromEntries(Object.entries(globals).map(([k, v]) => [k, toKynValue(v)]));

    if (this.autoPreempt) {
      const res = vm.runWithPreemption(this.chunk, kynGlobals, { includeChunks: this.includeChunks });
      return this._drive(runId, vm, res.status, res.env ?? null, res.result ?? null, record);
    }

    const env = vm.run(this.chunk, kynGlobals);
    const status = vm.isSuspended ? 'suspended' : 'completed';
    return this._drive(runId, vm, status, env, null, record);
  }

  async resume(runId, resumeValue = null) {
    const record = this.store.load(runId);
    if (!record || !record.snapshotJson) {
      throw new KynError('E_AGENT_RESUME', `No suspended snapshot found for runId '${runId}'`);
    }
    const snap = Snapshot.deserialize(record.snapshotJson);
    const vm = this._createVm();
    const res = vm.resume(snap, toKynValue(resumeValue), {
      chunk: this.chunk,
      autoPreempt: this.autoPreempt,
      includeChunks: this.includeChunks,
    });
    return this._drive(runId, vm, res.status, res.env ?? null, res.result ?? null, record);
  }

  async fork(runId, branchRunId = randomUUID(), resumeValue = null, { autoResume = false } = {}) {
    const record = this.store.load(runId);
    if (!record || !record.snapshotJson) {
      throw new KynError('E_AGENT_FORK', `No suspended snapshot found to fork for runId '${runId}'`);
    }
    const forkedSnap = Snapshot.deserialize(record.snapshotJson).fork();
    const forkedJson = forkedSnap.serialize();
    const branchRecord = {
      runId: branchRunId,
      parentRunId: runId,
      filename: record.filename,
      status: 'suspended',
      snapshotJson: forkedJson,
      timeline: record.timeline.map((e) => ({ ...e })),
      lastSuspend: record.lastSuspend ?? null,
      createdAt: new Date().toISOString(),
    };
    this.store.save(branchRunId, branchRecord);

    if (autoResume) {
      return this.resume(branchRunId, resumeValue);
    }
    return {
      status: 'suspended',
      runId: branchRunId,
      parentRunId: runId,
      snapshot: forkedSnap,
      bytes: Buffer.byteLength(forkedJson, 'utf8'),
    };
  }

  async rewind(runId, stepIndex, newResumeValue = null, { targetRunId = runId } = {}) {
    const record = this.store.load(runId);
    if (!record || !Array.isArray(record.timeline) || stepIndex < 0 || stepIndex >= record.timeline.length) {
      throw new KynError('E_AGENT_REWIND', `Invalid rewind stepIndex ${stepIndex} for runId '${runId}'`);
    }
    const targetEntry = record.timeline[stepIndex];
    const snap = Snapshot.deserialize(targetEntry.snapshotJson).fork();
    const rewoundRecord = {
      runId: targetRunId,
      parentRunId: targetRunId === runId ? record.parentRunId : runId,
      filename: record.filename,
      status: 'suspended',
      snapshotJson: snap.serialize(),
      timeline: record.timeline.slice(0, stepIndex + 1).map((e) => ({ ...e })),
      createdAt: new Date().toISOString(),
    };
    this.store.save(targetRunId, rewoundRecord);
    return this.resume(targetRunId, newResumeValue);
  }

  getTimeline(runId) {
    const record = this.store.load(runId);
    if (!record) return [];
    return record.timeline.map(({ stepIndex, kind, label, bytes, createdAt }) => ({
      stepIndex, kind, label, bytes, createdAt,
    }));
  }
}
