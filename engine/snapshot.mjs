import { BYTECODE_VERSION } from './protocol.mjs';
import { KynError } from './diagnostics.mjs';
import {
  Environment, NativeFunction, KynFunction, KynBoundMethod, KynClass, KynInstance,
  KynTuple, KynSlice, KynRange, KynException, KynExceptionType, KynIterator,
  KynGenerator, KynCoroutine, KynSuper, KynHostRef, KynSealedBox, KynNaN, floatValue, markModule, typeName, getAttr,
} from './values.mjs';

const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
let createHash = typeof require === 'function'
  ? require('node:crypto').createHash
  : (isNode ? globalThis.process?.getBuiltinModule?.('node:crypto')?.createHash ?? null : null);
if (isNode && !createHash) {
  import('node:crypto').then((m) => { createHash = m.createHash; }).catch(() => {});
}

export const KSNAP_FORMAT = 'ksnap';
export const KSNAP_VERSION = 1;
export const NO_ERROR = Symbol('no error');

function sha256Hex(input) {
  if (createHash) return createHash('sha256').update(input).digest('hex');
  const bytes = new TextEncoder().encode(input);
  const K = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
  ];
  const H = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);
  const w = new Uint32Array(64);
  const r = (x, n) => (x >>> n) | (x << (32 - n));
  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = view.getUint32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = r(w[i - 15], 7) ^ r(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = r(w[i - 2], 17) ^ r(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const S1 = r(e, 6) ^ r(e, 11) ^ r(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + K[i] + w[i]) >>> 0;
      const S0 = r(a, 2) ^ r(a, 13) ^ r(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    H[0] = (H[0] + a) >>> 0; H[1] = (H[1] + b) >>> 0; H[2] = (H[2] + c) >>> 0; H[3] = (H[3] + d) >>> 0;
    H[4] = (H[4] + e) >>> 0; H[5] = (H[5] + f) >>> 0; H[6] = (H[6] + g) >>> 0; H[7] = (H[7] + h) >>> 0;
  }
  return H.map((x) => x.toString(16).padStart(8, '0')).join('');
}

function encodePlainData(value) {
  if (value === null || value === undefined) return value ?? null;
  if (typeof value === 'boolean' || typeof value === 'string') return value;
  if (typeof value === 'bigint') return { $t: 'bigint', v: value.toString() };
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return { $t: 'float', v: 'NaN' };
    if (value === Infinity) return { $t: 'float', v: 'Infinity' };
    if (value === -Infinity) return { $t: 'float', v: '-Infinity' };
    if (Object.is(value, -0)) return { $t: 'float', v: '-0' };
    return value;
  }
  if (Array.isArray(value)) return value.map(encodePlainData);
  if (typeof value === 'object') {
    const out = {};
    for (const key of Object.keys(value)) {
      out[key] = encodePlainData(value[key]);
    }
    return out;
  }
  throw new KynError('E_SNAPSHOT', `Cannot encode plain bytecode value of type ${typeof value}`);
}

function decodePlainData(value) {
  if (value === null || value === undefined) return value ?? null;
  if (typeof value === 'boolean' || typeof value === 'string' || typeof value === 'number') return value;
  if (Array.isArray(value)) return value.map(decodePlainData);
  if (typeof value === 'object') {
    if (value.$t === 'bigint') return BigInt(value.v);
    if (value.$t === 'float') {
      if (value.v === 'NaN') return NaN;
      if (value.v === 'Infinity') return Infinity;
      if (value.v === '-Infinity') return -Infinity;
      if (value.v === '-0') return -0;
    }
    const out = {};
    for (const key of Object.keys(value)) {
      out[key] = decodePlainData(value[key]);
    }
    return out;
  }
  return value;
}

function canonicalizeChunk(chunk) {
  if (!chunk || typeof chunk !== 'object') return chunk;
  const encodeInst = (inst) => {
    const out = { op: inst.op };
    if (inst.arg !== null && inst.arg !== undefined) {
      out.arg = canonicalizeArg(inst.arg);
    } else {
      out.arg = null;
    }
    return out;
  };
  const canonicalizeArg = (val) => {
    if (val === null || val === undefined || (typeof val === 'symbol' && val.description === 'no error')) return null;
    if (typeof val === 'boolean' || typeof val === 'string') return val;
    if (typeof val === 'bigint') return { $t: 'bigint', v: val.toString() };
    if (typeof val === 'number') return encodePlainData(val);
    if (Array.isArray(val)) return val.map(canonicalizeArg);
    if (typeof val === 'object') {
      if (Array.isArray(val.instructions)) {
        return canonicalizeChunk(val);
      }
      const out = {};
      for (const k of Object.keys(val).sort()) {
        if (k === 'span') continue;
        out[k] = canonicalizeArg(val[k]);
      }
      return out;
    }
    return val;
  };
  return {
    version: chunk.version ?? BYTECODE_VERSION,
    name: chunk.name ?? '<module>',
    instructions: (chunk.instructions || []).map(encodeInst),
  };
}


export function indexChunkTree(rootChunk) {
  const chunkToId = new Map();
  const idToChunk = [];
  const visit = (val) => {
    if (!val || typeof val !== 'object') return;
    if (Array.isArray(val)) {
      for (const item of val) visit(item);
      return;
    }
    if (Array.isArray(val.instructions)) {
      if (chunkToId.has(val)) return;
      const id = idToChunk.length;
      chunkToId.set(val, id);
      idToChunk.push(val);
      for (const inst of val.instructions) {
        if (inst && inst.arg !== null && inst.arg !== undefined) {
          visit(inst.arg);
        }
      }
      return;
    }
    for (const k of Object.keys(val).sort()) {
      if (k === 'span') continue;
      visit(val[k]);
    }
  };
  if (rootChunk) visit(rootChunk);
  return { chunkToId, idToChunk };
}

export function computeBytecodeHash(chunk) {
  const canonical = canonicalizeChunk(chunk);
  return sha256Hex(JSON.stringify(canonical));
}

export class Snapshot {
  constructor(payload) {
    this.format = payload.format || KSNAP_FORMAT;
    this.version = payload.version ?? KSNAP_VERSION;
    this.bytecodeVersion = payload.bytecodeVersion ?? BYTECODE_VERSION;
    this.bytecodeHash = payload.bytecodeHash;
    this.reason = payload.reason || 'suspend';
    this.sourceHost = payload.sourceHost ?? null;
    this.targetHost = payload.targetHost ?? null;
    this.custody = payload.custody ?? null;
    this.suspendValue = payload.suspendValue ?? null;
    this.pushResumeValue = Boolean(payload.pushResumeValue);
    this.includeChunks = payload.includeChunks !== undefined ? Boolean(payload.includeChunks) : Array.isArray(payload.chunks);
    this.stats = payload.stats || { steps: 0, memoryBytes: 0, createdAt: new Date().toISOString() };
    this.chunks = Array.isArray(payload.chunks) ? payload.chunks : null;
    this.extraChunks = Array.isArray(payload.extraChunks) && payload.extraChunks.length ? payload.extraChunks : null;
    this.arena = payload.arena || [];
    this.frames = payload.frames || [];
    this.exceptions = payload.exceptions || [];
  }

  serialize() {
    return Snapshot.serialize(this);
  }

  fork() {
    return Snapshot.deserialize(Snapshot.serialize(this));
  }

  static serialize(snapshot) {
    if (!(snapshot instanceof Snapshot)) {
      throw new KynError('E_SNAPSHOT', 'Snapshot.serialize requires a Snapshot instance');
    }
    const out = {
      format: snapshot.format,
      version: snapshot.version,
      bytecodeVersion: snapshot.bytecodeVersion,
      bytecodeHash: snapshot.bytecodeHash,
      reason: snapshot.reason,
      ...(snapshot.sourceHost ? { sourceHost: snapshot.sourceHost } : {}),
      ...(snapshot.targetHost ? { targetHost: snapshot.targetHost } : {}),
      ...(snapshot.custody ? { custody: snapshot.custody } : {}),
      suspendValue: snapshot.suspendValue,
      pushResumeValue: snapshot.pushResumeValue,
      includeChunks: snapshot.includeChunks,
      stats: snapshot.stats,
      arena: snapshot.arena,
      frames: snapshot.frames,
    };
    if (snapshot.exceptions && snapshot.exceptions.length) {
      out.exceptions = snapshot.exceptions;
    }
    if (snapshot.includeChunks && Array.isArray(snapshot.chunks)) {
      out.chunks = snapshot.chunks;
    } else if (Array.isArray(snapshot.extraChunks) && snapshot.extraChunks.length) {
      out.extraChunks = snapshot.extraChunks;
    }
    return JSON.stringify(out);
  }

  static deserialize(raw) {
    let data;
    try {
      data = typeof raw === 'string' ? JSON.parse(raw) : raw;
    } catch (err) {
      throw new KynError('E_SNAPSHOT', `Invalid .ksnap JSON: ${err.message}`);
    }
    if (!data || typeof data !== 'object') {
      throw new KynError('E_SNAPSHOT', 'Invalid .ksnap payload');
    }
    if (data.format !== KSNAP_FORMAT) {
      throw new KynError('E_SNAPSHOT', `Unsupported snapshot format: ${data.format}`);
    }
    if (data.version !== KSNAP_VERSION) {
      throw new KynError('E_SNAPSHOT', `Unsupported .ksnap version: ${data.version}`);
    }
    if (data.bytecodeVersion !== BYTECODE_VERSION) {
      throw new KynError('E_SNAPSHOT', `Incompatible bytecode version: ${data.bytecodeVersion} (expected ${BYTECODE_VERSION})`);
    }
    if (typeof data.bytecodeHash !== 'string' || !/^[0-9a-f]{64}$/i.test(data.bytecodeHash)) {
      throw new KynError('E_SNAPSHOT', 'Missing or invalid bytecodeHash in .ksnap header');
    }
    if (!Array.isArray(data.arena) || !Array.isArray(data.frames)) {
      throw new KynError('E_SNAPSHOT', 'Corrupt .ksnap structure: missing arena/frames');
    }
    if (data.includeChunks === true && !Array.isArray(data.chunks)) {
      throw new KynError('E_SNAPSHOT', 'Corrupt .ksnap structure: includeChunks=true requires chunks array');
    }
    if (data.chunks !== undefined && data.chunks !== null && !Array.isArray(data.chunks)) {
      throw new KynError('E_SNAPSHOT', 'Corrupt .ksnap structure: invalid chunks field');
    }
    return new Snapshot(data);
  }
}

export function captureSnapshot(vm, { reason = 'suspend', suspendValue = null, pushResumeValue = false, includeChunks = false, sourceHost = null, targetHost = null } = {}) {
  if (!vm.frames || !vm.frames.length) {
    throw new KynError('E_SNAPSHOT', 'Cannot freeze VM with an empty frame stack');
  }

  const rootChunk = vm.frames[0]?.chunk || vm.currentChunk;
  const bytecodeHash = rootChunk ? computeBytecodeHash(rootChunk) : sha256Hex('');

  const chunkMap = new Map();
  const chunks = includeChunks ? [] : null;
  const extraChunks = [];
  const indexed = includeChunks ? null : indexChunkTree(rootChunk);
  const baseCount = indexed ? indexed.idToChunk.length : 0;

  const registerChunk = (chunk) => {
    if (!chunk) return null;
    if (includeChunks) {
      if (chunkMap.has(chunk)) return chunkMap.get(chunk);
      const id = chunks.length;
      chunkMap.set(chunk, id);
      chunks.push(null);
      chunks[id] = encodePlainData(chunk);
      return id;
    }
    if (indexed.chunkToId.has(chunk)) return indexed.chunkToId.get(chunk);
    if (chunkMap.has(chunk)) return baseCount + chunkMap.get(chunk);
    const idx = extraChunks.length;
    chunkMap.set(chunk, idx);
    extraChunks.push(null);
    extraChunks[idx] = encodePlainData(chunk);
    return baseCount + idx;
  };

  const arenaMap = new Map();
  const arena = [];

  const allocArena = (obj, kind) => {
    const id = arena.length;
    const entry = { id, kind };
    arena.push(entry);
    arenaMap.set(obj, id);
    return entry;
  };

  const encodeValue = (val) => {
    if (val === null || val === undefined || val === NO_ERROR) return null;
    if (typeof val === 'boolean' || typeof val === 'string') return val;
    if (typeof val === 'bigint') return { $t: 'bigint', v: val.toString() };
    if (typeof val === 'number') {
      if (Number.isNaN(val)) return { $t: 'float', v: 'NaN' };
      if (val === Infinity) return { $t: 'float', v: 'Infinity' };
      if (val === -Infinity) return { $t: 'float', v: '-Infinity' };
      if (Object.is(val, -0)) return { $t: 'float', v: '-0' };
      return val;
    }
    if (val instanceof KynNaN) return { $t: 'float', v: 'NaN' };
    if (val === vm.builtins) return { $t: 'builtins' };

    if (arenaMap.has(val)) return { $ref: arenaMap.get(val) };

    if (Array.isArray(val)) {
      const entry = allocArena(val, 'list');
      entry.items = val.map(encodeValue);
      return { $ref: entry.id };
    }
    if (val instanceof KynTuple) {
      const entry = allocArena(val, 'tuple');
      entry.items = val.items.map(encodeValue);
      return { $ref: entry.id };
    }
    if (val instanceof Map) {
      const entry = allocArena(val, 'dict');
      entry.isModule = typeName(val) === 'module';
      entry.entries = Array.from(val.entries()).map(([k, v]) => [encodeValue(k), encodeValue(v)]);
      return { $ref: entry.id };
    }
    if (val instanceof Set) {
      const entry = allocArena(val, 'set');
      entry.items = Array.from(val.values()).map(encodeValue);
      return { $ref: entry.id };
    }
    if (val instanceof KynRange) {
      const entry = allocArena(val, 'range');
      entry.start = encodeValue(val.start);
      entry.stop = encodeValue(val.stop);
      entry.step = encodeValue(val.step);
      return { $ref: entry.id };
    }
    if (val instanceof KynSlice) {
      const entry = allocArena(val, 'slice');
      entry.start = encodeValue(val.start);
      entry.stop = encodeValue(val.stop);
      entry.step = encodeValue(val.step);
      return { $ref: entry.id };
    }
    if (val instanceof Environment) {
      const entry = allocArena(val, 'env');
      entry.parent = encodeValue(val.parent);
      entry.bindings = Array.from(val.bindings.entries()).map(([k, v]) => [k, encodeValue(v)]);
      entry.constants = val.constants ? Array.from(val.constants) : [];
      entry.globalNames = val.globalNames ? Array.from(val.globalNames) : [];
      entry.nonlocalNames = val.nonlocalNames ? Array.from(val.nonlocalNames) : [];
      entry.declaredLocals = val.declaredLocals ? Array.from(val.declaredLocals) : [];
      entry.isBuiltins = Boolean(val.isBuiltins);
      entry.methodClass = val.methodClass ? encodeValue(val.methodClass) : null;
      entry.methodReceiver = val.methodReceiver !== undefined ? encodeValue(val.methodReceiver) : undefined;
      entry.functionClosure = val.functionClosure ? encodeValue(val.functionClosure) : null;
      return { $ref: entry.id };
    }
    if (val instanceof NativeFunction) {
      if (val._kynPartial) {
        const entry = allocArena(val, 'partial_fn');
        entry.fn = encodeValue(val._kynPartial.fn);
        entry.boundArgs = val._kynPartial.boundArgs.map(encodeValue);
        entry.boundKwargs = Array.from(val._kynPartial.boundKwargs.entries()).map(([k, v]) => [k, encodeValue(v)]);
        return { $ref: entry.id };
      }
      if (val._boundReceiver !== undefined && val._boundMethodName) {
        const entry = allocArena(val, 'bound_native_method');
        entry.receiver = encodeValue(val._boundReceiver);
        entry.methodName = val._boundMethodName;
        return { $ref: entry.id };
      }
      const entry = allocArena(val, 'native_fn');
      entry.name = val.name;
      return { $ref: entry.id };
    }
    if (val instanceof KynFunction) {
      const entry = allocArena(val, 'kyn_fn');
      entry.name = val.name;
      entry.params = val.params;
      entry.chunkId = registerChunk(val.code);
      entry.closure = encodeValue(val.closure);
      entry.defaults = Array.from(val.defaults.entries()).map(([k, v]) => [k, encodeValue(v)]);
      entry.isGenerator = Boolean(val.isGenerator);
      entry.isAsync = Boolean(val.isAsync);
      entry.classNamespace = val.classNamespace ? encodeValue(val.classNamespace) : null;
      return { $ref: entry.id };
    }
    if (val instanceof KynBoundMethod) {
      const entry = allocArena(val, 'bound_method');
      entry.callable = encodeValue(val.callable);
      entry.self = encodeValue(val.self);
      return { $ref: entry.id };
    }
    if (val instanceof KynClass) {
      const entry = allocArena(val, 'class');
      entry.name = val.name;
      entry.attributes = Array.from(val.attributes.entries()).map(([k, v]) => [k, encodeValue(v)]);
      entry.bases = val.bases.map(encodeValue);
      return { $ref: entry.id };
    }
    if (val instanceof KynInstance) {
      const entry = allocArena(val, 'instance');
      entry.cls = encodeValue(val.cls);
      entry.attributes = Array.from(val.attributes.entries()).map(([k, v]) => [k, encodeValue(v)]);
      return { $ref: entry.id };
    }
    if (val instanceof KynHostRef) {
      const entry = allocArena(val, 'host_ref');
      entry.hostId = val.hostId;
      entry.handleId = val.handleId;
      entry.expiresAtMs = val.expiresAtMs;
      entry.typeTag = val.typeTag;
      return { $ref: entry.id };
    }
    if (val instanceof KynSealedBox) {
      const entry = allocArena(val, 'sealed_box');
      entry.ciphertext = val.ciphertext;
      entry.keyId = val.keyId;
      entry.iv = val.iv;
      entry.tag = val.tag;
      return { $ref: entry.id };
    }
    if (val instanceof KynSuper) {
      const entry = allocArena(val, 'super');
      entry.startClass = encodeValue(val.startClass);
      entry.instanceOrClass = encodeValue(val.instanceOrClass);
      return { $ref: entry.id };
    }
    if (val instanceof KynExceptionType) {
      const entry = allocArena(val, 'exc_type');
      entry.name = val.name;
      entry.baseName = val.baseName instanceof KynExceptionType ? encodeValue(val.baseName) : val.baseName;
      entry.attributes = Array.from(val.attributes.entries()).map(([k, v]) => [k, encodeValue(v)]);
      return { $ref: entry.id };
    }
    if (val instanceof KynException) {
      const entry = allocArena(val, 'exc');
      entry.excType = val.type;
      entry.exceptionType = val.exceptionType ? encodeValue(val.exceptionType) : null;
      entry.message = val.message;
      entry.args = encodeValue(val.args);
      entry.cause = encodeValue(val.cause);
      entry.span = val.span || null;
      return { $ref: entry.id };
    }
    if (val instanceof KynGenerator) {
      const entry = allocArena(val, 'generator');
      entry.fn = encodeValue(val._fn);
      entry.chunkId = registerChunk(val._chunk);
      entry.env = encodeValue(val._env);
      entry.pc = val._pc;
      entry.stack = val._stack.map(encodeValue);
      entry.done = Boolean(val._done);
      entry.started = Boolean(val._started);
      entry.sentValue = encodeValue(val._sentValue);
      if (val._savedFrames && val._savedFrames.length) {
        entry.savedFrames = val._savedFrames.map(encodeFrame);
      }
      return { $ref: entry.id };
    }
    if (val instanceof KynCoroutine) {
      const entry = allocArena(val, 'coroutine');
      entry.fn = encodeValue(val._fn);
      entry.env = encodeValue(val._env);
      entry.done = Boolean(val._done);
      entry.result = encodeValue(val._result);
      return { $ref: entry.id };
    }
    if (val instanceof KynIterator) {
      if (!val.state) {
        throw new KynError('E_SNAPSHOT', 'Cannot serialize opaque native iterator without explicit state');
      }
      const entry = allocArena(val, 'iterator');
      entry.state = encodePlainState(val.state);
      return { $ref: entry.id };
    }
    throw new KynError('E_SNAPSHOT', `Cannot serialize value of type '${typeName(val)}' into .ksnap`);
  };

  const encodePlainState = (state) => {
    if (state === null || state === undefined) return state ?? null;
    if (typeof state === 'boolean' || typeof state === 'string') return state;
    if (typeof state === 'bigint' || typeof state === 'number') return encodeValue(state);
    if (Array.isArray(state)) return state.map(encodePlainState);
    if (state instanceof KynRange || state instanceof KynIterator || state instanceof KynFunction ||
        state instanceof NativeFunction || state instanceof KynBoundMethod || state instanceof KynInstance ||
        state instanceof KynTuple || state instanceof Map || state instanceof Set) {
      return encodeValue(state);
    }
    if (typeof state === 'object') {
      const out = {};
      for (const k of Object.keys(state)) {
        out[k] = encodePlainState(state[k]);
      }
      return out;
    }
    return state;
  };

  const encodeDescriptor = (desc, kindHint) => {
    if (!desc) return null;
    if (kindHint === 'try' || desc.handlers || desc.finallyCode || desc.elseCode) {
      return {
        kind: 'try',
        bodyChunkId: registerChunk(desc.body),
        handlers: (desc.handlers || []).map(h => ({
          typeChunkId: h.type ? registerChunk(h.type) : null,
          name: h.name || null,
          bodyChunkId: registerChunk(h.body),
        })),
        elseChunkId: desc.elseCode ? registerChunk(desc.elseCode) : null,
        finallyChunkId: desc.finallyCode ? registerChunk(desc.finallyCode) : null,
      };
    }
    if (kindHint === 'with' || desc.items) {
      return {
        kind: 'with',
        items: (desc.items || []).map(it => ({
          contextChunkId: registerChunk(it.context),
          target: it.target || null,
        })),
        bodyChunkId: registerChunk(desc.body),
      };
    }
    if (kindHint === 'comprehension' || desc.clauses) {
      return {
        kind: 'comprehension',
        compKind: desc.kind,
        elementChunkId: registerChunk(desc.element),
        keyChunkId: desc.key ? registerChunk(desc.key) : null,
        clauses: (desc.clauses || []).map(c => ({
          iterChunkId: registerChunk(c.iter),
          target: c.target,
          filterChunkIds: (c.filters || []).map(registerChunk),
        })),
      };
    }
    return null;
  };

  function encodeFrame(f) {
    const out = { kind: f.kind, name: f.name, ip: f.ip };
    if (f.fn) out.fn = encodeValue(f.fn);
    if (f.chunk) out.chunkId = registerChunk(f.chunk);
    if (f.stack && f.stack.length) out.stack = f.stack.map(encodeValue);
    if (f.env) out.env = encodeValue(f.env);
    if (f.defers && f.defers.length) out.defers = f.defers.map(d => ({ chunkId: registerChunk(d.code), env: encodeValue(d.env) }));
    if (f.isActivation) out.isActivation = true;
    if (f.isFunc) out.isFunc = true;
    if (f.returnInstance) out.returnInstance = encodeValue(f.returnInstance);
    if (f.tryDescriptor) out.tryDescriptor = encodeDescriptor(f.tryDescriptor, 'try');
    if (f.tryPhase) out.tryPhase = f.tryPhase;
    if (f.tryHandlerIdx) out.tryHandlerIdx = f.tryHandlerIdx;
    if (f.tryCompleted) out.tryCompleted = true;
    if (f.tryPendingError !== undefined && f.tryPendingError !== null && f.tryPendingError !== NO_ERROR) out.tryPendingError = encodeValue(f.tryPendingError);
    if (f.tryPendingReturn) out.tryPendingReturn = { active: f.tryPendingReturn.active, value: encodeValue(f.tryPendingReturn.value) };
    if (f.tryBoundHandlerName) out.tryBoundHandlerName = f.tryBoundHandlerName;
    if (f.tryPushedException) out.tryPushedException = true;
    if (f.withDescriptor) out.withDescriptor = encodeDescriptor(f.withDescriptor, 'with');
    if (f.withPhase) out.withPhase = f.withPhase;
    if (f.withEntered && f.withEntered.length) out.withEntered = f.withEntered.map(encodeValue);
    if (f.withItemIdx) out.withItemIdx = f.withItemIdx;
    if (f.withPendingError !== undefined && f.withPendingError !== null && f.withPendingError !== NO_ERROR) out.withPendingError = encodeValue(f.withPendingError);
    if (f.withPendingReturn) out.withPendingReturn = { active: f.withPendingReturn.active, value: encodeValue(f.withPendingReturn.value) };
    if (f.withPushedException) out.withPushedException = true;
    if (f.deferActive) out.deferActive = true;
    if (f.deferPendingError !== undefined && f.deferPendingError !== null && f.deferPendingError !== NO_ERROR) out.deferPendingError = encodeValue(f.deferPendingError);
    if (f.deferPendingReturn) out.deferPendingReturn = { active: f.deferPendingReturn.active, value: encodeValue(f.deferPendingReturn.value) };
    if (f.deferPushedException) out.deferPushedException = true;
    if (f.hofState) out.hofState = encodePlainState(f.hofState);
    if (f.compDescriptor) out.compDescriptor = encodeDescriptor(f.compDescriptor, 'comprehension');
    if (f.compState) {
      out.compState = {
        result: encodeValue(f.compState.result),
        levels: f.compState.levels.map(l => ({
          clauseIdx: l.clauseIdx,
          phase: l.phase,
          iter: l.iter ? encodeValue(l.iter) : null,
          filterIdx: l.filterIdx ?? 0,
        })),
        pendingKey: f.compState.pendingKey !== undefined ? encodeValue(f.compState.pendingKey) : null,
      };
    }
    if (f.genState) out.genState = encodeValue(f.genState);
    if (f.pendingPostOp) out.pendingPostOp = f.pendingPostOp;
    return out;
  }
  const encodedFrames = vm.frames.map(encodeFrame);

  return new Snapshot({
    format: KSNAP_FORMAT,
    version: KSNAP_VERSION,
    bytecodeVersion: BYTECODE_VERSION,
    bytecodeHash,
    reason,
    sourceHost,
    targetHost,
    suspendValue: encodeValue(suspendValue),
    pushResumeValue,
    includeChunks: Boolean(includeChunks),
    stats: {
      steps: vm.steps,
      memoryBytes: vm.memoryBytes,
      createdAt: new Date().toISOString(),
    },
    chunks: includeChunks ? chunks : null,
    extraChunks: !includeChunks && extraChunks.length ? extraChunks : null,
    arena,
    frames: encodedFrames,
    exceptions: (vm._exceptions || []).map(encodeValue),
  });
}

export function restoreSnapshot(vm, snapshot, { chunk = null } = {}) {
  const snap = snapshot instanceof Snapshot ? snapshot : Snapshot.deserialize(snapshot);
  if (chunk) {
    const expectedHash = computeBytecodeHash(chunk);
    if (expectedHash !== snap.bytecodeHash) {
      throw new KynError(
        'E_SNAPSHOT_MISMATCH',
        `Bytecode hash mismatch: snapshot expects ${snap.bytecodeHash.slice(0, 12)}..., got ${expectedHash.slice(0, 12)}...`,
      );
    }
  }

  let decodedChunks;
  if (snap.includeChunks && Array.isArray(snap.chunks)) {
    decodedChunks = snap.chunks.map(c => decodePlainData(c));
  } else {
    if (!chunk) {
      throw new KynError(
        'E_SNAPSHOT_MISMATCH',
        'Slim .ksnap snapshot requires matching bytecode ({ chunk }) to resume; provide the .kyn/.kbc source or freeze with { includeChunks: true }.',
      );
    }
    const { idToChunk } = indexChunkTree(chunk);
    decodedChunks = snap.extraChunks
      ? [...idToChunk, ...snap.extraChunks.map(c => decodePlainData(c))]
      : idToChunk;
  }
  const objects = new Array(snap.arena.length);

  // Phase 1: Allocate shell instances for all arena entries (cycle-safe!)
  for (let i = 0; i < snap.arena.length; i++) {
    const entry = snap.arena[i];
    switch (entry.kind) {
      case 'list': objects[i] = []; break;
      case 'tuple': objects[i] = new KynTuple([]); break;
      case 'dict': objects[i] = new Map(); break;
      case 'set': objects[i] = new Set(); break;
      case 'range': objects[i] = Object.create(KynRange.prototype); break;
      case 'slice': objects[i] = Object.create(KynSlice.prototype); break;
      case 'env': objects[i] = new Environment(null); break;
      case 'bound_native_method': objects[i] = new NativeFunction(entry.methodName, () => {}); break;
      case 'partial_fn': objects[i] = new NativeFunction('functools.partial_fn', () => {}); break;
      case 'native_fn': {
        const resolved = vm._resolveNativeFunction(entry.name);
        if (!resolved) throw new KynError('E_SNAPSHOT', `Unknown native function '${entry.name}' during resume`);
        objects[i] = resolved;
        break;
      }
      case 'kyn_fn': objects[i] = new KynFunction(entry.name, entry.params, decodedChunks[entry.chunkId]); break;
      case 'bound_method': objects[i] = Object.create(KynBoundMethod.prototype); break;
      case 'class': objects[i] = Object.create(KynClass.prototype); break;
      case 'instance': objects[i] = Object.create(KynInstance.prototype); break;
      case 'super': objects[i] = Object.create(KynSuper.prototype); break;
      case 'host_ref': objects[i] = new KynHostRef(entry.hostId, entry.handleId, entry.expiresAtMs, entry.typeTag); break;
      case 'sealed_box': objects[i] = new KynSealedBox(entry.ciphertext, entry.keyId, entry.iv, entry.tag); break;
      case 'exc_type': objects[i] = new KynExceptionType(entry.name, typeof entry.baseName === 'string' ? entry.baseName : null); break;
      case 'exc': objects[i] = new KynException(entry.excType, entry.message); break;
      case 'generator': objects[i] = Object.create(KynGenerator.prototype); break;
      case 'coroutine': objects[i] = Object.create(KynCoroutine.prototype); break;
      case 'iterator': objects[i] = Object.create(KynIterator.prototype); break;
      default:
        throw new KynError('E_SNAPSHOT', `Unknown arena entry kind '${entry.kind}'`);
    }
  }

  const decodeValue = (val) => {
    if (val === null || val === undefined) return val ?? null;
    if (typeof val === 'boolean' || typeof val === 'string' || typeof val === 'number') return val;
    if (typeof val === 'object') {
      if (val.$t === 'bigint') return BigInt(val.v);
      if (val.$t === 'float') {
        if (val.v === 'NaN') return floatValue(NaN);
        if (val.v === 'Infinity') return Infinity;
        if (val.v === '-Infinity') return -Infinity;
        if (val.v === '-0') return -0;
      }
      if (val.$t === 'builtins') return vm.builtins;
      if (typeof val.$ref === 'number') return objects[val.$ref];
    }
    return val;
  };

  const decodePlainState = (state) => {
    if (state === null || state === undefined) return state ?? null;
    if (typeof state === 'boolean' || typeof state === 'string' || typeof state === 'number') return state;
    if (Array.isArray(state)) return state.map(decodePlainState);
    if (typeof state === 'object') {
      if (state.$t || typeof state.$ref === 'number') return decodeValue(state);
      const out = {};
      for (const k of Object.keys(state)) {
        out[k] = decodePlainState(state[k]);
      }
      return out;
    }
    return state;
  };

  // Phase 2: Populate fields and cyclic references
  for (let i = 0; i < snap.arena.length; i++) {
    const entry = snap.arena[i];
    const obj = objects[i];
    switch (entry.kind) {
      case 'bound_native_method':
        break;
      case 'list':
        for (const item of entry.items) obj.push(decodeValue(item));
        break;
      case 'tuple':
        obj.items = Object.freeze(entry.items.map(decodeValue));
        break;
      case 'dict':
        for (const [k, v] of entry.entries) obj.set(decodeValue(k), decodeValue(v));
        if (entry.isModule) markModule(obj);
        break;
      case 'set':
        for (const item of entry.items) obj.add(decodeValue(item));
        break;
      case 'range':
        obj.start = decodeValue(entry.start);
        obj.stop = decodeValue(entry.stop);
        obj.step = decodeValue(entry.step);
        break;
      case 'slice':
        obj.start = decodeValue(entry.start);
        obj.stop = decodeValue(entry.stop);
        obj.step = decodeValue(entry.step);
        break;
      case 'env':
        obj.parent = decodeValue(entry.parent);
        for (const [k, v] of entry.bindings) obj.bindings.set(k, decodeValue(v));
        obj.constants = entry.constants?.length ? new Set(entry.constants) : null;
        obj.globalNames = entry.globalNames?.length ? new Set(entry.globalNames) : null;
        obj.nonlocalNames = entry.nonlocalNames?.length ? new Set(entry.nonlocalNames) : null;
        obj.declaredLocals = entry.declaredLocals?.length ? new Set(entry.declaredLocals) : null;
        obj.isBuiltins = Boolean(entry.isBuiltins);
        obj.methodClass = entry.methodClass ? decodeValue(entry.methodClass) : null;
        if (entry.methodReceiver !== undefined) obj.methodReceiver = decodeValue(entry.methodReceiver);
        obj.functionClosure = entry.functionClosure ? decodeValue(entry.functionClosure) : null;
        break;
      case 'kyn_fn':
        obj.closure = decodeValue(entry.closure);
        obj.defaults = new Map(entry.defaults.map(([k, v]) => [k, decodeValue(v)]));
        obj.isGenerator = Boolean(entry.isGenerator);
        obj.isAsync = Boolean(entry.isAsync);
        if (entry.classNamespace) obj.classNamespace = decodeValue(entry.classNamespace);
        break;
      case 'bound_method':
        obj.callable = decodeValue(entry.callable);
        obj.self = decodeValue(entry.self);
        obj.name = obj.callable?.name;
        break;
      case 'class': {
        obj.name = entry.name;
        obj.bases = entry.bases.map(decodeValue);
        obj.attributes = new Map(entry.attributes.map(([k, v]) => [k, decodeValue(v)]));
        break;
      }
      case 'partial_fn': {
        const fn = decodeValue(entry.fn);
        const boundArgs = (entry.boundArgs || []).map(decodeValue);
        const boundKwargs = new Map((entry.boundKwargs || []).map(([k, v]) => [k, decodeValue(v)]));
        obj._kynPartial = { fn, boundArgs, boundKwargs };
        obj.callback = (callArgs, callKwargs, callVm) => {
          const mergedKw = new Map(boundKwargs);
          for (const [k, v] of callKwargs) mergedKw.set(k, v);
          return (callVm || vm).call(fn, [...boundArgs, ...callArgs], mergedKw);
        };
        break;
      }
      case 'instance':
        obj.cls = decodeValue(entry.cls);
        obj.attributes = new Map(entry.attributes.map(([k, v]) => [k, decodeValue(v)]));
        break;
      case 'super':
        obj.startClass = decodeValue(entry.startClass);
        obj.instanceOrClass = decodeValue(entry.instanceOrClass);
        obj.owner = obj.instanceOrClass instanceof KynInstance ? obj.instanceOrClass.cls : obj.instanceOrClass;
        break;
      case 'host_ref':
      case 'sealed_box':
        break;
      case 'exc_type':
        obj.baseName = typeof entry.baseName === 'string' || entry.baseName === null ? entry.baseName : decodeValue(entry.baseName);
        obj.attributes = new Map(entry.attributes.map(([k, v]) => [k, decodeValue(v)]));
        break;
      case 'exc':
        obj.exceptionType = entry.exceptionType ? decodeValue(entry.exceptionType) : null;
        obj.args = decodeValue(entry.args);
        obj.cause = decodeValue(entry.cause);
        obj.span = entry.span;
        break;
      case 'generator': {
        const fn = decodeValue(entry.fn);
        const env = decodeValue(entry.env);
        obj._vm = vm;
        obj._fn = fn;
        obj._chunk = decodedChunks[entry.chunkId];
        obj._env = env;
        obj._pc = entry.pc;
        obj._stack = entry.stack.map(decodeValue);
        obj._done = Boolean(entry.done);
        obj._started = Boolean(entry.started);
        obj._sentValue = decodeValue(entry.sentValue);
        obj._savedFrames = entry.savedFrames ? entry.savedFrames.map(decodeFrame) : null;
        obj._initBindings();
        break;
      }
      case 'coroutine':
        obj._vm = vm;
        obj._fn = decodeValue(entry.fn);
        obj._env = decodeValue(entry.env);
        obj._done = Boolean(entry.done);
        obj._result = decodeValue(entry.result);
        break;
      case 'iterator': {
        const state = decodePlainState(entry.state);
        const rebuilt = KynIterator.fromState(state, vm);
        obj.advance = rebuilt.advance;
        obj.vm = vm;
        obj.state = rebuilt.state;
        break;
      }
    }
  }

  function decodeDescriptor(desc) {
    if (!desc) return null;
    if (desc.kind === 'try') {
      return {
        body: decodedChunks[desc.bodyChunkId],
        handlers: desc.handlers.map(h => ({
          type: h.typeChunkId !== null ? decodedChunks[h.typeChunkId] : null,
          name: h.name,
          body: decodedChunks[h.bodyChunkId],
        })),
        elseCode: desc.elseChunkId !== null ? decodedChunks[desc.elseChunkId] : null,
        finallyCode: desc.finallyChunkId !== null ? decodedChunks[desc.finallyChunkId] : null,
      };
    }
    if (desc.kind === 'with') {
      return {
        items: desc.items.map(it => ({
          context: decodedChunks[it.contextChunkId],
          target: it.target,
        })),
        body: decodedChunks[desc.bodyChunkId],
      };
    }
    if (desc.kind === 'comprehension') {
      return {
        kind: desc.compKind,
        element: decodedChunks[desc.elementChunkId],
        key: desc.keyChunkId !== null && desc.keyChunkId !== undefined ? decodedChunks[desc.keyChunkId] : null,
        clauses: (desc.clauses || []).map(c => ({
          iter: decodedChunks[c.iterChunkId],
          target: c.target,
          filters: (c.filterChunkIds || []).map(id => decodedChunks[id]),
        })),
      };
    }
    return null;
  }

  const ensureClassMro = (cls, visiting = new Set()) => {
    if (Array.isArray(cls.mro) && cls.mro.length > 0) return cls.mro;
    if (visiting.has(cls)) throw new KynError('E_SNAPSHOT', `Cyclic class inheritance in '${cls.name}'`);
    visiting.add(cls);
    for (const base of cls.bases || []) {
      ensureClassMro(base, visiting);
    }
    visiting.delete(cls);
    const fresh = new KynClass(cls.name, cls.attributes, cls.bases);
    cls.mro = fresh.mro;
    return cls.mro;
  };

  let restoredBytes = 0;
  for (let i = 0; i < snap.arena.length; i++) {
    const entry = snap.arena[i];
    if (entry.kind === 'class') {
      ensureClassMro(objects[i]);
    } else if (entry.kind === 'bound_native_method') {
      const obj = objects[i];
      const recv = decodeValue(entry.receiver);
      const resolved = getAttr(recv, entry.methodName, vm);
      obj.callback = resolved.callback;
      obj._boundReceiver = recv;
      obj._boundMethodName = entry.methodName;
    } else if (entry.kind === 'list' || entry.kind === 'tuple') {
      restoredBytes += 8 + (entry.items?.length || 0) * 8;
    } else if (entry.kind === 'dict') {
      restoredBytes += 8 + (entry.entries?.length || 0) * 16;
    } else if (entry.kind === 'set') {
      restoredBytes += 8 + (entry.items?.length || 0) * 8;
    } else if (entry.kind === 'instance') {
      restoredBytes += 16 + (entry.attributes?.length || 0) * 16;
    }
  }
  const baseMemory = Math.max(Number(snap.stats?.memoryBytes) || 0, restoredBytes);
  if (baseMemory > 0) vm.allocateMemory(baseMemory);

  function decodeFrame(f) {
    return {
    kind: f.kind,
    name: f.name,
    fn: f.fn ? decodeValue(f.fn) : null,
    chunk: f.chunkId !== null && f.chunkId !== undefined ? decodedChunks[f.chunkId] : null,
    ip: f.ip,
    stack: (f.stack || []).map(decodeValue),
    env: f.env ? decodeValue(f.env) : null,
    defers: (f.defers || []).map(d => ({ code: decodedChunks[d.chunkId], env: decodeValue(d.env) })),
    isActivation: Boolean(f.isActivation),
    isFunc: Boolean(f.isFunc),
    returnInstance: f.returnInstance ? decodeValue(f.returnInstance) : null,
    tryDescriptor: f.tryDescriptor ? decodeDescriptor(f.tryDescriptor) : null,
    tryPhase: f.tryPhase,
    tryHandlerIdx: f.tryHandlerIdx ?? 0,
    tryCompleted: Boolean(f.tryCompleted),
    tryPendingError: f.tryPendingError !== null && f.tryPendingError !== undefined ? decodeValue(f.tryPendingError) : NO_ERROR,
    tryPendingReturn: f.tryPendingReturn ? { active: f.tryPendingReturn.active, value: decodeValue(f.tryPendingReturn.value) } : null,
    tryBoundHandlerName: f.tryBoundHandlerName ?? null,
    tryPushedException: Boolean(f.tryPushedException),
    withDescriptor: f.withDescriptor ? decodeDescriptor(f.withDescriptor) : null,
    withPhase: f.withPhase,
    withEntered: (f.withEntered || []).map(decodeValue),
    withItemIdx: f.withItemIdx ?? 0,
    withPendingError: f.withPendingError !== null && f.withPendingError !== undefined ? decodeValue(f.withPendingError) : NO_ERROR,
    withPendingReturn: f.withPendingReturn ? { active: f.withPendingReturn.active, value: decodeValue(f.withPendingReturn.value) } : null,
    withPushedException: Boolean(f.withPushedException),
    deferActive: Boolean(f.deferActive),
    deferPendingError: f.deferPendingError !== null && f.deferPendingError !== undefined ? decodeValue(f.deferPendingError) : NO_ERROR,
    deferPendingReturn: f.deferPendingReturn ? { active: f.deferPendingReturn.active, value: decodeValue(f.deferPendingReturn.value) } : null,
    deferPushedException: Boolean(f.deferPushedException),
    hofState: f.hofState ? decodePlainState(f.hofState) : null,
    compDescriptor: f.compDescriptor ? decodeDescriptor(f.compDescriptor) : null,
    compState: f.compState ? {
      result: decodeValue(f.compState.result),
      levels: (f.compState.levels || []).map(l => ({
        clauseIdx: l.clauseIdx,
        phase: l.phase,
        iter: l.iter ? decodeValue(l.iter) : null,
        filterIdx: l.filterIdx ?? 0,
      })),
      pendingKey: f.compState.pendingKey !== null && f.compState.pendingKey !== undefined ? decodeValue(f.compState.pendingKey) : null,
    } : null,
    genState: f.genState ? decodeValue(f.genState) : null,
    pendingPostOp: f.pendingPostOp ?? null,
    };
  }
  const frames = snap.frames.map(decodeFrame);

  return {
    frames,
    exceptions: (snap.exceptions || []).map(decodeValue),
    suspendValue: decodeValue(snap.suspendValue),
    pushResumeValue: snap.pushResumeValue,
    stats: snap.stats,
  };
}
