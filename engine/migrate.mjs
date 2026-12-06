import crypto from 'node:crypto';
import { KynError } from './diagnostics.mjs';
import { KynSealedBox } from './values.mjs';
import { Snapshot, computeBytecodeHash, indexChunkTree } from './snapshot.mjs';

export const DEFAULT_DEV_SEAL_KEY = 'kyn-dev-seal-key-v1-do-not-use-in-prod';

function deriveAesKey(secret) {
  const raw = secret || DEFAULT_DEV_SEAL_KEY;
  if (Buffer.isBuffer(raw) && raw.length === 32) return raw;
  return crypto.createHash('sha256').update(String(raw), 'utf8').digest();
}

function encodePlainForSeal(value, seen = new Set()) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'boolean' || typeof value === 'string') return value;
  if (typeof value === 'bigint') return { $t: 'bigint', v: value.toString() };
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return { $t: 'float', v: 'NaN' };
    if (!Number.isFinite(value)) return { $t: 'float', v: value > 0 ? 'Infinity' : '-Infinity' };
    return value;
  }
  if (Array.isArray(value)) {
    if (seen.has(value)) throw new KynError('E_SEALED_BOX_INVALID', 'Cyclic structures cannot be sealed directly.');
    seen.add(value);
    const out = value.map(v => encodePlainForSeal(v, seen));
    seen.delete(value);
    return out;
  }
  if (value instanceof Map) {
    if (seen.has(value)) throw new KynError('E_SEALED_BOX_INVALID', 'Cyclic structures cannot be sealed directly.');
    seen.add(value);
    const entries = [];
    for (const [k, v] of value.entries()) entries.push([encodePlainForSeal(k, seen), encodePlainForSeal(v, seen)]);
    seen.delete(value);
    return { $t: 'dict', entries };
  }
  if (typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = encodePlainForSeal(v, seen);
    return out;
  }
  throw new KynError('E_SEALED_BOX_INVALID', `Unsupported value type in seal_box: ${typeof value}`);
}

function decodePlainFromSeal(raw) {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'boolean' || typeof raw === 'string' || typeof raw === 'number') return raw;
  if (Array.isArray(raw)) return raw.map(decodePlainFromSeal);
  if (typeof raw === 'object') {
    if (raw.$t === 'bigint') return BigInt(raw.v);
    if (raw.$t === 'float') {
      if (raw.v === 'NaN') return NaN;
      if (raw.v === 'Infinity') return Infinity;
      if (raw.v === '-Infinity') return -Infinity;
    }
    if (raw.$t === 'dict') {
      const m = new Map();
      for (const [k, v] of raw.entries) m.set(decodePlainFromSeal(k), decodePlainFromSeal(v));
      return m;
    }
    const out = {};
    for (const [k, v] of Object.entries(raw)) out[k] = decodePlainFromSeal(v);
    return out;
  }
  return raw;
}

export function sealValue(value, secret = DEFAULT_DEV_SEAL_KEY, keyId = 'default') {
  const key = deriveAesKey(secret);
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv('aes-256-gcm', key, iv);
  const aad = Buffer.from(String(keyId), 'utf8');
  cipher.setAAD(aad);
  const plaintext = Buffer.from(JSON.stringify(encodePlainForSeal(value)), 'utf8');
  const ciphertext = Buffer.concat([cipher.update(plaintext), cipher.final()]);
  const tag = cipher.getAuthTag();
  return new KynSealedBox(
    ciphertext.toString('base64'),
    String(keyId),
    iv.toString('base64'),
    tag.toString('base64'),
  );
}

export function unsealValue(box, secret = DEFAULT_DEV_SEAL_KEY) {
  if (!(box instanceof KynSealedBox)) {
    throw new KynError('E_SEALED_BOX_INVALID', 'unseal_box requires a SealedBox instance.');
  }
  try {
    const key = deriveAesKey(secret);
    const iv = Buffer.from(box.iv, 'base64');
    const tag = Buffer.from(box.tag, 'base64');
    const ciphertext = Buffer.from(box.ciphertext, 'base64');
    const decipher = crypto.createDecipheriv('aes-256-gcm', key, iv);
    decipher.setAAD(Buffer.from(String(box.keyId), 'utf8'));
    decipher.setAuthTag(tag);
    const plaintext = Buffer.concat([decipher.update(ciphertext), decipher.final()]).toString('utf8');
    return decodePlainFromSeal(JSON.parse(plaintext));
  } catch (err) {
    if (err instanceof KynError) throw err;
    throw new KynError('E_SEALED_BOX_INVALID', `Failed to unseal SealedBox '${box.keyId}': authentication failed.`);
  }
}

function custodyPayload(snap) {
  return JSON.stringify({
    format: snap.format,
    version: snap.version,
    bytecodeVersion: snap.bytecodeVersion,
    bytecodeHash: snap.bytecodeHash,
    reason: snap.reason,
    sourceHost: snap.sourceHost ?? null,
    targetHost: snap.targetHost ?? null,
    frames: (snap.frames || []).map(f => ({
      kind: f.kind,
      name: f.name,
      ip: f.ip,
      chunkId: f.chunkId ?? null,
    })),
  });
}

export function signSnapshot(snapshot, hmacSecret, { keyId = 'default' } = {}) {
  if (!hmacSecret) throw new KynError('E_CUSTODY_INVALID', 'signSnapshot requires an hmacSecret.');
  const snap = snapshot instanceof Snapshot ? snapshot : Snapshot.deserialize(snapshot);
  const sig = crypto.createHmac('sha256', String(hmacSecret)).update(custodyPayload(snap), 'utf8').digest('hex');
  snap.custody = {
    alg: 'hmac-sha256',
    keyId: String(keyId),
    sourceHost: snap.sourceHost ?? null,
    sig,
  };
  return snap;
}

export function isValidResumeInstructionPointer(chunk, ip) {
  if (!chunk || !Array.isArray(chunk.instructions)) return false;
  if (!Number.isInteger(ip) || ip < 1 || ip > chunk.instructions.length) return false;
  const prev = chunk.instructions[ip - 1];
  return Boolean(
    prev && (
      prev.op === 'CALL' ||
      prev.op === 'COMPARE' ||
      prev.op === 'FOR_NEXT' ||
      (prev.op === 'BINARY' && prev.arg === '|>') ||
      prev.op === 'CALL_METHOD' ||
      prev.op === 'CALL_KW'
    )
  );
}

export function verifySnapshotCustody(snapshot, {
  hmacSecret = null,
  chunk = null,
  expectedTargetHost = null,
  allowClientEntry = false,
} = {}) {
  const snap = snapshot instanceof Snapshot ? snapshot : Snapshot.deserialize(snapshot);
  if (snap.format !== 'ksnap') {
    throw new KynError('E_CUSTODY_INVALID', 'Invalid snapshot format.');
  }
  if (expectedTargetHost && ((snap.targetHost && snap.targetHost !== expectedTargetHost) || (snap.reason === 'switch_host' && !snap.targetHost))) {
    throw new KynError('E_CUSTODY_INVALID', `Snapshot targetHost '${snap.targetHost}' does not match '${expectedTargetHost}'.`);
  }
  if (chunk) {
    const expectedHash = computeBytecodeHash(chunk);
    if (expectedHash !== snap.bytecodeHash) {
      throw new KynError('E_SNAPSHOT_MISMATCH', `Bytecode hash mismatch: expected ${expectedHash}, got ${snap.bytecodeHash}.`);
    }
    const idToChunk = indexChunkTree(chunk).idToChunk;
    const frameChunks = snap.chunks || (Array.isArray(snap.extraChunks) ? [...idToChunk, ...snap.extraChunks] : idToChunk);
    const isPreempt = snap.reason === 'preempt';
    const frames = snap.frames || [];
    for (let idx = 0; idx < frames.length; idx++) {
      const frame = frames[idx];
      const isTop = idx === frames.length - 1;
      const frameChunk = Number.isInteger(frame.chunkId) && frameChunks[frame.chunkId]
        ? frameChunks[frame.chunkId]
        : (frame.kind === 'module' ? chunk : null);
      if (frameChunk) {
        if (!Number.isInteger(frame.ip) || frame.ip < 0 || frame.ip > frameChunk.instructions.length) {
          throw new KynError('E_CUSTODY_INVALID', `Out-of-bounds instruction pointer ip=${frame.ip} in frame '${frame.name}'.`);
        }
        if (isTop && !isPreempt && !isValidResumeInstructionPointer(frameChunk, frame.ip)) {
          throw new KynError('E_CUSTODY_INVALID', `Invalid resume instruction pointer ip=${frame.ip} in frame '${frame.name}'.`);
        }
      }
    }
  }

  let tainted = false;
  if (snap.custody && snap.custody.sig) {
    if (!hmacSecret) {
      throw new KynError('E_CUSTODY_INVALID', 'hmacSecret is required to verify signed snapshot.');
    }
    const expectedSig = crypto.createHmac('sha256', String(hmacSecret)).update(custodyPayload(snap), 'utf8').digest('hex');
    const a = Buffer.from(String(snap.custody.sig), 'utf8');
    const b = Buffer.from(expectedSig, 'utf8');
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
      throw new KynError('E_CUSTODY_INVALID', 'Snapshot custody HMAC signature mismatch.');
    }
  } else if (allowClientEntry) {
    tainted = true;
  } else {
    throw new KynError('E_CUSTODY_INVALID', 'Unsigned snapshot rejected (missing custody signature).');
  }

  return { ok: true, tainted, sourceHost: snap.sourceHost ?? null, targetHost: snap.targetHost ?? null };
}
