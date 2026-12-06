import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import crypto from 'node:crypto';
import { compile, Snapshot, createRuntime, computeBytecodeHash, HostResourceRegistry, KynError } from './index.mjs';
import { signSnapshot, verifySnapshotCustody, DEFAULT_DEV_SEAL_KEY } from './migrate.mjs';
import { FileSnapshotStore } from './agent.mjs';

export class LiquidHostNode {
  constructor({
    hostId = 'cloud:python',
    hmacSecret = null,
    sealedKey = DEFAULT_DEV_SEAL_KEY,
    builtins = {},
    walDir = null,
    allowClientEntry = true,
    sandbox = true,
    policy = null,
    maxSteps = 100_000,
    maxMemoryBytes = 64 * 1024 * 1024,
    maxWallTimeMs = 5_000,
    authToken = null,
    preventReplay = true,
  } = {}) {
    this.hostId = hostId;
    this.hmacSecret = hmacSecret;
    this.sealedKey = sealedKey;
    this.builtins = builtins;
    this.hostRegistry = new HostResourceRegistry();
    this.chunkCache = new Map();
    this.allowClientEntry = allowClientEntry;
    this.sandbox = sandbox;
    this.policy = policy;
    this.maxSteps = maxSteps;
    this.maxMemoryBytes = maxMemoryBytes;
    this.maxWallTimeMs = maxWallTimeMs;
    this.authToken = authToken;
    this.preventReplay = preventReplay;
    this.consumedSnapshots = new Set();
    this.walDir = walDir;
    this.walStore = walDir ? new FileSnapshotStore(walDir) : null;
    this._replayPath = walDir ? path.join(walDir, 'consumed_snapshots.json') : null;
    if (this._replayPath && fs.existsSync(this._replayPath)) {
      try {
        const saved = JSON.parse(fs.readFileSync(this._replayPath, 'utf8'));
        if (Array.isArray(saved)) for (const t of saved) this.consumedSnapshots.add(t);
      } catch {}
    }
  }

  registerSource(source, filename = '<liquid>') {
    const chunk = compile(source, filename);
    const hash = computeBytecodeHash(chunk);
    this.chunkCache.set(hash, chunk);
    return { chunk, hash };
  }

  _recordSnapshotOnce(snap) {
    if (!this.preventReplay) return;
    const sig = snap?.custody?.sig || snap?.hmac || '';
    const token = crypto.createHash('sha256')
      .update(`${sig}|${snap.bytecodeHash || ''}|${snap.reason || ''}|${JSON.stringify(snap.frames || [])}`)
      .digest('hex');
    if (this.consumedSnapshots.has(token)) {
      throw new KynError('E_SNAPSHOT_REPLAY', 'Snapshot has already been consumed on this host');
    }
    if (this.consumedSnapshots.size >= 10_000) {
      const oldest = this.consumedSnapshots.values().next().value;
      this.consumedSnapshots.delete(oldest);
    }
    this.consumedSnapshots.add(token);
    if (this._replayPath) {
      try {
        fs.mkdirSync(path.dirname(this._replayPath), { recursive: true });
        fs.writeFileSync(this._replayPath, JSON.stringify(Array.from(this.consumedSnapshots)), 'utf8');
      } catch {}
    }
  }

  handleMigrate({ snapshot, chunkSource = null, chunk = null, resumeValue = null, runId = null } = {}) {
    const t0 = Date.now();
    const snap = snapshot instanceof Snapshot ? snapshot : Snapshot.deserialize(snapshot);
    let resolvedChunk = chunk || this.chunkCache.get(snap.bytecodeHash) || null;
    if (!resolvedChunk && typeof chunkSource === 'string') {
      const reg = this.registerSource(chunkSource);
      resolvedChunk = reg.chunk;
    }

    const verification = verifySnapshotCustody(snap, {
      hmacSecret: this.hmacSecret,
      chunk: resolvedChunk,
      expectedTargetHost: this.hostId,
      allowClientEntry: this.allowClientEntry,
    });

    this._recordSnapshotOnce(snap);

    if (this.walStore && runId) {
      this.walStore.save(runId, {
        runId,
        status: 'migrating',
        hostId: this.hostId,
        snapshotJson: Snapshot.serialize(snap),
        updatedAt: new Date().toISOString(),
      });
    }

    const out = [];
    const rt = createRuntime({
      hostId: this.hostId,
      hostRegistry: this.hostRegistry,
      sealedKey: this.sealedKey,
      builtins: this.builtins,
      sandbox: this.sandbox,
      policy: this.policy,
      maxSteps: this.maxSteps,
      maxMemoryBytes: this.maxMemoryBytes,
      maxWallTimeMs: this.maxWallTimeMs,
      stdout: (s) => out.push(s),
    });

    const res = rt.vm.resume(snap, resumeValue, {
      chunk: resolvedChunk,
      hostId: this.hostId,
      hostRegistry: this.hostRegistry,
      sealedKey: this.sealedKey,
    });

    let outSnap = null;
    let snapBytes = 0;
    if (res.status === 'suspended' && res.snapshot) {
      outSnap = this.hmacSecret ? signSnapshot(res.snapshot, this.hmacSecret) : res.snapshot;
      const serialized = Snapshot.serialize(outSnap);
      snapBytes = Buffer.byteLength(serialized, 'utf8');
      if (this.walStore && runId) {
        this.walStore.save(runId, {
          runId,
          status: 'suspended',
          hostId: this.hostId,
          snapshotJson: serialized,
          updatedAt: new Date().toISOString(),
        });
      }
      outSnap = JSON.parse(serialized);
    } else if (this.walStore && runId) {
      this.walStore.save(runId, {
        runId,
        status: 'completed',
        hostId: this.hostId,
        updatedAt: new Date().toISOString(),
      });
    }

    return {
      ok: true,
      hostId: this.hostId,
      tainted: verification.tainted,
      status: res.status,
      reason: res.reason ?? null,
      targetHost: res.targetHost ?? null,
      output: out.join(''),
      snapshot: outSnap,
      snapBytes,
      elapsedMs: Date.now() - t0,
    };
  }
}

export function createMigrateServer(node, { port = 0, host = '127.0.0.1', maxBodyBytes = 1024 * 1024 } = {}) {
  const server = http.createServer((req, res) => {
    let url;
    try {
      url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
    } catch {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: false, code: 'E_BAD_REQUEST', error: 'Invalid request URL or Host header' }));
      return;
    }
    if (req.method === 'GET' && url.pathname === '/kyn/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, hostId: node.hostId, cachedChunks: node.chunkCache.size }));
      return;
    }
    if (req.method === 'POST' && url.pathname === '/kyn/migrate') {
      if (node.authToken) {
        const auth = String(req.headers.authorization || '');
        const expected = `Bearer ${node.authToken}`;
        const h1 = crypto.createHash('sha256').update(auth, 'utf8').digest();
        const h2 = crypto.createHash('sha256').update(expected, 'utf8').digest();
        if (!crypto.timingSafeEqual(h1, h2)) {
          res.writeHead(401, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: false, code: 'E_UNAUTHORIZED', error: 'Unauthorized' }));
          return;
        }
      }
      const chunks = [];
      let totalBytes = 0;
      let tooLarge = false;
      req.on('data', c => {
        if (tooLarge) return;
        totalBytes += c.length;
        if (totalBytes > maxBodyBytes) {
          tooLarge = true;
          res.writeHead(413, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: false, code: 'E_PAYLOAD_TOO_LARGE', error: `Payload exceeds ${maxBodyBytes} bytes` }));
          req.destroy();
          return;
        }
        chunks.push(c);
      });
      req.on('end', () => {
        if (tooLarge) return;
        try {
          const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          const result = node.handleMigrate(payload);
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify(result));
        } catch (err) {
          const status = err?.code === 'E_SNAPSHOT_REPLAY' ? 409 : err?.code?.startsWith('E_') ? 400 : 500;
          res.writeHead(status, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: false, code: err?.code || 'Error', error: String(err?.message || err) }));
        }
      });
      return;
    }
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: false, error: 'Not found' }));
  });

  return {
    server,
    listen() {
      return new Promise((resolve) => {
        server.listen(port, host, () => {
          const addr = server.address();
          resolve({ host, port: typeof addr === 'object' && addr ? addr.port : port });
        });
      });
    },
    close() {
      return new Promise((resolve) => server.close(() => resolve()));
    },
  };
}
