import http from 'node:http';
import { compile, Snapshot, createRuntime, computeBytecodeHash, HostResourceRegistry } from './index.mjs';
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
  } = {}) {
    this.hostId = hostId;
    this.hmacSecret = hmacSecret;
    this.sealedKey = sealedKey;
    this.builtins = builtins;
    this.hostRegistry = new HostResourceRegistry();
    this.chunkCache = new Map();
    this.allowClientEntry = allowClientEntry;
    this.walStore = walDir ? new FileSnapshotStore(walDir) : null;
  }

  registerSource(source, filename = '<liquid>') {
    const chunk = compile(source, filename);
    const hash = computeBytecodeHash(chunk);
    this.chunkCache.set(hash, chunk);
    return { chunk, hash };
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

export function createMigrateServer(node, { port = 0, host = '127.0.0.1' } = {}) {
  const server = http.createServer((req, res) => {
    const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
    if (req.method === 'GET' && url.pathname === '/kyn/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, hostId: node.hostId, cachedChunks: node.chunkCache.size }));
      return;
    }
    if (req.method === 'POST' && url.pathname === '/kyn/migrate') {
      const chunks = [];
      req.on('data', c => chunks.push(c));
      req.on('end', () => {
        try {
          const payload = JSON.parse(Buffer.concat(chunks).toString('utf8'));
          const result = node.handleMigrate(payload);
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify(result));
        } catch (err) {
          res.writeHead(err?.code?.startsWith('E_') ? 400 : 500, { 'Content-Type': 'application/json' });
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
