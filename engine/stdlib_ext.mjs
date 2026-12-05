import http from 'node:http';
import { execFileSync } from 'node:child_process';
import { KynTuple, floatValue, iterate } from './values.mjs';

export function createExtendedStdlib({
  fail,
  native,
  number,
  text,
  truthy,
  markModule,
}) {
  const ensureNotSandbox = (vm, feature) => {
    if (vm?.sandbox) {
      fail('PermissionError', `${feature} bị vô hiệu hóa trong chế độ --sandbox.`);
    }
  };

  const toNumber = (value) => {
    if (typeof value === 'bigint') return Number(value);
    if (typeof value === 'number') return value;
    if (typeof value === 'boolean') return value ? 1 : 0;
    return number(value);
  };

  const toJsArray = (seq) => {
    if (Array.isArray(seq)) return seq;
    fail('TypeError', 'Yêu cầu danh sách (list).');
  };

  // ── 1. Module ml / học_máy / kyn.ml ───────────────────────────────────────
  const ml = markModule(new Map());

  const matrixMul = (aItems, bItems) => {
    const m = aItems.length;
    if (m === 0) return [];
    const k = toJsArray(aItems[0]).length;
    const n = toJsArray(bItems[0]).length;
    if (bItems.length !== k) {
      fail('ValueError', `Kích thước nhân ma trận không khớp: (${m}x${k}) @ (${bItems.length}x${n}).`);
    }
    const out = [];
    for (let i = 0; i < m; i++) {
      const aRow = toJsArray(aItems[i]);
      const row = [];
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let p = 0; p < k; p++) {
          sum += toNumber(aRow[p]) * toNumber(toJsArray(bItems[p])[j]);
        }
        row.push(sum);
      }
      out.push(row);
    }
    return out;
  };

  const makeTensor = (raw) => {
    const items = toJsArray(raw);
    const is2D = items.length > 0 && Array.isArray(items[0]);
    const data = is2D
      ? items.map((r) => toJsArray(r).map((v) => toNumber(v)))
      : items.map((v) => toNumber(v));
    const shape = is2D ? [BigInt(items.length), BigInt(toJsArray(items[0]).length)] : [BigInt(items.length)];

    const tensorObj = markModule(new Map());
    tensorObj.set('data', data);
    tensorObj.set('dữ_liệu', data);
    tensorObj.set('shape', shape);
    tensorObj.set('hình_dạng', shape);
    tensorObj.set(
      'sum',
      native('Tensor.sum', () => {
        let total = 0;
        if (is2D) {
          for (const row of data) for (const v of row) total += v;
        } else {
          for (const v of data) total += v;
        }
        return total;
      }),
    );
    tensorObj.set('tổng', tensorObj.get('sum'));
    tensorObj.set(
      'mean',
      native('Tensor.mean', () => {
        let total = 0;
        let count = 0;
        if (is2D) {
          for (const row of data) for (const v of row) { total += v; count++; }
        } else {
          for (const v of data) { total += v; count++; }
        }
        if (count === 0) fail('ValueError', 'Tensor rỗng không có trung bình.');
        return total / count;
      }),
    );
    tensorObj.set('trung_bình', tensorObj.get('mean'));
    tensorObj.set(
      'matmul',
      native('Tensor.matmul', (args) => {
        const other = args[0];
        const otherData = other instanceof Map ? other.get('data') : other;
        return makeTensor(matrixMul(data, toJsArray(otherData)));
      }),
    );
    tensorObj.set('nhân_ma_trận', tensorObj.get('matmul'));
    return tensorObj;
  };

  ml.set('tensor', native('ml.tensor', (args) => makeTensor(args[0])));
  ml.set('Tensor', ml.get('tensor'));
  ml.set('matmul', native('ml.matmul', (args) => matrixMul(toJsArray(args[0]), toJsArray(args[1]))));
  ml.set('nhân_ma_trận', ml.get('matmul'));
  ml.set('relu', native('ml.relu', (args) => toJsArray(args[0]).map((v) => Math.max(0, toNumber(v)))));
  ml.set('sigmoid', native('ml.sigmoid', (args) => toJsArray(args[0]).map((v) => 1 / (1 + Math.exp(-toNumber(v))))));
  ml.set(
    'softmax',
    native('ml.softmax', (args) => {
      const nums = toJsArray(args[0]).map(toNumber);
      if (nums.length === 0) fail('ValueError', 'softmax không nhận danh sách rỗng.');
      const maxVal = Math.max(...nums);
      const exps = nums.map((x) => Math.exp(x - maxVal));
      const sum = exps.reduce((a, b) => a + b, 0);
      return exps.map((e) => e / sum);
    }),
  );
  ml.set(
    'mse_loss',
    native('ml.mse_loss', (args) => {
      const pred = toJsArray(args[0]).map(toNumber);
      const target = toJsArray(args[1]).map(toNumber);
      if (pred.length !== target.length || pred.length === 0) {
        fail('ValueError', 'mse_loss cần 2 danh sách cùng độ dài > 0.');
      }
      let err = 0;
      for (let i = 0; i < pred.length; i++) err += (pred[i] - target[i]) ** 2;
      return err / pred.length;
    }),
  );

  ml.set('zeros', native('ml.zeros', (args) => {
    const shape = args[0];
    if (Array.isArray(shape)) {
      const r = Number(toNumber(shape[0]));
      const c = Number(toNumber(shape[1] ?? 0));
      return Array.from({ length: r }, () => Array(c).fill(0));
    }
    return Array(Number(toNumber(shape))).fill(0);
  }));
  ml.set('ones', native('ml.ones', (args) => {
    const shape = args[0];
    if (Array.isArray(shape)) {
      const r = Number(toNumber(shape[0]));
      const c = Number(toNumber(shape[1] ?? 0));
      return Array.from({ length: r }, () => Array(c).fill(1));
    }
    return Array(Number(toNumber(shape))).fill(1);
  }));
  ml.set('transpose', native('ml.transpose', (args) => {
    const mat = toJsArray(args[0]);
    if (!mat.length) return [];
    const rows = mat.length;
    const cols = toJsArray(mat[0]).length;
    const out = [];
    for (let j = 0; j < cols; j++) {
      const row = [];
      for (let i = 0; i < rows; i++) row.push(toNumber(toJsArray(mat[i])[j]));
      out.push(row);
    }
    return out;
  }));
  ml.set('chuyển_vị', ml.get('transpose'));
  ml.set('dot', native('ml.dot', (args) => {
    const a = toJsArray(args[0]).map(toNumber);
    const b = toJsArray(args[1]).map(toNumber);
    if (a.length !== b.length) fail('ValueError', 'dot yêu cầu 2 vector cùng độ dài.');
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
    return sum;
  }));

  // ── 2. Module dataframe / khung_dữ_liệu ────────────────────────────────────
  const dfMod = markModule(new Map());

  const createDataFrame = (colDict) => {
    if (!(colDict instanceof Map)) fail('TypeError', 'KhungDữLiệu yêu cầu dict {cột: danh_sách}.');
    const cols = new Map();
    let rowCount = null;
    for (const [k, v] of colDict.entries()) {
      const name = text(k);
      const list = toJsArray(v);
      if (rowCount === null) rowCount = list.length;
      else if (list.length !== rowCount) fail('ValueError', 'Các cột của KhungDữLiệu phải cùng độ dài.');
      cols.set(name, [...list]);
    }
    const nRows = rowCount ?? 0;

    const df = markModule(new Map());
    df.set('số_hàng', BigInt(nRows));
    df.set('cột', [...cols.keys()]);
    df.set(
      'tổng',
      native('KhungDữLiệu.tổng', (args) => {
        const col = text(args[0]);
        if (!cols.has(col)) fail('KeyError', `Không tìm thấy cột '${col}'.`);
        let sum = 0;
        for (const v of cols.get(col)) sum += toNumber(v);
        return sum;
      }),
    );
    df.set(
      'trung_bình',
      native('KhungDữLiệu.trung_bình', (args) => {
        const col = text(args[0]);
        if (!cols.has(col)) fail('KeyError', `Không tìm thấy cột '${col}'.`);
        const arr = cols.get(col);
        if (arr.length === 0) fail('ValueError', 'Cột rỗng.');
        let sum = 0;
        for (const v of arr) sum += toNumber(v);
        return sum / arr.length;
      }),
    );
    df.set(
      'lọc',
      native('KhungDữLiệu.lọc', (args, _kw, vm) => {
        const col = text(args[0]);
        const pred = args[1];
        if (!cols.has(col)) fail('KeyError', `Không tìm thấy cột '${col}'.`);
        const keepIndices = [];
        const targetCol = cols.get(col);
        for (let i = 0; i < targetCol.length; i++) {
          if (truthy(vm.call(pred, [targetCol[i]]), vm)) keepIndices.push(i);
        }
        const filtered = new Map();
        for (const [cName, arr] of cols) filtered.set(cName, keepIndices.map((idx) => arr[idx]));
        return createDataFrame(filtered);
      }),
    );
    df.set(
      'thành_bản_ghi',
      native('KhungDữLiệu.thành_bản_ghi', () => {
        const records = [];
        for (let i = 0; i < nRows; i++) {
          const rec = new Map();
          for (const [cName, arr] of cols) rec.set(cName, arr[i]);
          records.push(rec);
        }
        return records;
      }),
    );
    df.set(
      'sắp_xếp',
      native('KhungDữLiệu.sắp_xếp', (args) => {
        const col = text(args[0]);
        const desc = Boolean(args[1]);
        if (!cols.has(col)) fail('KeyError', `Không tìm thấy cột '${col}'.`);
        const indices = Array.from({ length: nRows }, (_, i) => i);
        const colArr = cols.get(col);
        indices.sort((ia, ib) => {
          const a = colArr[ia];
          const b = colArr[ib];
          const cmp = a < b ? -1 : a > b ? 1 : 0;
          return desc ? -cmp : cmp;
        });
        const sorted = new Map();
        for (const [cName, arr] of cols) sorted.set(cName, indices.map((idx) => arr[idx]));
        return createDataFrame(sorted);
      }),
    );
    df.set(
      'nhóm_theo',
      native('KhungDữLiệu.nhóm_theo', (args) => {
        const groupCol = text(args[0]);
        const aggCol = text(args[1]);
        const op = args.length > 2 ? text(args[2]) : 'sum';
        if (!cols.has(groupCol) || !cols.has(aggCol)) fail('KeyError', 'Không tìm thấy cột nhóm hoặc cột tổng hợp.');
        const groups = new Map();
        const gArr = cols.get(groupCol);
        const vArr = cols.get(aggCol);
        for (let i = 0; i < nRows; i++) {
          const g = gArr[i];
          if (!groups.has(g)) groups.set(g, []);
          groups.get(g).push(toNumber(vArr[i]));
        }
        const outG = [];
        const outV = [];
        for (const [g, vals] of groups) {
          outG.push(g);
          if (op === 'count' || op === 'đếm') outV.push(BigInt(vals.length));
          else if (op === 'mean' || op === 'trung_bình') outV.push(vals.reduce((a, b) => a + b, 0) / vals.length);
          else outV.push(vals.reduce((a, b) => a + b, 0));
        }
        return createDataFrame(new Map([[groupCol, outG], [aggCol, outV]]));
      }),
    );
    df.set(
      'nối',
      native('KhungDữLiệu.nối', (args) => {
        const other = args[0];
        const onCol = text(args[1]);
        if (!(other instanceof Map) || !other.has('thành_bản_ghi')) fail('TypeError', 'nối yêu cầu một KhungDữLiệu khác.');
        if (!cols.has(onCol)) fail('KeyError', `Không tìm thấy cột '${onCol}'.`);
        const rightRows = other.get('thành_bản_ghi').callback([], new Map(), null);
        const rightCols = other.get('cột');
        const outCols = new Map();
        for (const c of cols.keys()) outCols.set(c, []);
        for (const c of rightCols) if (c !== onCol && !outCols.has(c)) outCols.set(c, []);
        for (let i = 0; i < nRows; i++) {
          const keyVal = cols.get(onCol)[i];
          for (const rRec of rightRows) {
            if (rRec.get(onCol) === keyVal) {
              for (const c of cols.keys()) outCols.get(c).push(cols.get(c)[i]);
              for (const c of rightCols) if (c !== onCol && !cols.has(c)) outCols.get(c).push(rRec.get(c));
            }
          }
        }
        return createDataFrame(outCols);
      }),
    );
    return df;
  };

  const dfCtor = native('KhungDữLiệu', (args) => createDataFrame(args[0]));
  dfMod.set('KhungDữLiệu', dfCtor);
  dfMod.set('DataFrame', dfCtor);
  dfMod.set('tạo_bảng', dfCtor);

  // ── 3. Module web / máy_chủ_web (node:http thật, khóa khi --sandbox) ──────
  const webMod = markModule(new Map());
  const createWebServer = (vm) => {
    ensureNotSandbox(vm, 'MáyChủWeb (web)');
    const routes = new Map();
    const srv = markModule(new Map());
    srv.set(
      'tuyến_đường',
      native('MáyChủWeb.tuyến_đường', (args) => {
        routes.set(text(args[0]), args[1]);
        return srv;
      }),
    );
    srv.set('route', srv.get('tuyến_đường'));
    srv.set(
      'lắng_nghe',
      native('MáyChủWeb.lắng_nghe', (args, _kw, callVm) => {
        ensureNotSandbox(callVm, 'MáyChủWeb.lắng_nghe');
        const port = args.length ? Number(toNumber(args[0])) : 0;
        const server = http.createServer((req, res) => {
          const handler = routes.get(req.url || '/');
          if (!handler) {
            res.writeHead(404, { 'Content-Type': 'application/json; charset=utf-8' });
            res.end(JSON.stringify({ error: 'Not Found' }));
            return;
          }
          try {
            const out = callVm.call(handler, [req.url || '/']);
            res.writeHead(200, { 'Content-Type': 'text/plain; charset=utf-8' });
            res.end(String(out ?? ''));
          } catch (err) {
            res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' });
            res.end(String(err?.message ?? err));
          }
        });
        server.listen(port, '127.0.0.1');
        const handle = markModule(new Map());
        handle.set('close', native('ServerHandle.close', () => { server.close(); return null; }));
        handle.set('đóng', handle.get('close'));
        return handle;
      }),
    );
    srv.set('listen', srv.get('lắng_nghe'));
    return srv;
  };
  const webCtor = native('MáyChủWeb', (_args, _kw, vm) => createWebServer(vm));
  const httpFetchSync = (url, _kw, vm) => {
    let parsedUrl;
    try {
      parsedUrl = new URL(String(url));
    } catch {
      fail('ValueError', `URL không hợp lệ: ${url}`);
    }
    if (parsedUrl.protocol !== 'http:' && parsedUrl.protocol !== 'https:') {
      fail('PermissionError', `PermissionError (--sandbox): Giao thức '${parsedUrl.protocol}' không được phép (chỉ hỗ trợ http: và https:).`);
    }
    if (vm?._policyChecker) {
      vm._policyChecker.checkNet(url, vm._netRequests || 0);
      vm._netRequests = (vm._netRequests || 0) + 1;
    } else {
      ensureNotSandbox(vm, 'web.fetch');
    }
    const timeoutMs = vm?.policy?.net?.timeoutMs ?? 5000;
    let maxBytes = Number.isSafeInteger(vm?.policy?.net?.maxResponseBytes) && vm.policy.net.maxResponseBytes > 0
      ? vm.policy.net.maxResponseBytes
      : 4 * 1024 * 1024;
    if (Number.isSafeInteger(vm?.maxMemoryBytes) && vm.maxMemoryBytes > 0 && vm.maxMemoryBytes < maxBytes) {
      maxBytes = vm.maxMemoryBytes;
    }
    const allowDomains = vm?.policy?.net?.allowDomains ?? [];
    const reqHost = parsedUrl.hostname.replace(/^\[|\]$/g, '').toLowerCase();
    const explicitHostAllowed = !vm?._policyChecker || allowDomains.some((pat) => pat !== '*' && !pat.startsWith('*.') && pat === reqHost);
    const script = [
      'const http = require("node:http"), https = require("node:https"), dns = require("node:dns");',
      'const u = new URL(process.argv[1]);',
      'if (u.protocol !== "http:" && u.protocol !== "https:") { process.stderr.write("Unsupported protocol"); process.exit(1); }',
      'const explicit = process.argv[3] === "1";',
      'const maxBytes = Number(process.argv[4]);',
      'function isPriv4(a, b) { return a === 0 || a === 10 || a === 127 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 169 && b === 254); }',
      'function isPriv(ip) {',
      '  const s = String(ip).replace(/^\[|\]$/g, "").split("%")[0].replace(/\.+$/, "").toLowerCase();',
      '  if (!s || s === "::1" || s === "::" || s === "0:0:0:0:0:0:0:1" || s === "0:0:0:0:0:0:0:0" || /^(fc|fd)[0-9a-f]{2}:/.test(s) || /^fe[89ab][0-9a-f]:/.test(s)) return true;',
      '  const mh = /^(?:::ffff:|0:0:0:0:0:ffff:)([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(s);',
      '  if (mh) { const hi = parseInt(mh[1], 16); return isPriv4((hi >> 8) & 0xff, hi & 0xff); }',
      '  const m4 = /^(\d+)\.(\d+)\.\d+\.\d+$/.exec(s.replace(/^(?:::ffff:|0:0:0:0:0:ffff:)/, ""));',
      '  if (!m4) return false;',
      '  return isPriv4(Number(m4[1]), Number(m4[2]));',
      '}',
      'const lookup = explicit ? undefined : (host, opts, cb) => {',
      '  dns.lookup(host, opts, (err, addr, fam) => {',
      '    if (err) return cb(err);',
      '    const addrs = Array.isArray(addr) ? addr.map(x => x.address) : [addr];',
      '    if (addrs.some(isPriv)) return cb(new Error("SSRF blocked: private/loopback IP"));',
      '    cb(null, addr, fam);',
      '  });',
      '};',
      'const client = u.protocol === "https:" ? https : http;',
      'const req = client.get(u, { timeout: Number(process.argv[2]), lookup }, (res) => {',
      '  const chunks = []; let totalBytes = 0; let aborted = false;',
      '  res.on("data", c => {',
      '    if (aborted) return;',
      '    totalBytes += c.length;',
      '    if (totalBytes > maxBytes) { aborted = true; req.destroy(new Error("Response size limit exceeded")); return; }',
      '    chunks.push(c);',
      '  });',
      '  res.on("end", () => { if (!aborted) process.stdout.write(JSON.stringify({ status: res.statusCode, body: Buffer.concat(chunks).toString("utf8") })); });',
      '});',
      'req.on("timeout", () => { req.destroy(new Error("Request timeout")); });',
      'req.on("error", (e) => { process.stderr.write(e.message); process.exit(1); });',
    ].join('\n');
    let parsed;
    try {
      const raw = execFileSync(process.execPath, ['-e', script, url, String(timeoutMs), explicitHostAllowed ? '1' : '0', String(maxBytes)], {
        encoding: 'utf8',
        timeout: timeoutMs + 500,
        maxBuffer: Math.max(1024 * 1024, maxBytes * 2 + 65536),
      });
      parsed = JSON.parse(raw);
    } catch (err) {
      fail('OSError', `Lỗi web.fetch: ${err?.message ?? err}`);
    }
    const body = parsed.body ?? '';
    if (vm && typeof vm.allocateMemory === 'function') vm.allocateMemory(Buffer.byteLength(body, 'utf8'));
    return new Map([['status', BigInt(parsed.status ?? 200)], ['body', body]]);
  };
  webMod.set('fetch', native('web.fetch', (args, kw, vm) => httpFetchSync(text(args[0]), kw, vm)));
  webMod.set('get', native('web.get', (args, kw, vm) => httpFetchSync(text(args[0]), kw, vm).get('body')));
  webMod.set('MáyChủWeb', webCtor);
  webMod.set('tạo_máy_chủ', webCtor);

  // ── 4. Module asyncio / bất_đồng_bộ ───────────────────────────────────────
  const asyncioMod = markModule(new Map());
  asyncioMod.set(
    'sleep',
    native('asyncio.sleep', (args) => {
      const value = args.length > 1 ? args[1] : null;
      return { __kynAwaitable: true, resolveSync: () => value };
    }),
  );
  asyncioMod.set('ngủ', asyncioMod.get('sleep'));
  asyncioMod.set(
    'gather',
    native('asyncio.gather', (args, _kw, vm) => {
      const results = args.map((item) => {
        if (item && typeof item.runSync === 'function') return item.runSync(vm);
        if (item && item.__kynAwaitable) return item.resolveSync();
        return item;
      });
      Object.defineProperty(results, '__kynAwaitable', { value: true, enumerable: false });
      Object.defineProperty(results, 'resolveSync', { value: () => results, enumerable: false });
      return results;
    }),
  );
  asyncioMod.set('thu_thập', asyncioMod.get('gather'));
  asyncioMod.set(
    'run',
    native('asyncio.run', (args, _kw, vm) => {
      const target = args[0];
      if (target && typeof target.runSync === 'function') return target.runSync(vm);
      if (target && target.__kynAwaitable) return target.resolveSync();
      return target;
    }),
  );
  asyncioMod.set('chạy', asyncioMod.get('run'));

  // ── 5. Module py_bridge (cầu nối CPython theo allowlist module) ─────────
  const DEFAULT_PY_BRIDGE_ALLOWLIST = new Set([
    'math', 'statistics', 'json', 'decimal', 'fractions', 'datetime', 're', 'zlib', 'hashlib',
  ]);
  const envAllow = (process.env.KYN_PY_BRIDGE_ALLOWLIST || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  for (const m of envAllow) DEFAULT_PY_BRIDGE_ALLOWLIST.add(m);

  const pyBridge = markModule(new Map());
  const callPython = (modName, fnName, callArgs, vm) => {
    if (!/^[a-zA-Z_][a-zA-Z0-9_.]*$/.test(modName) || !/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(fnName)) {
      fail('ValueError', 'Tên module hoặc hàm Python không hợp lệ.');
    }
    if (vm?._policyChecker) {
      vm._policyChecker.checkPyBridge(modName);
    } else {
      ensureNotSandbox(vm, 'py_bridge');
      const rootMod = modName.split('.')[0];
      if (!DEFAULT_PY_BRIDGE_ALLOWLIST.has(rootMod) && !DEFAULT_PY_BRIDGE_ALLOWLIST.has(modName)) {
        fail('PermissionError', `Module '${modName}' chưa nằm trong allowlist của py_bridge.`);
      }
    }
    const payload = JSON.stringify({
      mod: modName,
      fn: fnName,
      args: callArgs.map((v) => (typeof v === 'bigint' ? Number(v) : v)),
    });
    const script = [
      'import importlib, json, sys',
      'req = json.loads(sys.argv[1])',
      'm = importlib.import_module(req["mod"])',
      'res = getattr(m, req["fn"])(*req["args"])',
      'print(json.dumps(res))',
    ].join('\n');
    const out = execFileSync('python3', ['-c', script, payload], { encoding: 'utf8', timeout: 5000 }).trim();
    const parsed = JSON.parse(out);
    if (typeof parsed === 'number') return Number.isInteger(parsed) ? BigInt(parsed) : parsed;
    if (Array.isArray(parsed)) return parsed.map((x) => (typeof x === 'number' && Number.isInteger(x) ? BigInt(x) : x));
    return parsed;
  };
  pyBridge.set(
    'gọi_py',
    native('py_bridge.gọi_py', (args, _kw, vm) => callPython(text(args[0]), text(args[1]), args.slice(2), vm)),
  );
  pyBridge.set('call_py', pyBridge.get('gọi_py'));

  // ── 6. Module re (biểu thức chính quy) ────────────────────────────────────
  const reMod = markModule(new Map());
  const makeMatchObj = (m) => {
    if (!m) return null;
    const obj = markModule(new Map());
    obj.set('group', native('Match.group', (args) => {
      const idx = args.length ? Number(args[0]) : 0;
      return m[idx] ?? null;
    }));
    obj.set('groups', native('Match.groups', () => new KynTuple(m.slice(1).map((x) => x ?? null))));
    obj.set('start', native('Match.start', () => BigInt(m.index ?? 0)));
    obj.set('end', native('Match.end', () => BigInt((m.index ?? 0) + m[0].length)));
    obj.set('span', native('Match.span', () => new KynTuple([BigInt(m.index ?? 0), BigInt((m.index ?? 0) + m[0].length)])));
    return obj;
  };
  const validateSafeRegexPattern = (pattern) => {
    if (pattern.length > 2048) {
      fail('ValueError', 'Biểu thức regex quá dài trong sandbox (> 2048 ký tự).');
    }
    const stack = [];
    let inCharClass = false;
    let escaped = false;
    for (let i = 0; i < pattern.length; i++) {
      const ch = pattern[i];
      if (escaped) {
        escaped = false;
        continue;
      }
      if (ch === '\\') {
        escaped = true;
        continue;
      }
      if (inCharClass) {
        if (ch === ']') inCharClass = false;
        continue;
      }
      if (ch === '[') {
        inCharClass = true;
        continue;
      }
      if (ch === '(') {
        stack.push({ hasQuantifier: false });
        continue;
      }
      if (ch === ')') {
        const frame = stack.pop();
        const next = pattern[i + 1] ?? '';
        const followedByQuant = next === '+' || next === '*' || next === '{';
        if (frame && frame.hasQuantifier && followedByQuant) {
          fail('ValueError', 'Biểu thức regex chứa quantifier lồng nhau có nguy cơ ReDoS.');
        }
        if (followedByQuant && stack.length > 0) {
          for (const parent of stack) parent.hasQuantifier = true;
        }
        continue;
      }
      if (ch === '+' || ch === '*' || ch === '{') {
        for (const frame of stack) frame.hasQuantifier = true;
      }
    }
  };

  const isRiskyRegex = (pattern, subject) => {
    if (subject.length <= 16) return false;
    return /[+*]|\{\d+,|\||\\[1-9]/.test(pattern);
  };

  const _REGEX_WORKER_CODE = [
    "const fs = require('fs');",
    "const req = JSON.parse(fs.readFileSync(0, 'utf8'));",
    "const re = new RegExp(req.pattern, req.flags);",
    "let res = null;",
    "if (req.op === 'exec') {",
    "  const m = re.exec(req.subject);",
    "  res = m ? { match: Array.from(m), index: m.index } : null;",
    "} else if (req.op === 'findall') {",
    "  res = Array.from(req.subject.matchAll(re), (m) => Array.from(m));",
    "} else if (req.op === 'sub') {",
    "  res = req.subject.replace(re, req.repl);",
    "} else if (req.op === 'split') {",
    "  res = req.subject.split(re);",
    "}",
    "process.stdout.write(JSON.stringify(res));",
  ].join('\n');

  const execRegexGuarded = (op, rawPattern, compiledPattern, flags, subject, repl, vm) => {
    validateSafeRegexPattern(rawPattern);
    if (subject.length > 100000) {
      fail('ValueError', 'Chuỗi đầu vào regex vượt quá giới hạn 100000 ký tự.');
    }
    const remMs = vm && typeof vm.remainingWallTimeMs === 'function' ? vm.remainingWallTimeMs() : null;
    if (remMs !== null && remMs <= 0) {
      if (vm?._error) throw vm._error('E_WALL_TIME_LIMIT', 'Thực thi sandbox vượt quá giới hạn thời gian.');
      fail('TimeoutError', 'Thực thi sandbox vượt quá giới hạn thời gian.');
    }
    if (remMs !== null && isRiskyRegex(rawPattern, subject)) {
      try {
        const out = execFileSync(process.execPath, ['-e', _REGEX_WORKER_CODE], {
          input: JSON.stringify({ op, pattern: compiledPattern, flags, subject, repl }),
          timeout: Math.max(1, Math.ceil(remMs)),
          killSignal: 'SIGKILL',
          maxBuffer: 4 * 1024 * 1024,
          encoding: 'utf8',
        });
        return JSON.parse(out);
      } catch (err) {
        if (err && (err.code === 'ETIMEDOUT' || err.signal === 'SIGKILL' || err.killed)) {
          if (vm?._error) throw vm._error('E_WALL_TIME_LIMIT', 'Thực thi regex vượt quá giới hạn maxWallTimeMs.');
          fail('TimeoutError', 'Thực thi regex vượt quá giới hạn maxWallTimeMs.');
        }
        fail('ValueError', err?.message || 'Lỗi thực thi regex.');
      }
    }
    const pat = new RegExp(compiledPattern, flags);
    if (op === 'exec') {
      const m = pat.exec(subject);
      return m ? { match: Array.from(m), index: m.index } : null;
    }
    if (op === 'findall') {
      return Array.from(subject.matchAll(pat), (m) => Array.from(m));
    }
    if (op === 'sub') {
      return subject.replace(pat, repl);
    }
    if (op === 'split') {
      return subject.split(pat);
    }
    return null;
  };

  const makeMatchFromArray = (res) => {
    if (!res) return null;
    const arr = res.match;
    arr.index = res.index;
    return makeMatchObj(arr);
  };

  reMod.set('match', native('re.match', (args, _kw, vm) => {
    const raw = text(args[0]);
    const subj = text(args[1]);
    return makeMatchFromArray(execRegexGuarded('exec', raw, '^(?:' + raw + ')', 'u', subj, '', vm));
  }));
  reMod.set('search', native('re.search', (args, _kw, vm) => {
    const raw = text(args[0]);
    const subj = text(args[1]);
    return makeMatchFromArray(execRegexGuarded('exec', raw, raw, 'u', subj, '', vm));
  }));
  reMod.set('fullmatch', native('re.fullmatch', (args, _kw, vm) => {
    const raw = text(args[0]);
    const subj = text(args[1]);
    return makeMatchFromArray(execRegexGuarded('exec', raw, '^(?:' + raw + ')$', 'u', subj, '', vm));
  }));
  reMod.set('findall', native('re.findall', (args, _kw, vm) => {
    const raw = text(args[0]);
    const subj = text(args[1]);
    const matches = execRegexGuarded('findall', raw, raw, 'gu', subj, '', vm);
    const out = [];
    for (const m of matches) {
      if (m.length > 2) out.push(new KynTuple(m.slice(1).map((x) => x ?? '')));
      else if (m.length === 2) out.push(m[1] ?? '');
      else out.push(m[0]);
    }
    return out;
  }));
  reMod.set('sub', native('re.sub', (args, _kw, vm) => {
    const raw = text(args[0]);
    const repl = text(args[1]);
    const subj = text(args[2]);
    return execRegexGuarded('sub', raw, raw, 'gu', subj, repl, vm);
  }));
  reMod.set('split', native('re.split', (args, _kw, vm) => {
    const raw = text(args[0]);
    const subj = text(args[1]);
    return execRegexGuarded('split', raw, raw, 'u', subj, '', vm);
  }));

  // ── 7. Module collections ─────────────────────────────────────────────────
  const collectionsMod = markModule(new Map());
  collectionsMod.set('Counter', native('collections.Counter', (args) => {
    const counts = markModule(new Map());
    if (args.length) {
      const srcVal = args[0];
      if (srcVal instanceof Map) {
        for (const [k, v] of srcVal.entries()) counts.set(k, typeof v === 'bigint' ? v : BigInt(Number(v)));
      } else {
        for (const item of iterate(srcVal)) counts.set(item, (counts.get(item) ?? 0n) + 1n);
      }
    }
    counts.set('most_common', native('Counter.most_common', (cargs) => {
      const entries = [...counts.entries()]
        .filter(([k]) => !['most_common', 'elements', 'update'].includes(k))
        .sort((a, b) => (b[1] > a[1] ? 1 : b[1] < a[1] ? -1 : 0))
        .map(([k, v]) => new KynTuple([k, v]));
      return cargs.length ? entries.slice(0, Number(cargs[0])) : entries;
    }));
    return counts;
  }));
  collectionsMod.set('defaultdict', native('collections.defaultdict', (args, _kw, vm) => {
    const factory = args.length ? args[0] : null;
    const m = new Map();
    m.set('setdefault_get', native('defaultdict.get', (gargs) => {
      const k = gargs[0];
      if (m.has(k)) return m.get(k);
      if (factory) { const v = vm.call(factory, []); m.set(k, v); return v; }
      return null;
    }));
    return m;
  }));
  collectionsMod.set('deque', native('collections.deque', (args) => {
    const arr = args.length ? [...iterate(args[0])] : [];
    const dq = markModule(new Map());
    dq.set('_items', arr);
    dq.set('append', native('deque.append', (a) => { arr.push(a[0]); return null; }));
    dq.set('appendleft', native('deque.appendleft', (a) => { arr.unshift(a[0]); return null; }));
    dq.set('pop', native('deque.pop', () => {
      if (!arr.length) fail('IndexError', 'pop from an empty deque');
      return arr.pop();
    }));
    dq.set('popleft', native('deque.popleft', () => {
      if (!arr.length) fail('IndexError', 'pop from an empty deque');
      return arr.shift();
    }));
    dq.set('extend', native('deque.extend', (a) => { for (const x of iterate(a[0])) arr.push(x); return null; }));
    dq.set('clear', native('deque.clear', () => { arr.length = 0; return null; }));
    dq.set('to_list', native('deque.to_list', () => [...arr]));
    return dq;
  }));

  // ── 8. Module random ──────────────────────────────────────────────────────
  const randomMod = markModule(new Map());
  let rngState = 0x12345678;
  const nextRand = () => {
    rngState |= 0;
    rngState = (rngState + 0x6d2b79f5) | 0;
    let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  randomMod.set('seed', native('random.seed', (args) => {
    rngState = args.length && args[0] !== null ? Number(BigInt.asIntN(32, BigInt(Math.trunc(Number(args[0]))))) : (Date.now() | 0);
    return null;
  }));
  randomMod.set('random', native('random.random', () => floatValue(nextRand())));
  randomMod.set('uniform', native('random.uniform', (args) => {
    const a = Number(args[0]), b = Number(args[1]);
    return floatValue(a + (b - a) * nextRand());
  }));
  randomMod.set('randint', native('random.randint', (args) => {
    const a = Number(args[0]), b = Number(args[1]);
    if (a > b) fail('ValueError', 'empty range for randint()');
    return BigInt(a + Math.floor(nextRand() * (b - a + 1)));
  }));
  randomMod.set('randrange', native('random.randrange', (args) => {
    let start = 0, stop = 0, step = 1;
    if (args.length === 1) stop = Number(args[0]);
    else if (args.length === 2) { start = Number(args[0]); stop = Number(args[1]); }
    else { start = Number(args[0]); stop = Number(args[1]); step = Number(args[2]); }
    const count = Math.ceil((stop - start) / step);
    if (count <= 0) fail('ValueError', 'empty range for randrange()');
    return BigInt(start + Math.floor(nextRand() * count) * step);
  }));
  randomMod.set('choice', native('random.choice', (args) => {
    const items = Array.isArray(args[0]) ? args[0] : [...iterate(args[0])];
    if (!items.length) fail('IndexError', 'Cannot choose from an empty sequence');
    return items[Math.floor(nextRand() * items.length)];
  }));
  randomMod.set('shuffle', native('random.shuffle', (args) => {
    const arr = args[0];
    if (!Array.isArray(arr)) fail('TypeError', 'shuffle requires a list');
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(nextRand() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return null;
  }));
  randomMod.set('sample', native('random.sample', (args) => {
    const pool = [...iterate(args[0])];
    const k = Number(args[1]);
    if (k < 0 || k > pool.length) fail('ValueError', 'Sample larger than population or is negative');
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(nextRand() * (pool.length - i));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    return pool.slice(0, k);
  }));

  // ── 9. Module datetime ────────────────────────────────────────────────────
  const datetimeMod = markModule(new Map());
  const makeDateObj = (y, m, d) => {
    const pad2 = (n) => String(n).padStart(2, '0');
    const obj = markModule(new Map());
    obj.set('year', BigInt(y));
    obj.set('month', BigInt(m));
    obj.set('day', BigInt(d));
    obj.set('isoformat', native('date.isoformat', () => `${String(y).padStart(4, '0')}-${pad2(m)}-${pad2(d)}`));
    return obj;
  };
  const dateType = new Map();
  dateType.set('today', native('date.today', () => {
    const now = new Date();
    return makeDateObj(now.getFullYear(), now.getMonth() + 1, now.getDate());
  }));
  const dateCtor = native('datetime.date', (args) => makeDateObj(Number(args[0]), Number(args[1]), Number(args[2])));
  datetimeMod.set('date', Object.assign(dateCtor, { today: dateType.get('today') }));
  // Provide date/datetime callable maps with static methods via KynClass-style attributes or Map
  const makeDatetimeObj = (y, m, d, hh = 0, mm = 0, ss = 0) => {
    const pad2 = (n) => String(n).padStart(2, '0');
    const obj = makeDateObj(y, m, d);
    obj.set('hour', BigInt(hh));
    obj.set('minute', BigInt(mm));
    obj.set('second', BigInt(ss));
    obj.set('isoformat', native('datetime.isoformat', () => `${String(y).padStart(4, '0')}-${pad2(m)}-${pad2(d)}T${pad2(hh)}:${pad2(mm)}:${pad2(ss)}`));
    return obj;
  };
  datetimeMod.set('date', native('datetime.date', (args) => makeDateObj(Number(args[0]), Number(args[1]), Number(args[2]))));
  datetimeMod.set('datetime', native('datetime.datetime', (args) => makeDatetimeObj(
    Number(args[0]), Number(args[1]), Number(args[2]),
    Number(args[3] ?? 0), Number(args[4] ?? 0), Number(args[5] ?? 0),
  )));
  datetimeMod.set('timedelta', native('datetime.timedelta', (args, kwargs) => {
    const days = Number(args[0] ?? kwargs.get('days') ?? 0);
    const secs = Number(args[1] ?? kwargs.get('seconds') ?? 0);
    const total = days * 86400 + secs;
    const obj = markModule(new Map());
    obj.set('days', BigInt(Math.floor(total / 86400)));
    obj.set('seconds', BigInt(((total % 86400) + 86400) % 86400));
    obj.set('total_seconds', native('timedelta.total_seconds', () => floatValue(total)));
    return obj;
  }));

  // ── 10. Module dataclasses ────────────────────────────────────────────────
  const dataclassesMod = markModule(new Map());
  dataclassesMod.set('dataclass', native('dataclasses.dataclass', (args) => args[0]));

  return new Map([
    ['re', reMod],
    ['collections', collectionsMod],
    ['random', randomMod],
    ['datetime', datetimeMod],
    ['dataclasses', dataclassesMod],
    ['ml', ml],
    ['học_máy', ml],
    ['kyn.ml', ml],
    ['dataframe', dfMod],
    ['khung_dữ_liệu', dfMod],
    ['web', webMod],
    ['máy_chủ_web', webMod],
    ['asyncio', asyncioMod],
    ['bất_đồng_bộ', asyncioMod],
    ['py_bridge', pyBridge],
  ]);
}
