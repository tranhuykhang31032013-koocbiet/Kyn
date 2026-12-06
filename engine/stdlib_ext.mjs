import { execFileSync } from 'node:child_process';
import http from 'node:http';
import { KynTuple, KynClass, KynInstance, KynIterator, floatValue, iterate, dictSet, findKey, repr, strValue } from './values.mjs';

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
    let timeoutMs = vm?.policy?.net?.timeoutMs ?? 5000;
    const remWall = vm && typeof vm.remainingWallTimeMs === 'function' ? vm.remainingWallTimeMs() : null;
    if (remWall !== null) {
      if (remWall <= 0) vm._checkWallTime();
      timeoutMs = Math.min(timeoutMs, Math.max(1, Math.ceil(remWall)));
    }
    let maxBytes = Number.isSafeInteger(vm?.policy?.net?.maxResponseBytes) && vm.policy.net.maxResponseBytes > 0
      ? vm.policy.net.maxResponseBytes
      : 4 * 1024 * 1024;
    if (Number.isSafeInteger(vm?.maxMemoryBytes) && vm.maxMemoryBytes > 0 && vm.maxMemoryBytes < maxBytes) {
      maxBytes = vm.maxMemoryBytes;
    }
    const allowPrivate = Boolean(vm?.policy?.net?.allowPrivate);
    const script = [
      'const http = require("node:http"), https = require("node:https"), dns = require("node:dns");',
      'const u = new URL(process.argv[1]);',
      'if (u.protocol !== "http:" && u.protocol !== "https:") { process.stderr.write("Unsupported protocol"); process.exit(1); }',
      'const allowPrivate = process.argv[3] === "1";',
      'const maxBytes = Number(process.argv[4]);',
      'function isPriv4(a, b) { return a === 0 || a === 10 || a === 127 || (a === 100 && b >= 64 && b <= 127) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 169 && b === 254); }',
      'function isPriv(ip) {',
      '  const s = String(ip).replace(/^\\[|\\]$/g, "").split("%")[0].replace(/\\.+$/, "").toLowerCase();',
      '  if (!s || s === "::1" || s === "::" || /^(?:0{1,4}:){7}0{0,3}[01]$/.test(s) || /^(fc|fd)[0-9a-f]{2}:/.test(s) || /^fe[89ab][0-9a-f]:/.test(s) || /^ff[0-9a-f]{2}:/.test(s)) return true;',
      '  const mh = /^(?:::ffff:|(?:0{1,4}:){5}ffff:|::|(?:0{1,4}:){6})([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(s);',
      '  if (mh) { const hi = parseInt(mh[1], 16); return isPriv4((hi >> 8) & 0xff, hi & 0xff); }',
      '  const m4 = /^(\\d+)\\.(\\d+)\\.\\d+\\.\\d+$/.exec(s.replace(/^(?:::ffff:|(?:0{1,4}:){5}ffff:|::|(?:0{1,4}:){6})/, ""));',
      '  if (!m4) return false;',
      '  return isPriv4(Number(m4[1]), Number(m4[2]));',
      '}',
      'const lookup = allowPrivate ? undefined : (host, opts, cb) => {',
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
      const raw = execFileSync(process.execPath, ['-e', script, url, String(timeoutMs), allowPrivate ? '1' : '0', String(maxBytes)], {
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
  webMod.set('fetch', native('web.fetch', (args, kw, vm) => { if (args.length < 1) fail('TypeError', 'web.fetch() requires a URL argument.'); return httpFetchSync(text(args[0]), kw, vm); }));
  webMod.set('get', native('web.get', (args, kw, vm) => { if (args.length < 1) fail('TypeError', 'web.get() requires a URL argument.'); return httpFetchSync(text(args[0]), kw, vm).get('body'); }));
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
  const iterList = (arr, vm) => {
    let idx = 0;
    return new KynIterator(() => (idx < arr.length ? { done: false, value: arr[idx++] } : { done: true }), vm);
  };
  const collectionsMod = markModule(new Map());
  const counterData = new WeakMap();
  const CounterClass = new KynClass('Counter', new Map([
    ['__getitem__', native('Counter.__getitem__', ([self, key], _k, vm) => {
      const m = counterData.get(self);
      const found = findKey(m, key, vm);
      return found.found ? m.get(found.key) : 0n;
    })],
    ['__setitem__', native('Counter.__setitem__', ([self, key, val], _k, vm) => {
      const m = counterData.get(self);
      dictSet(m, key, typeof val === 'bigint' ? val : BigInt(Number(val)), vm);
      return null;
    })],
    ['__contains__', native('Counter.__contains__', ([self, key], _k, vm) => {
      const m = counterData.get(self);
      return findKey(m, key, vm).found;
    })],
    ['__len__', native('Counter.__len__', ([self]) => BigInt(counterData.get(self).size))],
    ['__iter__', native('Counter.__iter__', ([self], _k, vm) => iterList([...counterData.get(self).keys()], vm))],
    ['__repr__', native('Counter.__repr__', ([self], _k, vm) => {
      const entries = [...counterData.get(self).entries()].map(([k, v]) => `${repr(k, vm)}: ${repr(v, vm)}`);
      return `Counter({${entries.join(', ')}})`;
    })],
    ['keys', native('Counter.keys', ([self]) => [...counterData.get(self).keys()])],
    ['values', native('Counter.values', ([self]) => [...counterData.get(self).values()])],
    ['items', native('Counter.items', ([self]) => [...counterData.get(self).entries()].map(([k, v]) => new KynTuple([k, v])))],
    ['get', native('Counter.get', ([self, key, defVal = 0n], _k, vm) => {
      const m = counterData.get(self);
      const found = findKey(m, key, vm);
      return found.found ? m.get(found.key) : defVal;
    })],
    ['most_common', native('Counter.most_common', ([self, ...rest]) => {
      const entries = [...counterData.get(self).entries()]
        .sort((a, b) => (b[1] > a[1] ? 1 : b[1] < a[1] ? -1 : 0))
        .map(([k, v]) => new KynTuple([k, v]));
      return rest.length && rest[0] !== null ? entries.slice(0, Number(rest[0])) : entries;
    })],
    ['elements', native('Counter.elements', ([self]) => {
      const out = [];
      for (const [k, v] of counterData.get(self).entries()) {
        for (let i = 0n; i < v; i++) out.push(k);
      }
      return out;
    })],
    ['update', native('Counter.update', ([self, src], _k, vm) => {
      const m = counterData.get(self);
      if (src instanceof Map) {
        for (const [k, v] of src.entries()) {
          const found = findKey(m, k, vm);
          const prev = found.found ? m.get(found.key) : 0n;
          dictSet(m, k, prev + (typeof v === 'bigint' ? v : BigInt(Number(v))), vm);
        }
      } else {
        for (const item of iterate(src, vm)) {
          const found = findKey(m, item, vm);
          const prev = found.found ? m.get(found.key) : 0n;
          dictSet(m, item, prev + 1n, vm);
        }
      }
      return null;
    })],
  ]));
  collectionsMod.set('Counter', native('collections.Counter', (args, _kw, vm) => {
    const inst = new KynInstance(CounterClass);
    const m = new Map();
    counterData.set(inst, m);
    if (args.length) {
      const srcVal = args[0];
      if (srcVal instanceof Map) {
        for (const [k, v] of srcVal.entries()) dictSet(m, k, typeof v === 'bigint' ? v : BigInt(Number(v)), vm);
      } else {
        for (const item of iterate(srcVal, vm)) {
          const found = findKey(m, item, vm);
          dictSet(m, item, (found.found ? m.get(found.key) : 0n) + 1n, vm);
        }
      }
    }
    return inst;
  }));

  const ddData = new WeakMap();
  const DefaultDictClass = new KynClass('defaultdict', new Map([
    ['__getitem__', native('defaultdict.__getitem__', ([self, key], _k, vm) => {
      const { map, factory } = ddData.get(self);
      const found = findKey(map, key, vm);
      if (found.found) return map.get(found.key);
      if (factory) {
        const val = vm.call(factory, []);
        dictSet(map, key, val, vm);
        return val;
      }
      fail('KeyError', strValue(key, vm));
    })],
    ['__setitem__', native('defaultdict.__setitem__', ([self, key, val], _k, vm) => {
      dictSet(ddData.get(self).map, key, val, vm);
      return null;
    })],
    ['__contains__', native('defaultdict.__contains__', ([self, key], _k, vm) => findKey(ddData.get(self).map, key, vm).found)],
    ['__len__', native('defaultdict.__len__', ([self]) => BigInt(ddData.get(self).map.size))],
    ['__iter__', native('defaultdict.__iter__', ([self], _k, vm) => iterList([...ddData.get(self).map.keys()], vm))],
    ['__repr__', native('defaultdict.__repr__', ([self], _k, vm) => {
      const { map, factory } = ddData.get(self);
      const entries = [...map.entries()].map(([k, v]) => `${repr(k, vm)}: ${repr(v, vm)}`);
      return `defaultdict(${factory ? repr(factory, vm) : 'None'}, {${entries.join(', ')}})`;
    })],
    ['get', native('defaultdict.get', ([self, key, defVal = null], _k, vm) => {
      const { map } = ddData.get(self);
      const found = findKey(map, key, vm);
      return found.found ? map.get(found.key) : defVal;
    })],
    ['keys', native('defaultdict.keys', ([self]) => [...ddData.get(self).map.keys()])],
    ['values', native('defaultdict.values', ([self]) => [...ddData.get(self).map.values()])],
    ['items', native('defaultdict.items', ([self]) => [...ddData.get(self).map.entries()].map(([k, v]) => new KynTuple([k, v])))],
    ['setdefault_get', native('defaultdict.setdefault_get', ([self, key], _k, vm) => {
      const { map, factory } = ddData.get(self);
      const found = findKey(map, key, vm);
      if (found.found) return map.get(found.key);
      if (factory) {
        const v = vm.call(factory, []);
        dictSet(map, key, v, vm);
        return v;
      }
      return null;
    })],
  ]));
  collectionsMod.set('defaultdict', native('collections.defaultdict', (args) => {
    const inst = new KynInstance(DefaultDictClass);
    ddData.set(inst, { map: new Map(), factory: args.length ? args[0] : null });
    return inst;
  }));

  const dequeData = new WeakMap();
  const DequeClass = new KynClass('deque', new Map([
    ['append', native('deque.append', ([self, x]) => { dequeData.get(self).push(x); return null; })],
    ['appendleft', native('deque.appendleft', ([self, x]) => { dequeData.get(self).unshift(x); return null; })],
    ['pop', native('deque.pop', ([self]) => {
      const arr = dequeData.get(self);
      if (!arr.length) fail('IndexError', 'pop from an empty deque');
      return arr.pop();
    })],
    ['popleft', native('deque.popleft', ([self]) => {
      const arr = dequeData.get(self);
      if (!arr.length) fail('IndexError', 'pop from an empty deque');
      return arr.shift();
    })],
    ['extend', native('deque.extend', ([self, src], _k, vm) => {
      const arr = dequeData.get(self);
      for (const x of iterate(src, vm)) arr.push(x);
      return null;
    })],
    ['clear', native('deque.clear', ([self]) => { dequeData.get(self).length = 0; return null; })],
    ['rotate', native('deque.rotate', ([self, n = 1n]) => {
      const arr = dequeData.get(self);
      if (!arr.length) return null;
      const k = ((Number(n) % arr.length) + arr.length) % arr.length;
      if (k > 0) {
        const tail = arr.splice(arr.length - k, k);
        arr.unshift(...tail);
      }
      return null;
    })],
    ['to_list', native('deque.to_list', ([self]) => [...dequeData.get(self)])],
    ['__len__', native('deque.__len__', ([self]) => BigInt(dequeData.get(self).length))],
    ['__iter__', native('deque.__iter__', ([self], _k, vm) => iterList([...dequeData.get(self)], vm))],
    ['__getitem__', native('deque.__getitem__', ([self, idx]) => {
      const arr = dequeData.get(self);
      let i = Number(idx);
      if (i < 0) i += arr.length;
      if (i < 0 || i >= arr.length) fail('IndexError', 'deque index out of range');
      return arr[i];
    })],
    ['__repr__', native('deque.__repr__', ([self], _k, vm) => `deque([${dequeData.get(self).map(x => repr(x, vm)).join(', ')}])`)],
  ]));
  collectionsMod.set('deque', native('collections.deque', (args, _kw, vm) => {
    const inst = new KynInstance(DequeClass);
    dequeData.set(inst, args.length ? [...iterate(args[0], vm)] : []);
    return inst;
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
    ['web', webMod],
    ['asyncio', asyncioMod],
  ]);
}
