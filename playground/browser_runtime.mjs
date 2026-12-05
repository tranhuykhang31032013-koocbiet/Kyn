import { lex } from '../engine/lexer.mjs';
import { instantiateWasm } from '../engine/wasm_emitter.mjs';
import { parse } from '../engine/parser.mjs';
import { compile, disassemble } from '../engine/compiler.mjs';
import { VirtualMachine } from '../engine/vm.mjs';
import { optimizeBytecode } from '../engine/optimizer.mjs';
import { formatDiagnostic, KynError } from '../engine/diagnostics.mjs';
import { VERSION, BYTECODE_VERSION } from '../engine/protocol.mjs';
import {
  Environment, NativeFunction, KynTuple, KynRange, KynException,
  KynExceptionType, KynIterator, KynNaN, truthy, repr, strValue,
  iterate, compare, typeName, lengthValue, dictSet, setAdd, markModule,
} from '../engine/values.mjs';

const native = (name, fn) => new NativeFunction(name, fn);
const fail = (type, message) => { throw new KynException(type, message); };

function count(args, min, max = min, kwargs = new Map()) {
  if (args.length < min || args.length > max) {
    fail('TypeError', `Cần ${min === max ? min : `${min}..${max}`} đối số; nhận ${args.length}.`);
  }
  if (kwargs.size) fail('TypeError', `Đối số có tên không được hỗ trợ: ${[...kwargs.keys()].join(', ')}.`);
}

function asNumber(value) {
  if (value instanceof KynNaN || ['bigint', 'number', 'boolean'].includes(typeof value)) {
    const num = Number(value);
    if (typeof value === 'bigint' && !Number.isFinite(num)) fail('OverflowError', 'Số nguyên quá lớn.');
    return num;
  }
  fail('TypeError', 'Giá trị phải là số.');
}

function asInteger(value) {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'boolean') return value ? 1n : 0n;
  fail('TypeError', 'Giá trị phải là số nguyên.');
}

function collect(value) {
  const out = [];
  for (const item of iterate(value)) {
    if (out.length >= 200_000) fail('RuntimeError', 'Vượt giới hạn phần tử trong trình duyệt.');
    out.push(item);
  }
  return out;
}

export function createBrowserBuiltins(stdoutFn = () => {}) {
  const printFn = native('print', (args, kwargs) => {
    const sep = kwargs.has('sep') ? strValue(kwargs.get('sep')) : ' ';
    const end = kwargs.has('end') ? strValue(kwargs.get('end')) : '\n';
    stdoutFn(args.map((a) => strValue(a)).join(sep) + end);
    return null;
  });

  const rangeFn = native('range', (args, kwargs) => {
    count(args, 1, 3, kwargs);
    const nums = args.map(asInteger);
    if (nums.length === 1) return new KynRange(0n, nums[0], 1n);
    if (nums.length === 2) return new KynRange(nums[0], nums[1], 1n);
    if (nums[2] === 0n) fail('ValueError', 'range() arg 3 must not be zero');
    return new KynRange(nums[0], nums[1], nums[2]);
  });

  const intFn = native('int', (args, kwargs) => {
    count(args, 0, 2, kwargs);
    if (!args.length) return 0n;
    const v = args[0];
    if (typeof v === 'bigint') return v;
    if (typeof v === 'boolean') return v ? 1n : 0n;
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) fail('OverflowError', 'Không thể chuyển NaN/Infinity sang int.');
      return BigInt(Math.trunc(v));
    }
    if (typeof v === 'string') {
      const base = args.length === 2 ? Number(asInteger(args[1])) : 10;
      const trimmed = v.trim();
      if (base === 10 && /^[+-]?[0-9]+$/u.test(trimmed)) return BigInt(trimmed);
      const parsed = Number.parseInt(trimmed, base);
      if (Number.isNaN(parsed)) fail('ValueError', `Chuỗi không hợp lệ cho int(): ${v}`);
      return BigInt(parsed);
    }
    fail('TypeError', 'Không thể chuyển sang int.');
  });

  const floatFn = native('float', (args, kwargs) => {
    count(args, 0, 1, kwargs);
    if (!args.length) return 0.0;
    const v = args[0];
    if (v instanceof KynNaN || typeof v === 'number') return v;
    if (typeof v === 'bigint' || typeof v === 'boolean') return Number(v);
    if (typeof v === 'string') {
      const s = v.trim().toLowerCase();
      if (s === 'nan' || s === '+nan' || s === '-nan') return new KynNaN();
      if (s === 'inf' || s === '+inf' || s === 'infinity') return Infinity;
      if (s === '-inf' || s === '-infinity') return -Infinity;
      const n = Number(s);
      if (!s || Number.isNaN(n)) fail('ValueError', `Không thể chuyển sang float(): ${v}`);
      return n;
    }
    fail('TypeError', 'Không thể chuyển sang float.');
  });

  const strFn = native('str', (args, kwargs) => { count(args, 0, 1, kwargs); return args.length ? strValue(args[0]) : ''; });
  const reprFn = native('repr', (args, kwargs) => { count(args, 1, 1, kwargs); return repr(args[0]); });
  const boolFn = native('bool', (args, kwargs) => { count(args, 0, 1, kwargs); return args.length ? truthy(args[0]) : false; });
  const lenFn = native('len', (args, kwargs) => { count(args, 1, 1, kwargs); return BigInt(lengthValue(args[0])); });
  const listFn = native('list', (args, kwargs) => { count(args, 0, 1, kwargs); return args.length ? collect(args[0]) : []; });
  const tupleFn = native('tuple', (args, kwargs) => { count(args, 0, 1, kwargs); return new KynTuple(args.length ? collect(args[0]) : []); });
  const setFn = native('set', (args, kwargs) => {
    count(args, 0, 1, kwargs);
    const s = new Set();
    if (args.length) for (const item of iterate(args[0])) setAdd(s, item);
    return s;
  });
  const dictFn = native('dict', (args, kwargs) => {
    count(args, 0, 1, kwargs);
    const m = new Map();
    if (args.length) {
      if (args[0] instanceof Map) for (const [k, v] of args[0]) dictSet(m, k, v);
      else for (const pair of iterate(args[0])) {
        const items = collect(pair);
        if (items.length !== 2) fail('ValueError', 'dict() cần cặp (key, value).');
        dictSet(m, items[0], items[1]);
      }
    }
    for (const [k, v] of kwargs) dictSet(m, k, v);
    return m;
  });

  const sumFn = native('sum', (args, kwargs) => {
    count(args, 1, 2, kwargs);
    let acc = args.length === 2 ? args[1] : 0n;
    for (const item of iterate(args[0])) {
      if (typeof acc === 'bigint' && typeof item === 'bigint') acc += item;
      else acc = Number(acc) + asNumber(item);
    }
    return acc;
  });
  const minFn = native('min', (args, kwargs) => {
    const items = args.length === 1 ? collect(args[0]) : args;
    if (!items.length) fail('ValueError', 'min() arg is an empty sequence');
    let best = items[0];
    for (let i = 1; i < items.length; i++) if (compare(items[i], best, '<')) best = items[i];
    return best;
  });
  const maxFn = native('max', (args, kwargs) => {
    const items = args.length === 1 ? collect(args[0]) : args;
    if (!items.length) fail('ValueError', 'max() arg is an empty sequence');
    let best = items[0];
    for (let i = 1; i < items.length; i++) if (compare(items[i], best, '>')) best = items[i];
    return best;
  });
  const absFn = native('abs', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const v = args[0];
    if (typeof v === 'bigint') return v < 0n ? -v : v;
    if (typeof v === 'number') return Math.abs(v);
    if (v instanceof KynNaN) return v;
    fail('TypeError', 'abs() cần số.');
  });
  const roundFn = native('round', (args, kwargs) => {
    count(args, 1, 2, kwargs);
    const n = asNumber(args[0]);
    if (args.length === 1) return BigInt(Math.round(n));
    const digits = Number(asInteger(args[1]));
    const factor = 10 ** digits;
    return Math.round(n * factor) / factor;
  });
  const sortedFn = native('sorted', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const arr = collect(args[0]);
    arr.sort((a, b) => (compare(a, b, '<') ? -1 : compare(a, b, '>') ? 1 : 0));
    if (kwargs.get('reverse')) arr.reverse();
    return arr;
  });
  const reversedFn = native('reversed', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const arr = collect(args[0]).reverse();
    let idx = 0;
    return new KynIterator(() => (idx < arr.length ? { done: false, value: arr[idx++] } : { done: true }));
  });
  const enumerateFn = native('enumerate', (args, kwargs) => {
    count(args, 1, 2, kwargs);
    let idx = args.length === 2 ? asInteger(args[1]) : 0n;
    const it = iterate(args[0])[Symbol.iterator]();
    return new KynIterator(() => {
      const step = it.next();
      if (step.done) return { done: true };
      return { done: false, value: new KynTuple([idx++, step.value]) };
    });
  });
  const zipFn = native('zip', (args, kwargs) => {
    const iters = args.map((a) => iterate(a)[Symbol.iterator]());
    return new KynIterator(() => {
      if (!iters.length) return { done: true };
      const row = [];
      for (const it of iters) {
        const s = it.next();
        if (s.done) return { done: true };
        row.push(s.value);
      }
      return { done: false, value: new KynTuple(row) };
    });
  });
  const mapFn = native('map', (args, kwargs, vm) => {
    count(args, 2, 16, kwargs);
    const fn = args[0];
    const iters = args.slice(1).map((a) => iterate(a)[Symbol.iterator]());
    return new KynIterator(() => {
      const callArgs = [];
      for (const it of iters) {
        const s = it.next();
        if (s.done) return { done: true };
        callArgs.push(s.value);
      }
      return { done: false, value: vm.call(fn, callArgs) };
    });
  });
  const filterFn = native('filter', (args, kwargs, vm) => {
    count(args, 2, 2, kwargs);
    const fn = args[0];
    const it = iterate(args[1])[Symbol.iterator]();
    return new KynIterator(() => {
      while (true) {
        const s = it.next();
        if (s.done) return { done: true };
        const keep = fn === null ? truthy(s.value) : truthy(vm.call(fn, [s.value]));
        if (keep) return { done: false, value: s.value };
      }
    });
  });
  const anyFn = native('any', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    for (const item of iterate(args[0])) if (truthy(item)) return true;
    return false;
  });
  const allFn = native('all', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    for (const item of iterate(args[0])) if (!truthy(item)) return false;
    return true;
  });
  const isinstanceFn = native('isinstance', (args, kwargs) => {
    count(args, 2, 2, kwargs);
    const [obj, cls] = args;
    const checks = cls instanceof KynTuple ? cls.elements : [cls];
    for (const c of checks) {
      if (c === listFn && Array.isArray(obj)) return true;
      if (c === tupleFn && obj instanceof KynTuple) return true;
      if (c === dictFn && obj instanceof Map) return true;
      if (c === setFn && obj instanceof Set) return true;
      if (c === strFn && typeof obj === 'string') return true;
      if (c === intFn && typeof obj === 'bigint') return true;
      if (c === floatFn && (typeof obj === 'number' || obj instanceof KynNaN)) return true;
      if (c === boolFn && typeof obj === 'boolean') return true;
      if (typeof c === 'string' && typeName(obj) === c) return true;
      if (c && obj?.cls && (obj.cls === c || obj.cls?.mro?.includes?.(c))) return true;
    }
    return false;
  });
  const typeFn = native('type', (args, kwargs) => { count(args, 1, 1, kwargs); return typeName(args[0]); });
  const callableFn = native('callable', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    return args[0] instanceof NativeFunction || typeof args[0]?.call === 'function' || Boolean(args[0]?.chunk);
  });
  const chrFn = native('chr', (args, kwargs) => { count(args, 1, 1, kwargs); return String.fromCodePoint(Number(asInteger(args[0]))); });
  const ordFn = native('ord', (args, kwargs) => { count(args, 1, 1, kwargs); return BigInt(String(args[0]).codePointAt(0)); });
  const binFn = native('bin', (args, kwargs) => { count(args, 1, 1, kwargs); const n = asInteger(args[0]); return (n < 0n ? '-0b' + (-n).toString(2) : '0b' + n.toString(2)); });
  const hexFn = native('hex', (args, kwargs) => { count(args, 1, 1, kwargs); const n = asInteger(args[0]); return (n < 0n ? '-0x' + (-n).toString(16) : '0x' + n.toString(16)); });
  const octFn = native('oct', (args, kwargs) => { count(args, 1, 1, kwargs); const n = asInteger(args[0]); return (n < 0n ? '-0o' + (-n).toString(8) : '0o' + n.toString(8)); });
  const inputFn = native('input', (args, kwargs) => {
    count(args, 0, 1, kwargs);
    const promptText = args.length ? strValue(args[0]) : '';
    if (typeof globalThis.prompt === 'function') return globalThis.prompt(promptText) ?? '';
    return '';
  });

  return {
    print: printFn, in: printFn, in_ra: printFn,
    range: rangeFn, phạm_vi: rangeFn,
    int: intFn, số_nguyên: intFn,
    float: floatFn, số_thực: floatFn,
    str: strFn, chuỗi: strFn,
    repr: reprFn,
    bool: boolFn, đúng_sai: boolFn,
    len: lenFn, độ_dài: lenFn,
    list: listFn, danh_sách: listFn,
    tuple: tupleFn, bộ: tupleFn,
    set: setFn, tập_hợp: setFn,
    dict: dictFn, từ_điển: dictFn,
    sum: sumFn, tổng: sumFn,
    min: minFn, max: maxFn,
    abs: absFn, trị_tuyệt_đối: absFn,
    round: roundFn, làm_tròn: roundFn,
    sorted: sortedFn, sắp_xếp: sortedFn,
    reversed: reversedFn, đảo_ngược: reversedFn,
    enumerate: enumerateFn, liệt_kê: enumerateFn,
    zip: zipFn, ghép: zipFn,
    map: mapFn, ánh_xạ: mapFn,
    filter: filterFn, lọc: filterFn,
    any: anyFn, bất_kỳ: anyFn,
    all: allFn, tất_cả: allFn,
    type: typeFn, kiểu: typeFn,
    isinstance: isinstanceFn, là_đối_tượng: isinstanceFn,
    callable: callableFn, gọi_được: callableFn,
    chr: chrFn, ord: ordFn, bin: binFn, hex: hexFn, oct: octFn,
    input: inputFn, nhập_liệu: inputFn,
    wasm: native('wasm', (args) => { count(args, 1, 1); return args[0]; }),
    True: true, Đúng: true,
    False: false, Sai: false,
    None: null, Không: null,
  };
}

export function createBrowserModules() {
  const mathMod = markModule(new Map([
    ['pi', Math.PI], ['e', Math.E], ['tau', Math.PI * 2],
    ['sqrt', native('sqrt', (a) => Math.sqrt(asNumber(a[0])))],
    ['sin', native('sin', (a) => Math.sin(asNumber(a[0])))],
    ['cos', native('cos', (a) => Math.cos(asNumber(a[0])))],
    ['tan', native('tan', (a) => Math.tan(asNumber(a[0])))],
    ['floor', native('floor', (a) => BigInt(Math.floor(asNumber(a[0]))))],
    ['ceil', native('ceil', (a) => BigInt(Math.ceil(asNumber(a[0]))))],
    ['log', native('log', (a) => a.length > 1 ? Math.log(asNumber(a[0])) / Math.log(asNumber(a[1])) : Math.log(asNumber(a[0])))],
    ['pow', native('pow', (a) => Math.pow(asNumber(a[0]), asNumber(a[1])))],
    ['fabs', native('fabs', (a) => Math.abs(asNumber(a[0])))],
  ]));

  const toJs = (v) => {
    if (v === null || typeof v === 'boolean' || typeof v === 'string' || typeof v === 'number') return v;
    if (typeof v === 'bigint') return Number.isSafeInteger(v) ? Number(v) : v.toString();
    if (Array.isArray(v)) return v.map(toJs);
    if (v instanceof KynTuple) return v.elements.map(toJs);
    if (v instanceof Map) {
      const obj = {};
      for (const [k, val] of v) obj[String(k)] = toJs(val);
      return obj;
    }
    return strValue(v);
  };
  const fromJs = (v) => {
    if (v === null || typeof v === 'boolean' || typeof v === 'string') return v;
    if (typeof v === 'number') return Number.isInteger(v) ? BigInt(v) : v;
    if (Array.isArray(v)) return v.map(fromJs);
    if (typeof v === 'object') {
      const m = new Map();
      for (const [k, val] of Object.entries(v)) dictSet(m, k, fromJs(val));
      return m;
    }
    return v;
  };
  const jsonMod = markModule(new Map([
    ['dumps', native('dumps', (a) => JSON.stringify(toJs(a[0])))],
    ['loads', native('loads', (a) => fromJs(JSON.parse(String(a[0]))))],
  ]));

  const itertoolsMod = markModule(new Map([
    ['count', native('count', (a) => {
      let cur = a.length >= 1 ? asInteger(a[0]) : 0n;
      const step = a.length >= 2 ? asInteger(a[1]) : 1n;
      return new KynIterator(() => { const v = cur; cur += step; return { done: false, value: v }; });
    })],
    ['islice', native('islice', (a) => {
      const it = iterate(a[0])[Symbol.iterator]();
      const start = a.length === 2 ? 0n : asInteger(a[1]);
      const stop = a.length === 2 ? asInteger(a[1]) : asInteger(a[2]);
      let idx = 0n;
      return new KynIterator(() => {
        while (idx < start) {
          if (it.next().done) return { done: true };
          idx++;
        }
        if (idx >= stop) return { done: true };
        const s = it.next();
        idx++;
        return s.done ? { done: true } : { done: false, value: s.value };
      });
    })],
    ['accumulate', native('accumulate', (a) => {
      const it = iterate(a[0])[Symbol.iterator]();
      let hasAcc = false;
      let acc = null;
      return new KynIterator(() => {
        const s = it.next();
        if (s.done) return { done: true };
        if (!hasAcc) { hasAcc = true; acc = s.value; return { done: false, value: acc }; }
        acc = (typeof acc === 'bigint' && typeof s.value === 'bigint') ? acc + s.value : asNumber(acc) + asNumber(s.value);
        return { done: false, value: acc };
      });
    })],
  ]));

  const timeMod = markModule(new Map([
    ['time', native('time', () => Date.now() / 1000)],
    ['monotonic', native('monotonic', () => performance.now() / 1000)],
  ]));

  return new Map([
    ['math', mathMod], ['toán', mathMod],
    ['json', jsonMod],
    ['itertools', itertoolsMod],
    ['time', timeMod], ['thời_gian', timeMod],
  ]);
}

export function compileKynSource(source, { optimize = false, filename = '<playground>' } = {}) {
  try {
    const tokens = lex(source, filename);
    const ast = parse(source, filename);
    let chunk = compile(source, filename);
    if (optimize) chunk = optimizeBytecode(chunk).code;
    return {
      ok: true,
      version: VERSION,
      bytecodeVersion: BYTECODE_VERSION,
      tokensCount: tokens.length,
      astStatements: ast.body?.length ?? 0,
      bytecode: chunk,
      disassembly: disassemble(chunk),
      error: null,
    };
  } catch (err) {
    const message = err instanceof KynError ? formatDiagnostic(err, source, filename, { color: false }) : (err?.message || String(err));
    return { ok: false, tokensCount: 0, astStatements: 0, bytecode: null, disassembly: '', error: message };
  }
}

export function runKynSource(
  source,
  {
    optimize = false,
    wasmOffload = false,
    trace = false,
    traceLimit = 200,
    maxSteps = 1_000_000,
    maxMemoryBytes = 32 * 1024 * 1024,
    maxWallTimeMs = 5000,
    filename = '<playground>',
  } = {},
) {
  let stdout = '';
  const t0 = performance.now();
  let vm = null;
  try {
    let chunk = compile(source, filename);
    if (optimize) chunk = optimizeBytecode(chunk).code;
    const disassembly = disassemble(chunk);
    const modules = createBrowserModules();
    const emitOut = (text) => {
      const s = String(text);
      stdout += s;
      if (vm && vm.traceEnabled) {
        vm._recordTrace({ step: vm.steps, line: vm._span?.line ?? null, stdout: s, memoryBytes: vm.memoryBytes });
      }
    };
    vm = new VirtualMachine({
      maxSteps,
      maxMemoryBytes,
      maxWallTimeMs,
      wasmOffload,
      trace,
      traceLimit,
      stdout: emitOut,
      builtins: createBrowserBuiltins(emitOut),
      moduleLoader: (name) => {
        if (modules.has(name)) return modules.get(name);
        throw new KynException('ModuleNotFoundError', `Module '${name}' không khả dụng trên Browser Playground.`);
      },
    });
    vm.run(chunk, new Environment(vm.builtins));
    const stats = vm.getStats();
    return {
      ok: true,
      stdout,
      steps: stats.steps,
      stats,
      trace: vm.getTrace(),
      durationMs: Number((performance.now() - t0).toFixed(2)),
      disassembly,
      error: null,
    };
  } catch (err) {
    const message = err instanceof KynError ? formatDiagnostic(err, source, filename, { color: false }) : (err?.message || String(err));
    const stats = vm ? vm.getStats() : { steps: 0, memoryBytes: 0, wasmHits: 0, wallTimeMs: 0 };
    return {
      ok: false,
      stdout,
      steps: stats.steps,
      stats,
      trace: vm ? vm.getTrace() : [],
      durationMs: Number((performance.now() - t0).toFixed(2)),
      disassembly: '',
      error: message,
    };
  }
}

export async function runKynAsWasm(source) {
  const started = performance.now();
  try {
    const { bytes, stdout } = await instantiateWasm(source, '<playground-wasm>');
    return {
      ok: true,
      stdout,
      wasmBytes: bytes.length,
      durationMs: Number((performance.now() - started).toFixed(2)),
    };
  } catch (error) {
    return {
      ok: false,
      stdout: '',
      wasmBytes: 0,
      durationMs: Number((performance.now() - started).toFixed(2)),
      error: error?.message || String(error),
    };
  }
}
