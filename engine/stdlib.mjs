import fs from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { sealValue, unsealValue } from './migrate.mjs';
import {
  NativeFunction, KynTuple, KynRange, KynException, KynClass, KynInstance,
  KynExceptionType, KynIterator, KynSlice, truthy, repr, strValue, iterate, binary, compare,
  getAttr, setAttr, deleteAttr, getItem, typeName, lengthValue, dictSet, setAdd, KynFunction, KynBoundMethod,
  KynNaN, floatValue, KynSuper, markModule,
} from './values.mjs';
import { createExtendedStdlib } from './stdlib_ext.mjs';
import { tryCompileWasmFunction } from './wasm_offload.mjs';

const COLLECTION_LIMIT = 1_000_000;
const fail = (type, message) => { throw new KynException(type, message); };
const readFileBounded = (target, vm) => {
  let fd;
  try {
    fd = fs.openSync(target, 'r');
    const stat = fs.fstatSync(fd);
    const fileSize = Number(stat.size || 0);
    if (vm && typeof vm.allocateMemory === 'function') {
      vm.allocateMemory(fileSize);
    }
    const buf = Buffer.allocUnsafe(fileSize);
    let offset = 0;
    while (offset < fileSize) {
      const n = fs.readSync(fd, buf, offset, fileSize - offset, offset);
      if (n === 0) break;
      offset += n;
    }
    return buf.subarray(0, offset).toString('utf8');
  } catch (error) {
    if (error instanceof KynException) throw error;
    fail('OSError', error.message);
  } finally {
    if (fd !== undefined) {
      try { fs.closeSync(fd); } catch {}
    }
  }
};
const native = (name, fn) => new NativeFunction(name, fn);

function count(args, min, max = min, kwargs = new Map()) {
  if (args.length < min || args.length > max) fail('TypeError', `Cần ${min === max ? min : `${min}..${max}`} đối số; nhận ${args.length}.`);
  if (kwargs.size) fail('TypeError', `Đối số có tên không được hỗ trợ: ${[...kwargs.keys()].join(', ')}.`);
}

function integer(value) {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'boolean') return value ? 1n : 0n;
  fail('TypeError', 'Giá trị phải là số nguyên.');
}

function number(value) {
  if (value instanceof KynNaN || ['bigint', 'number', 'boolean'].includes(typeof value)) {
    const result = Number(value);
    if (typeof value === 'bigint' && !Number.isFinite(result)) fail('OverflowError', 'Số nguyên quá lớn để chuyển thành số thực.');
    return result;
  }
  fail('TypeError', 'Giá trị phải là số.');
}

function text(value) {
  if (typeof value !== 'string') fail('TypeError', 'Giá trị phải là chuỗi.');
  return value;
}

function collect(value) {
  const result = [];
  for (const item of iterate(value)) {
    if (result.length >= COLLECTION_LIMIT) fail('ResourceError', 'Vượt giới hạn một triệu phần tử khi vật chất hóa dữ liệu.');
    result.push(item);
  }
  return result;
}

function option(kwargs, name, fallback) {
  return kwargs.has(name) ? kwargs.get(name) : fallback;
}

function onlyKeywords(kwargs, names) {
  for (const name of kwargs.keys()) if (!names.includes(name)) fail('TypeError', `Đối số không hợp lệ: ${name}.`);
}

function namedArguments(name, args, kwargs, names, required = 0, keywordOnly = []) {
  count(args, 0, names.length);
  onlyKeywords(kwargs, [...names, ...keywordOnly]);
  const values = args.slice();
  for (let index = 0; index < names.length; index++) {
    if (kwargs.has(names[index])) {
      if (index < args.length) fail('TypeError', `${name}: đối số bị lặp: ${names[index]}.`);
      values[index] = kwargs.get(names[index]);
    }
    if (index < required && values[index] === undefined) fail('TypeError', `${name}: thiếu đối số ${names[index]}.`);
  }
  return values;
}

// Special methods belong to the explicit language class, never a host prototype.
function specialMethod(value, name, vm) {
  if (!(value instanceof KynInstance)) return undefined;
  let method;
  try { method = getAttr(value.cls, name, vm); } catch (error) {
    if (error instanceof KynException && error.type === 'AttributeError') return undefined;
    throw error;
  }
  return method instanceof KynFunction || method instanceof NativeFunction ? new KynBoundMethod(method, value) : method;
}

const stopIteration = error => error instanceof KynException && new KynExceptionType('StopIteration').matches(error);

function advanceIterator(value, vm) {
  try {
    if (value instanceof KynIterator) return value.next();
    const method = specialMethod(value, '__next__', vm);
    if (method === undefined) fail('TypeError', 'next cần một iterator.');
    return { done: false, value: vm.call(method, []) };
  } catch (error) {
    if (stopIteration(error)) return { done: true };
    throw error;
  }
}

// A thrown callback leaves the state machine alive; only normal exhaustion latches.
function lazyIterator(advance, vm) {
  let exhausted = false;
  return new KynIterator(() => {
    if (exhausted) return { done: true };
    const item = advance();
    if (item.done) exhausted = true;
    return item;
  }, vm);
}

function zipIterator(values, strict, vm) {
  const sources = values.map(value => iterate(value, vm));
  return KynIterator.fromState({ kind: 'zip', sources, strict, exhausted: false }, vm);
}

function reverseIterator(value, vm) {
  const method = specialMethod(value, '__reversed__', vm);
  if (method !== undefined) {
    const result = vm.call(method, []);
    if (result instanceof KynIterator) return iterate(result, vm);
    if (specialMethod(result, '__next__', vm) === undefined) fail('TypeError', '__reversed__ phải trả về một iterator.');
    return lazyIterator(() => advanceIterator(result, vm), vm);
  }
  if (typeof value === 'string') {
    return KynIterator.fromState({ kind: 'reversed', target: value, cursor: value.length, exhausted: false }, vm);
  }
  if (!(Array.isArray(value) || value instanceof KynTuple || value instanceof KynRange
      || value instanceof KynInstance && specialMethod(value, '__getitem__', vm) !== undefined)) {
    fail('TypeError', `'${typeName(value)}' object is not reversible`);
  }
  return KynIterator.fromState({ kind: 'reversed', target: value, index: lengthValue(value, vm) - 1n, exhausted: false }, vm);
}

// --- Tương thích JSON trên Node 18/20 (không có JSON.rawJSON / parse source) ---
// Node 24+ có `JSON.rawJSON` (ES2025) và reviver `context.source` để giữ
// nguyên độ chính xác số nguyên lớn. Node 18/20 LTS không có cả hai, nên:
// - dumps: BigInt được mã hóa thành chuỗi placeholder ngẫu nhiên mỗi tiến
//   trình rồi khôi phục thành chữ số thô sau JSON.stringify.
// - loads: số nguyên ngoài chuỗi được viết lại thành placeholder trước
//   JSON.parse, rồi chuyển lại thành BigInt sau parse.
// Cả hai đường đều bảo toàn BigInt vượt quá IEEE-754.
const HAS_RAW_JSON = typeof JSON.rawJSON === 'function';
function detectParseSource() {
  try {
    let seen = false;
    JSON.parse('1', (_key, value, context) => {
      if (context && typeof context.source === 'string') seen = true;
      return value;
    });
    return seen;
  } catch { return false; }
}
const HAS_PARSE_SOURCE = detectParseSource();
// Placeholder luôn được sinh (kể cả trên Node 24) để hai hàm fallback
// dưới đây hoạt động đúng khi được gọi trực tiếp (kiểm thử).
const RAW_PREFIX = `\u0001KYNRAW${randomUUID()}\u0001`;
const RAW_RESTORE_RE = new RegExp(
  `"${JSON.stringify(RAW_PREFIX).slice(1, -1).replace(/[.*+?^${}()|[\]\\]/gu, '\\$&')}(-?[0-9]+)"`, 'gu',
);
function restoreRawNumbers(output) {
  return RAW_RESTORE_RE ? output.replace(RAW_RESTORE_RE, '$1') : output;
}
export function stringifyJSONFallback(value, indent = undefined) {
  return restoreRawNumbers(JSON.stringify(toJSON(value), null, indent));
}
function convertSentinelBigInts(value) {
  if (typeof value === 'string' && value.startsWith(RAW_PREFIX)) return BigInt(value.slice(RAW_PREFIX.length));
  if (Array.isArray(value)) return value.map(convertSentinelBigInts);
  if (value && typeof value === 'object') {
    const result = {};
    for (const [key, item] of Object.entries(value)) result[key] = convertSentinelBigInts(item);
    return result;
  }
  return value;
}
export function parseJSONFallback(text) {
  // Quét JSON theo trạng thái chuỗi: chỉ số nguyên ngoài chuỗi mới được
  // thay bằng placeholder; mọi ký tự khác giữ nguyên để JSON.parse kiểm tra.
  let out = '';
  let i = 0;
  const n = text.length;
  let inString = false;
  while (i < n) {
    const ch = text[i];
    if (inString) {
      out += ch;
      if (ch === '\\') {
        if (i + 1 < n) { out += text[i + 1]; i += 2; continue; }
        i += 1;
        continue;
      }
      if (ch === '"') inString = false;
      i += 1;
      continue;
    }
    if (ch === '"') { inString = true; out += ch; i += 1; continue; }
    if (ch === '-' || (ch >= '0' && ch <= '9')) {
      let j = i;
      if (text[j] === '-') j += 1;
      let digits = 0;
      while (j < n && text[j] >= '0' && text[j] <= '9') { j += 1; digits += 1; }
      let isInteger = digits > 0;
      if (j < n && text[j] === '.') { isInteger = false; j += 1; while (j < n && text[j] >= '0' && text[j] <= '9') j += 1; }
      if (j < n && (text[j] === 'e' || text[j] === 'E')) {
        isInteger = false; j += 1;
        if (j < n && (text[j] === '+' || text[j] === '-')) j += 1;
        while (j < n && text[j] >= '0' && text[j] <= '9') j += 1;
      }
      const token = text.slice(i, j);
      out += isInteger && /^-?(0|[1-9][0-9]*)$/u.test(token) ? JSON.stringify(RAW_PREFIX + token) : token;
      i = j;
      continue;
    }
    out += ch;
    i += 1;
  }
  return fromJSON(convertSentinelBigInts(JSON.parse(out)));
}

function fromJSON(value) {
  if (Array.isArray(value)) return value.map(fromJSON);
  if (value && typeof value === 'object') return new Map(Object.entries(value).map(([key, item]) => [key, fromJSON(item)]));
  return value;
}

function toJSON(value, active = new Set()) {
  if (typeof value === 'bigint') return HAS_RAW_JSON ? JSON.rawJSON(value.toString()) : RAW_PREFIX + value.toString();
  if (value instanceof KynNaN) fail('ValueError', 'JSON không hỗ trợ số thực không hữu hạn.');
  if (value === null || ['string', 'boolean', 'number'].includes(typeof value)) {
    if (typeof value === 'number' && !Number.isFinite(value)) fail('ValueError', 'JSON không hỗ trợ số thực không hữu hạn.');
    return value;
  }
  if (active.has(value)) fail('ValueError', 'Không thể mã hóa cấu trúc JSON có chu trình.');
  active.add(value);
  try {
    if (Array.isArray(value) || value instanceof KynTuple) return collect(value).map(item => toJSON(item, active));
    if (value instanceof Map) {
      const result = Object.create(null);
      for (const [key, item] of value) result[text(key)] = toJSON(item, active);
      return result;
    }
    fail('TypeError', 'Đối tượng không thể chuyển thành JSON.');
  } finally { active.delete(value); }
}

export function createBuiltins({ stdout = value => process.stdout.write(value), input = null } = {}) {
  const builtins = Object.create(null);
  const register = (names, fn) => {
    const value = native(names[0], fn);
    for (const name of names) builtins[name] = value;
  };
  register(['print'], (args, kwargs) => {
    onlyKeywords(kwargs, ['sep', 'end', 'phân_cách', 'kết_thúc']);
    const sep = text(option(kwargs, 'sep', option(kwargs, 'phân_cách', ' ')));
    const end = text(option(kwargs, 'end', option(kwargs, 'kết_thúc', '\n')));
    stdout(args.map(value => strValue(value)).join(sep) + end);
    return null;
  });
  register(['len'], (args, kwargs, vm) => {
    count(args, 1, 1, kwargs);
    return lengthValue(args[0], vm);
  });
  register(['range'], (args, kwargs) => {
    count(args, 1, 3, kwargs);
    const start = args.length === 1 ? 0n : integer(args[0]);
    const stop = integer(args.length === 1 ? args[0] : args[1]);
    return new KynRange(start, stop, args.length === 3 ? integer(args[2]) : 1n);
  });
  register(['int'], (args, kwargs) => {
    count(args, 0, 2, kwargs);
    if (!args.length) return 0n;
    const value = args[0];
    if (args.length === 2 && typeof value !== 'string') fail('TypeError', 'Cơ số chỉ được chỉ định khi chuyển chuỗi.');
    if (typeof value === 'boolean') return value ? 1n : 0n;
    if (typeof value === 'bigint') return value;
    if (typeof value === 'number' || value instanceof KynNaN) {
      if (!Number.isFinite(Number(value))) fail('ValueError', 'Không thể chuyển số không hữu hạn thành số nguyên.');
      return BigInt(Math.trunc(value));
    }
    if (typeof value !== 'string') fail('TypeError', 'Không thể chuyển đối tượng thành số nguyên.');
    const base = args.length === 2 ? Number(integer(args[1])) : 10;
    if (base !== 0 && (base < 2 || base > 36)) fail('ValueError', 'Cơ số phải là 0 hoặc trong 2..36.');
    const raw = value.trim();
    if (!raw || /(?:^[+-]?_|_$|__)/u.test(raw)) fail('ValueError', `Số nguyên không hợp lệ: ${repr(value)}.`);
    const cleaned = raw.replaceAll('_', '');
    const sign = cleaned.startsWith('-') ? -1n : 1n;
    let digits = cleaned.replace(/^[+-]/u, '');
    let radix = base;
    if (radix === 0) {
      radix = /^0x/iu.test(digits) ? 16 : /^0b/iu.test(digits) ? 2 : /^0o/iu.test(digits) ? 8 : 10;
      if (radix === 10 && /^0[0-9]+$/u.test(digits) && /[1-9]/u.test(digits)) fail('ValueError', 'Số nguyên cơ số 0 có số 0 đầu không hợp lệ.');
    }
    if ((radix === 16 && /^0x/iu.test(digits)) || (radix === 2 && /^0b/iu.test(digits)) || (radix === 8 && /^0o/iu.test(digits))) digits = digits.slice(2);
    if (!digits) fail('ValueError', 'Số nguyên không có chữ số.');
    let result = 0n;
    for (const char of digits.toLowerCase()) {
      const digit = '0123456789abcdefghijklmnopqrstuvwxyz'.indexOf(char);
      if (digit < 0 || digit >= radix) fail('ValueError', `Số nguyên không hợp lệ ở cơ số ${radix}.`);
      result = result * BigInt(radix) + BigInt(digit);
    }
    return result * sign;
  });
  register(['float'], (args, kwargs) => {
    count(args, 0, 1, kwargs);
    if (!args.length) return 0;
    const value = args[0];
    if (value instanceof KynNaN) return value;
    if (typeof value === 'string') {
      const cleaned = value.trim();
      if (!/^[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf(?:inity)?|nan)$/iu.test(cleaned)) fail('ValueError', 'Chuỗi số thực không hợp lệ.');
      if (/nan/iu.test(cleaned)) return NaN;
      if (/inf/iu.test(cleaned)) return cleaned.startsWith('-') ? -Infinity : Infinity;
      return Number(cleaned);
    }
    return number(value);
  });
  register(['str'], (args, kwargs) => { count(args, 0, 1, kwargs); return args.length ? strValue(args[0]) : ''; });
  register(['repr'], (args, kwargs) => { count(args, 1, 1, kwargs); return repr(args[0]); });
  register(['bool'], (args, kwargs) => { count(args, 0, 1, kwargs); return args.length ? truthy(args[0]) : false; });
  register(['list'], (args, kwargs) => { count(args, 0, 1, kwargs); return args.length ? collect(args[0]) : []; });
  register(['tuple'], (args, kwargs) => { count(args, 0, 1, kwargs); return new KynTuple(args.length ? collect(args[0]) : []); });
  register(['set'], (args, kwargs) => {
    count(args, 0, 1, kwargs);
    const result = new Set();
    if (args.length) for (const value of collect(args[0])) setAdd(result, value);
    return result;
  });
  register(['dict'], (args, kwargs) => {
    count(args, 0, 1);
    const result = new Map();
    if (args.length) {
      if (args[0] instanceof Map) for (const [key, value] of args[0]) result.set(key, value);
      else for (const pair of collect(args[0])) {
        const items = collect(pair);
        if (items.length !== 2) fail('ValueError', 'Mỗi cặp từ điển phải có hai phần tử.');
        dictSet(result, items[0], items[1]);
      }
    }
    for (const [key, value] of kwargs) result.set(key, value);
    return result;
  });
  register(['sum'], (args, kwargs) => {
    count(args, 1, 2, kwargs);
    let result = args.length > 1 ? args[1] : 0n;
    let consumed = 0;
    for (const item of iterate(args[0])) {
      if (++consumed > COLLECTION_LIMIT) fail('ResourceError', 'Vượt giới hạn tính tổng một triệu phần tử.');
      result = binary('+', result, item);
    }
    return result;
  });
  register(['abs'], (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const value = typeof args[0] === 'boolean' ? integer(args[0]) : args[0];
    number(value);
    return value < 0 ? -value : value;
  });
  register(['pow'], (args, kwargs) => {
    count(args, 2, 3, kwargs);
    if (args.length === 2) return binary('**', args[0], args[1]);
    let base = integer(args[0]);
    let exp = integer(args[1]);
    const mod = integer(args[2]);
    if (mod === 0n) fail('ValueError', 'Modulo không được bằng 0.');
    if (exp < 0n) fail('ValueError', 'Lũy thừa modulo hiện yêu cầu số mũ không âm.');
    const normalize = value => binary('%', value, mod);
    let result = normalize(1n);
    base = normalize(base);
    while (exp > 0n) {
      if (exp & 1n) result = normalize(result * base);
      base = normalize(base * base);
      exp >>= 1n;
    }
    return result;
  });
  register(['divmod'], (args, kwargs) => {
    count(args, 2, 2, kwargs);
    return new KynTuple([binary('//', args[0], args[1]), binary('%', args[0], args[1])]);
  });
  for (const [name, op] of [['min', '<'], ['max', '>']]) register([name], (args, kwargs, vm) => {
    if (!args.length) fail('TypeError', 'Cần ít nhất một đối số.');
    onlyKeywords(kwargs, ['key', 'default']);
    if (args.length > 1 && kwargs.has('default')) fail('TypeError', 'default chỉ dùng với một iterable.');
    const items = args.length === 1 ? collect(args[0]) : args;
    if (!items.length) {
      if (kwargs.has('default')) return kwargs.get('default');
      fail('ValueError', 'Dãy rỗng.');
    }
    const key = item => kwargs.has('key') && kwargs.get('key') !== null ? vm.call(kwargs.get('key'), [item]) : item;
    let best = items[0];
    let bestKey = key(best);
    for (const item of items.slice(1)) {
      const currentKey = key(item);
      if (compare(op, currentKey, bestKey)) { best = item; bestKey = currentKey; }
    }
    return best;
  });
  register(['sorted'], (args, kwargs, vm) => {
    count(args, 1, 1);
    onlyKeywords(kwargs, ['key', 'reverse']);
    const key = item => kwargs.has('key') && kwargs.get('key') !== null ? vm.call(kwargs.get('key'), [item]) : item;
    const items = collect(args[0]).map(value => ({ value, key: key(value) }));
    const sign = truthy(option(kwargs, 'reverse', false)) ? -1 : 1;
    items.sort((left, right) => compare('<', left.key, right.key) ? -sign : compare('>', left.key, right.key) ? sign : 0);
    return items.map(item => item.value);
  });
  register(['reversed'], (args, kwargs, vm) => { count(args, 1, 1, kwargs); return reverseIterator(args[0], vm); });
  register(['enumerate'], (args, kwargs, vm) => {
    const [value, start = 0n] = namedArguments('enumerate', args, kwargs, ['iterable', 'start'], 1);
    return KynIterator.fromState({ kind: 'enumerate', source: iterate(value, vm), index: integer(start), exhausted: false }, vm);
  });
  register(['zip'], (args, kwargs, vm) => {
    onlyKeywords(kwargs, ['strict']);
    return zipIterator(args, truthy(option(kwargs, 'strict', false), vm), vm);
  });
  register(['map'], (args, kwargs, vm) => {
    count(args, 2, 64, kwargs);
    const sources = args.slice(1).map(v => iterate(v, vm));
    return KynIterator.fromState({ kind: 'map_hof', fn: args[0], sources, exhausted: false }, vm);
  });
  register(['filter'], (args, kwargs, vm) => {
    count(args, 2, 2, kwargs);
    return KynIterator.fromState({ kind: 'filter_hof', fn: args[0], source: iterate(args[1], vm), exhausted: false }, vm);
  });
  for (const [name, mode] of [['all', true], ['any', false]]) register([name], (args, kwargs) => {
    count(args, 1, 1, kwargs);
    let consumed = 0;
    for (const item of iterate(args[0])) {
      if (++consumed > COLLECTION_LIMIT) fail('ResourceError', 'Vượt giới hạn kiểm tra một triệu phần tử.');
      if (truthy(item) !== mode) return !mode;
    }
    return mode;
  });
  register(['round'], (args, kwargs) => {
    count(args, 1, 2, kwargs);
    const digits = args.length === 2 ? Number(integer(args[1])) : 0;
    if (typeof args[0] === 'bigint') {
      if (digits >= 0) return args[0];
      if (-digits > 100_000) fail('ResourceError', 'Số chữ số làm tròn vượt giới hạn.');
      const scale = 10n ** BigInt(-digits);
      const sign = args[0] < 0n ? -1n : 1n;
      const absolute = args[0] * sign;
      let result = absolute / scale;
      const rest = absolute % scale;
      if (rest * 2n > scale || (rest * 2n === scale && result % 2n)) result++;
      return result * scale * sign;
    }
    const factor = 10 ** digits;
    const value = number(args[0]) * factor;
    const floor = Math.floor(value);
    const rest = value - floor;
    const rounded = rest > .5 ? floor + 1 : rest < .5 ? floor : floor % 2 === 0 ? floor : floor + 1;
    if (!Number.isFinite(rounded / factor)) fail('ValueError', 'Giá trị làm tròn không hữu hạn.');
    return args.length === 1 ? BigInt(rounded) : rounded / factor;
  });
  register(['chr'], (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const point = integer(args[0]);
    if (point < 0n || point > 0x10ffffn) fail('ValueError', 'Mã Unicode không hợp lệ.');
    return String.fromCodePoint(Number(point));
  });
  register(['ord'], (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const value = text(args[0]);
    if ([...value].length !== 1) fail('TypeError', 'Cần đúng một ký tự.');
    return BigInt(value.codePointAt(0));
  });
  register(['input'], (args, kwargs) => {
    count(args, 0, 1, kwargs);
    if (args.length) stdout(strValue(args[0]));
    if (input) return input();
    const bytes = [];
    const buffer = Buffer.alloc(1);
    while (fs.readSync(0, buffer, 0, 1, null)) {
      if (buffer[0] === 10) break;
      if (bytes.length >= 1_048_576) fail('ResourceError', 'Dòng nhập quá dài.');
      bytes.push(buffer[0]);
    }
    return Buffer.from(bytes).toString('utf8').replace(/\r$/u, '');
  });
  const checkFsRead = (vm, target) => {
    if (vm?._policyChecker) return vm._policyChecker.checkFs(target, 'read');
    if (vm?.sandbox) fail('PermissionError', 'đọc_tệp bị vô hiệu hóa trong chế độ --sandbox.');
    return target;
  };
  const checkFsWrite = (vm, target) => {
    if (vm?._policyChecker) return vm._policyChecker.checkFs(target, 'write');
    if (vm?.sandbox) fail('PermissionError', 'ghi_tệp bị vô hiệu hóa trong chế độ --sandbox.');
    return target;
  };
  register(['read_file'], (args, kwargs, vm) => {
    count(args, 1, 1, kwargs);
    const target = checkFsRead(vm, text(args[0]));
    return readFileBounded(target, vm);
  });
  register(['write_file'], (args, kwargs, vm) => {
    count(args, 2, 2, kwargs);
    const target = checkFsWrite(vm, text(args[0]));
    try { fs.writeFileSync(target, text(args[1]), 'utf8'); return null; } catch (error) { fail('OSError', error.message); }
  });
  const kernelDecorator = (args, kwargs, vm) => {
    count(args, 1, 1, kwargs);
    const fn = args[0];
    if (fn && typeof fn === 'object' && !Object.hasOwn(fn, '_wasmInvoke')) {
      fn._wasmInvoke = tryCompileWasmFunction(fn, vm);
    }
    return fn;
  };
  register(['wasm', 'kernel'], kernelDecorator);
  register(['suspend'], (args, kwargs, vm) => {
    count(args, 0, 1, kwargs);
    return vm.suspend(args.length ? args[0] : null);
  });
  register(['current_host'], (args, kwargs, vm) => {
    count(args, 0, 0, kwargs);
    return vm.hostId || 'local';
  });
  register(['switch_host'], (args, kwargs, vm) => {
    if (args.length < 1 || args.length > 1) fail('TypeError', 'switch_host(target, **policy) requires 1 positional argument.');
    const target = args[0];
    if (typeof target !== 'string' || !target.trim()) fail('ValueError', 'switch_host() target must be a non-empty string.');
    if (target === vm.hostId) return null;
    const policy = kwargs && kwargs.size ? kwargs : null;
    const meta = new Map([['type', 'migrate'], ['targetHost', target], ['sourceHost', vm.hostId]]);
    if (policy) meta.set('policy', policy);
    return vm.suspend(meta, 'migrate', { targetHost: target, sourceHost: vm.hostId });
  });
  register(['host_ref'], (args, kwargs, vm) => {
    count(args, 1, 3, kwargs);
    const ttlMs = args.length >= 2 && args[1] !== null ? Number(args[1]) : 60_000;
    const typeTag = args.length >= 3 && args[2] !== null ? String(args[2]) : null;
    return vm.hostRegistry.register(vm.hostId, args[0], ttlMs, typeTag);
  });
  register(['resolve_ref'], (args, kwargs, vm) => {
    count(args, 1, 1, kwargs);
    return vm.hostRegistry.resolve(args[0], vm.hostId);
  });
  register(['seal_box'], (args, kwargs, vm) => {
    count(args, 1, 2, kwargs);
    const keyId = args.length >= 2 && args[1] !== null ? String(args[1]) : 'default';
    return sealValue(args[0], vm.sealedKey, keyId);
  });
  register(['unseal_box'], (args, kwargs, vm) => {
    count(args, 1, 1, kwargs);
    return unsealValue(args[0], vm.sealedKey);
  });
  register(['iter'], (args, kwargs, vm) => {
    count(args, 1, 2, kwargs);
    if (args.length === 1) return iterate(args[0], vm);
    const callable = args[0];
    if (!(callable instanceof NativeFunction || callable instanceof KynFunction || callable instanceof KynBoundMethod
        || callable instanceof KynClass || callable instanceof KynExceptionType
        || specialMethod(callable, '__call__', vm) !== undefined)) {
      fail('TypeError', 'iter(callable, sentinel) cần một đối tượng gọi được.');
    }
    return lazyIterator(() => {
      let value;
      try { value = vm.call(callable, []); } catch (error) {
        if (stopIteration(error)) return { done: true };
        throw error;
      }
      return truthy(compare('==', args[1], value, vm), vm) ? { done: true } : { done: false, value };
    }, vm);
  });
  register(['next'], (args, kwargs, vm) => {
    count(args, 1, 2, kwargs);
    const item = advanceIterator(args[0], vm);
    if (vm?._suspended) return null;
    if (!item.done) return item.value;
    if (args.length === 2) return args[1];
    fail('StopIteration', '');
  });
  register(['getattr'], (args, kwargs, vm) => {
    count(args, 2, 3, kwargs);
    try { return getAttr(args[0], text(args[1]), vm); } catch (error) {
      if (args.length === 3 && error instanceof KynException && error.type === 'AttributeError') return args[2];
      throw error;
    }
  });
  register(['setattr', 'đặt_thuộc_tính'], (args, kwargs, vm) => {
    count(args, 3, 3, kwargs);
    setAttr(args[0], text(args[1]), args[2], vm);
    return null;
  });
  register(['delattr', 'xóa_thuộc_tính'], (args, kwargs, vm) => {
    count(args, 2, 2, kwargs);
    return deleteAttr(args[0], text(args[1]), vm);
  });
  register(['super', 'lớp_cha'], (args, kwargs, vm) => {
    count(args, 0, 2, kwargs);
    if (args.length === 2) return new KynSuper(args[0], args[1]);
    if (args.length) fail('TypeError', 'super cần không đối số hoặc hai đối số.');
    const environment = vm._currentEnv || vm._activations.at(-1)?.env;
    if (!environment?.methodClass) fail('RuntimeError', 'super(): không có ngữ cảnh lớp.');
    if (environment.methodReceiver === undefined) fail('RuntimeError', 'super(): không có đối số phương thức.');
    return new KynSuper(environment.methodClass, environment.methodReceiver);
  });
  for (const name of ['staticmethod', 'classmethod']) {
    const cls = new KynClass(name, {
      __init__: native(`${name}.__init__`, (args, kwargs) => {
        count(args, 2, 2, kwargs); args[0].attributes.set('__func__', args[1]); return null;
      }),
      __get__: native(`${name}.__get__`, (args, kwargs) => {
        count(args, 3, 3, kwargs);
        const fn = args[0].attributes.get('__func__');
        return name === 'staticmethod' ? fn : new KynBoundMethod(fn, args[2]);
      }),
    });
    builtins[name] = cls;
  }
  const propertyType = new KynClass('property', {
    __init__: native('property.__init__', (args, kwargs) => {
      const [getter = null, setter = null, deleter = null, doc = null] = namedArguments('property', args.slice(1), kwargs, ['fget', 'fset', 'fdel', 'doc']);
      for (const [name, value] of [['fget', getter], ['fset', setter], ['fdel', deleter], ['__doc__', doc]]) args[0].attributes.set(name, value);
      return null;
    }),
    __get__: native('property.__get__', (args, kwargs, vm) => {
      count(args, 3, 3, kwargs);
      if (args[1] === null) return args[0];
      const getter = args[0].attributes.get('fget');
      if (getter === null) fail('AttributeError', 'property không có getter.');
      return vm.call(getter, [args[1]]);
    }),
    __set__: native('property.__set__', (args, kwargs, vm) => {
      count(args, 3, 3, kwargs);
      const setter = args[0].attributes.get('fset');
      if (setter === null) fail('AttributeError', 'property không có setter.');
      vm.call(setter, [args[1], args[2]]); return null;
    }),
    __delete__: native('property.__delete__', (args, kwargs, vm) => {
      count(args, 2, 2, kwargs);
      const deleter = args[0].attributes.get('fdel');
      if (deleter === null) fail('AttributeError', 'property không có deleter.');
      vm.call(deleter, [args[1]]); return null;
    }),
  });
  for (const [name, field] of [['getter', 'fget'], ['setter', 'fset'], ['deleter', 'fdel']]) {
    propertyType.attributes.set(name, native(`property.${name}`, (args, kwargs) => {
      count(args, 2, 2, kwargs);
      const result = new KynInstance(propertyType);
      result.attributes = new Map(args[0].attributes); result.attributes.set(field, args[1]); return result;
    }));
  }
  builtins.property = propertyType;
  register(['hasattr', 'có_thuộc_tính'], (args, kwargs, vm) => {
    count(args, 2, 2, kwargs);
    try { getAttr(args[0], text(args[1]), vm); return true; } catch (error) {
      if (error instanceof KynException && error.type === 'AttributeError') return false;
      throw error;
    }
  });
  builtins.generator = new KynClass('generator');
  builtins.coroutine = new KynClass('coroutine');
  const objectType = new KynClass('object');
  builtins.object = objectType;
  register(['type', 'kiểu'], (args, kwargs, vm) => {
    count(args, 1, 1, kwargs);
    const value = args[0];
    if (value instanceof KynInstance) return value.cls;
    if ([builtins.int, builtins.float, builtins.bool, builtins.str, builtins.list, builtins.tuple, builtins.dict, builtins.set, builtins.range, builtins.type].includes(value)) return builtins.type;
    if (value instanceof KynException) return value.exceptionType ?? vm.builtins.get(value.type);
    const name = typeName(value);
    if (name === 'type') return builtins.type;
    if (Object.hasOwn(builtins, name)) return builtins[name];
    fail('TypeError', `Chưa biểu diễn kiểu ${name}.`);
  });
  const instanceOf = (value, expected) => {
    if (expected instanceof KynTuple) return expected.items.some(item => instanceOf(value, item));
    if (expected === objectType) return true;
    if (expected instanceof KynClass) return value instanceof KynInstance && value.cls.mro.includes(expected);
    if (expected instanceof KynExceptionType) return value instanceof KynException && expected.matches(value);
    if (expected === builtins.type) return value instanceof KynClass || value instanceof KynExceptionType || [builtins.int, builtins.float, builtins.bool, builtins.str, builtins.list, builtins.tuple, builtins.dict, builtins.set, builtins.range, builtins.type].includes(value);
    if (expected === builtins.int) return typeof value === 'bigint' || typeof value === 'boolean';
    for (const name of ['float', 'bool', 'str', 'list', 'tuple', 'dict', 'set', 'range']) {
      if (expected === builtins[name]) return typeName(value) === name;
    }
    fail('TypeError', 'Đối số thứ hai của isinstance phải là kiểu hoặc tuple kiểu.');
  };
  register(['isinstance', 'là_đối_tượng'], (args, kwargs) => { count(args, 2, 2, kwargs); return instanceOf(args[0], args[1]); });
  register(['callable', 'gọi_được'], (args, kwargs, vm) => {
    count(args, 1, 1, kwargs);
    const value = args[0];
    if (value instanceof NativeFunction || value instanceof KynFunction || value instanceof KynBoundMethod || value instanceof KynClass || value instanceof KynExceptionType) return true;
    if (value instanceof KynInstance) {
      try { getAttr(value, '__call__', vm); return true; } catch (error) {
        if (!(error instanceof KynException) || error.type !== 'AttributeError') throw error;
      }
    }
    return false;
  });
  // --- 1.0.0: builtins introspection & chuyển đổi còn thiếu so với CPython ---
  const _idMap = new WeakMap();
  let _nextId = 1_000_000n;
  const pyId = (value) => {
    if (value === null) return 0n;
    if (value === true) return 2n;
    if (value === false) return 3n;
    if (typeof value === 'object' || typeof value === 'function') {
      if (!_idMap.has(value)) _idMap.set(value, _nextId++);
      return _idMap.get(value);
    }
    // Primitive: id ổn định theo giá trị trong cùng tiến trình (không phải địa chỉ thật).
    const key = `${typeof value}:${repr(value)}`;
    let h = 2166136261;
    for (let i = 0; i < key.length; i++) { h ^= key.charCodeAt(i); h = Math.imul(h, 16777619); }
    return BigInt(10_000_000 + (h >>> 0));
  };
  const pyHash = (value, vm) => {
    if (value === null) return 0n;
    if (value === true) return 1n;
    if (value === false) return 0n;
    if (typeof value === 'bigint') {
      const MOD = (1n << 61n) - 1n;
      let r = value % MOD;
      if (r < 0n) r += MOD;
      return r === MOD - 1n ? -2n : r;
    }
    if (typeof value === 'number' || value?.constructor?.name === 'KynFloat') {
      const n = Number(value);
      if (!Number.isFinite(n)) fail('TypeError', 'hash() của số không hữu hạn không được định nghĩa.');
      if (Number.isInteger(n)) { const MOD = (1n << 61n) - 1n; let r = BigInt(n) % MOD; return r === MOD - 1n ? -2n : r < 0n ? r + MOD : r; }
      // Float hash kiểu Python: hash(nan)=0, hash(inf)=314159...; đơn giản hoá: FNV trên bits.
      const buf = new DataView(new ArrayBuffer(8)); buf.setFloat64(0, n);
      let h = 0n; for (let i = 0; i < 8; i++) h = h * 31n + BigInt(buf.getUint8(i));
      return h % ((1n << 61n) - 1n);
    }
    if (typeof value === 'string') {
      let h = 0xcbf29ce484222325n;
      for (const ch of value) { h ^= BigInt(ch.codePointAt(0)); h = (h * 0x100000001b3n) & ((1n << 64n) - 1n); }
      const MOD = (1n << 61n) - 1n;
      let r = h % MOD;
      return r === MOD - 1n ? -2n : r;
    }
    if (value instanceof KynTuple) {
      let h = 34300001n;
      for (const item of value.items) h = h * 1000003n ^ pyHash(item, vm);
      return h % ((1n << 61n) - 1n);
    }
    if (value instanceof KynExceptionType || value instanceof KynClass) return pyId(value);
    fail('TypeError', `Đối tượng ${typeName(value)} không thể băm (unhashable type).`);
  };
  register(['id', 'nhận_diện'], (args, kwargs) => { count(args, 1, 1, kwargs); return pyId(args[0]); });
  register(['hash', 'băm'], (args, kwargs, vm) => { count(args, 1, 1, kwargs); return pyHash(args[0], vm); });
  register(['bin', 'nhị_phân'], (args, kwargs) => {
    count(args, 1, 1, kwargs); const v = integer(args[0]);
    return (v < 0n ? '-0b' : '0b') + (v < 0n ? -v : v).toString(2);
  });
  register(['hex', 'thập_lục_phân'], (args, kwargs) => {
    count(args, 1, 1, kwargs); const v = integer(args[0]);
    return (v < 0n ? '-0x' : '0x') + (v < 0n ? -v : v).toString(16);
  });
  register(['oct', 'bát_phân'], (args, kwargs) => {
    count(args, 1, 1, kwargs); const v = integer(args[0]);
    return (v < 0n ? '-0o' : '0o') + (v < 0n ? -v : v).toString(8);
  });
  register(['ascii'], (args, kwargs) => {
    count(args, 1, 1, kwargs);
    return repr(args[0]).replace(/[\u0080-\uFFFF]/gu, (ch) => `\\u{${ch.codePointAt(0).toString(16)}}`);
  });
  register(['format', 'định_dạng'], (args, kwargs, vm) => {
    count(args, 1, 2, kwargs);
    const spec = args.length === 2 ? text(args[1]) : '';
    if (spec === '') return strValue(args[0], vm);
    if (vm && typeof vm._formatValue === 'function') return vm._formatValue(args[0], spec);
    fail('ValueError', `format spec không hỗ trợ: ${spec}`);
  });
  register(['slice'], (args, kwargs) => {
    count(args, 1, 3, kwargs);
    const start = args.length > 0 && args[0] !== null ? integer(args[0]) : null;
    const stop = args.length > 1 && args[1] !== null ? integer(args[1]) : null;
    const step = args.length > 2 && args[2] !== null ? integer(args[2]) : null;
    if (step === 0n) fail('ValueError', 'slice step không được bằng 0.');
    return new KynSlice(start, stop, step);
  });
  register(['dir', 'liệt_kê_thuộc_tính'], (args, kwargs, vm) => {
    count(args, 0, 1, kwargs);
    const names = new Set();
    const add = (n) => { if (typeof n === 'string' && !n.startsWith('\u0000')) names.add(n); };
    if (!args.length) {
      const env = vm?._currentEnv || vm?._activations?.at(-1)?.env;
      if (env) for (const k of env.bindings.keys()) add(k);
      for (const k of Object.keys(builtins)) add(k);
      return [...names].sort();
    }
    const target = args[0];
    if (target instanceof KynInstance) {
      for (const k of target.cls.mro.flatMap((c) => [...(c.attributes?.keys?.() ?? [])])) add(k);
      for (const k of target.attributes.keys()) add(k);
    } else if (target instanceof KynClass) {
      for (const c of target.mro) for (const k of (c.attributes?.keys?.() ?? [])) add(k);
      add('__name__'); add('__mro__');
    } else if (target instanceof Map) {
      for (const k of target.keys()) if (typeof k === 'string') add(k);
    } else if (target instanceof KynExceptionType) {
      add('__name__'); add('__init__');
    } else if (typeof target === 'string' || Array.isArray(target) || target instanceof KynTuple) {
      for (const m of ['append','extend','insert','pop','remove','clear','sort','reverse','count','index','copy','get','keys','items','values','setdefault','update','add','discard','union','intersection','split','strip','lower','upper','replace','join','find','startswith','endswith']) add(m);
    }
    // Luôn kèm dunder cơ bản
    for (const d of ['__class__','__doc__','__dict__','__init__','__repr__','__str__','__len__','__iter__','__getitem__','__setitem__']) add(d);
    return [...names].sort();
  });
  const envSnapshot = (env) => {
    const result = new Map();
    if (env) for (const [k, v] of env.bindings.entries()) { if (!k.startsWith('\u0000')) result.set(k, v); }
    return result;
  };
  const currentEnv = (vm) => vm?._currentEnv || vm?._activations?.at(-1)?.env;
  register(['globals'], (args, kwargs, vm) => {
    count(args, 0, 0, kwargs);
    const env = currentEnv(vm);
    const result = envSnapshot(env ? env.globalScope() : null);
    // globals tối thiểu: builtins + module globals nếu có
    if (!result.size) for (const [k, v] of Object.entries(builtins)) result.set(k, v);
    return result;
  });
  register(['locals'], (args, kwargs, vm) => {
    count(args, 0, 0, kwargs);
    return envSnapshot(currentEnv(vm));
  });
  register(['vars'], (args, kwargs, vm) => {
    count(args, 0, 1, kwargs);
    if (!args.length) return envSnapshot(currentEnv(vm));
    const t = args[0];
    if (t instanceof KynInstance) return new Map(t.attributes.entries());
    if (t instanceof Map) return t;
    if (t instanceof KynClass) return new Map(t.attributes.entries());
    fail('TypeError', 'vars() cần object có __dict__ (instance, class, module).');
  });
  builtins.__name__ = '__main__';
  if (builtins.sorted) builtins.sorted._kynHofKind = 'sorted';
  if (builtins.list) builtins.list._kynHofKind = 'list';
  return builtins;
}

export function createStandardModules() {
  const math = new Map([['pi', Math.PI], ['e', Math.E], ['tau', Math.PI * 2], ['inf', Infinity], ['nan', floatValue(NaN)]]);
  for (const name of ['sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'exp', 'log', 'log2', 'log10', 'fabs']) {
    math.set(name, native(`math.${name}`, (args, kwargs) => {
      count(args, 1, 1, kwargs);
      const result = Math[name === 'fabs' ? 'abs' : name](number(args[0]));
      if (Number.isNaN(result) && !Number.isNaN(number(args[0]))) fail('ValueError', 'Giá trị nằm ngoài miền xác định toán học.');
      return result;
    }));
  }
  for (const name of ['floor', 'ceil', 'trunc']) math.set(name, native(`math.${name}`, (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const result = Math[name](number(args[0]));
    if (!Number.isFinite(result)) fail('ValueError', 'Số không hữu hạn.');
    return BigInt(result);
  }));
  math.set('factorial', native('math.factorial', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    const value = integer(args[0]);
    if (value < 0n) fail('ValueError', 'Giai thừa cần số không âm.');
    if (value > 100_000n) fail('ResourceError', 'Giai thừa vượt giới hạn tính toán.');
    let result = 1n;
    for (let index = 2n; index <= value; index++) result *= index;
    return result;
  }));
  math.set('gcd', native('math.gcd', (args, kwargs) => {
    count(args, 0, 1024, kwargs);
    let result = 0n;
    for (const item of args) {
      let value = integer(item);
      value = value < 0n ? -value : value;
      while (value) [result, value] = [value, result % value];
    }
    return result;
  }));
  const json = new Map();
  json.set('loads', native('json.loads', (args, kwargs) => {
    count(args, 1, 1, kwargs);
    try {
      const source = text(args[0]);
      if (!HAS_PARSE_SOURCE) return parseJSONFallback(source);
      return fromJSON(JSON.parse(source, (_key, value, context) => {
        if (typeof value === 'number' && context?.source && /^-?[0-9]+$/u.test(context.source)) return BigInt(context.source);
        return value;
      }));
    } catch (error) {
      if (error instanceof KynException) throw error;
      fail('ValueError', `JSON không hợp lệ: ${error.message}`);
    }
  }));
  json.set('dumps', native('json.dumps', (args, kwargs) => {
    count(args, 1, 1);
    onlyKeywords(kwargs, ['indent', 'ensure_ascii']);
    const indent = option(kwargs, 'indent', null);
    const indentValue = indent === null ? undefined : Number(integer(indent));
    const output = HAS_RAW_JSON
      ? JSON.stringify(toJSON(args[0]), null, indentValue)
      : stringifyJSONFallback(args[0], indentValue);
    if (truthy(option(kwargs, 'ensure_ascii', true))) return output.replace(/[\u0080-\uffff]/gu, char => `\\u${char.charCodeAt(0).toString(16).padStart(4, '0')}`);
    return output;
  }));
  const time = new Map([
    ['time', native('time.time', (args, kwargs) => { count(args, 0, 0, kwargs); return Date.now() / 1000; })],
    ['perf_counter', native('time.perf_counter', (args, kwargs) => { count(args, 0, 0, kwargs); return performance.now() / 1000; })],
  ]);
  const paths = new Map([
    ['join', native('path.join', (args, kwargs) => { count(args, 1, 64, kwargs); return path.join(...args.map(text)); })],
    ['basename', native('path.basename', (args, kwargs) => { count(args, 1, 1, kwargs); return path.basename(text(args[0])); })],
    ['exists', native('path.exists', (args, kwargs, vm) => {
      count(args, 1, 1, kwargs);
      const target = text(args[0]);
      if (vm?._policyChecker) vm._policyChecker.checkFs(target, 'read');
      else if (vm?.sandbox) fail('PermissionError', 'path.exists bị vô hiệu hóa trong chế độ --sandbox.');
      return fs.existsSync(target);
    })],
  ]);
  const fsMod = new Map([
    ['read', native('fs.read', (args, kwargs, vm) => {
      count(args, 1, 1, kwargs);
      const rawTarget = text(args[0]);
      const target = vm?._policyChecker
        ? vm._policyChecker.checkFs(rawTarget, 'read')
        : (vm?.sandbox ? fail('PermissionError', 'fs.read bị vô hiệu hóa trong chế độ --sandbox.') : rawTarget);
      return readFileBounded(target, vm);
    })],
    ['write', native('fs.write', (args, kwargs, vm) => {
      count(args, 2, 2, kwargs);
      const target = text(args[0]);
      if (vm?._policyChecker) vm._policyChecker.checkFs(target, 'write');
      else if (vm?.sandbox) fail('PermissionError', 'fs.write bị vô hiệu hóa trong chế độ --sandbox.');
      try { fs.writeFileSync(target, text(args[1]), 'utf8'); return null; } catch (error) { fail('OSError', error.message); }
    })],
    ['exists', paths.get('exists')],
  ]);
  fsMod.set('đọc', fsMod.get('read'));
  fsMod.set('ghi', fsMod.get('write'));
  fsMod.set('tồn_tại', fsMod.get('exists'));
  const itertools = new Map();
  const iteratorFunction = (name, callback) => itertools.set(name, native(`itertools.${name}`, callback));
  iteratorFunction('count', (args, kwargs, vm) => {
    const [start = 0n, step = 1n] = namedArguments('count', args, kwargs, ['start', 'step']);
    for (const value of [start, step]) {
      if (!(value instanceof KynNaN) && !['bigint', 'number', 'boolean'].includes(typeof value)) fail('TypeError', 'count cần các đối số là số.');
    }
    let value = typeof start === 'boolean' ? integer(start) : start;
    const stride = typeof step === 'boolean' ? integer(step) : step;
    let first = true;
    return lazyIterator(() => {
      if (first) first = false;
      else value = binary('+', value, stride, vm);
      return { done: false, value };
    }, vm);
  });
  iteratorFunction('repeat', (args, kwargs, vm) => {
    const [value, times] = namedArguments('repeat', args, kwargs, ['object', 'times'], 1);
    let remaining = times === undefined ? null : integer(times);
    return lazyIterator(() => {
      if (remaining !== null) {
        if (remaining <= 0n) return { done: true };
        remaining--;
      }
      return { done: false, value };
    }, vm);
  });
  iteratorFunction('chain', (args, kwargs, vm) => {
    onlyKeywords(kwargs, []);
    let index = 0, source = null;
    return lazyIterator(() => {
      while (true) {
        if (source === null) {
          if (index === args.length) return { done: true };
          source = iterate(args[index++], vm);
        }
        const item = source.next();
        if (!item.done) return item;
        source = null;
      }
    }, vm);
  });
  iteratorFunction('islice', (args, kwargs, vm) => {
    count(args, 2, 4, kwargs);
    const start = args.length === 2 || args[1] === null ? 0n : integer(args[1]);
    const stopValue = args.length === 2 ? args[1] : args[2];
    const stop = stopValue === null ? null : integer(stopValue);
    const step = args.length < 4 || args[3] === null ? 1n : integer(args[3]);
    if (start < 0n || stop !== null && stop < 0n || step <= 0n) fail('ValueError', 'islice cần chỉ số không âm và bước dương.');
    const source = iterate(args[0], vm);
    let consumed = 0n, nextIndex = start;
    return lazyIterator(() => {
      // Even an empty slice drains through start; a finished stepped slice drains to stop.
      const target = stop === null || nextIndex < stop ? nextIndex : start > stop ? start : stop;
      while (consumed < target) {
        const item = source.next();
        if (item.done) return item;
        consumed++;
      }
      if (stop !== null && nextIndex >= stop) return { done: true };
      const item = source.next();
      if (item.done) return item;
      consumed++;
      nextIndex += step;
      return item;
    }, vm);
  });
  for (const name of ['takewhile', 'dropwhile']) iteratorFunction(name, (args, kwargs, vm) => {
    count(args, 2, 2, kwargs);
    const source = iterate(args[1], vm);
    let dropping = name === 'dropwhile';
    return lazyIterator(() => {
      while (true) {
        const item = source.next();
        if (item.done || name === 'dropwhile' && !dropping) return item;
        const matches = truthy(vm.call(args[0], [item.value]), vm);
        if (name === 'takewhile') return matches ? item : { done: true };
        if (!matches) { dropping = false; return item; }
      }
    }, vm);
  });
  iteratorFunction('accumulate', (args, kwargs, vm) => {
    const [value, func = null] = namedArguments('accumulate', args, kwargs, ['iterable', 'func'], 1, ['initial']);
    const source = iterate(value, vm);
    let total = option(kwargs, 'initial', null);
    let initialized = total !== null, pendingInitial = initialized;
    return lazyIterator(() => {
      if (pendingInitial) { pendingInitial = false; return { done: false, value: total }; }
      const item = source.next();
      if (item.done) return item;
      if (!initialized) { total = item.value; initialized = true; }
      else total = func === null ? binary('+', total, item.value, vm) : vm.call(func, [total, item.value]);
      return { done: false, value: total };
    }, vm);
  });
  const functools = new Map([
    ['reduce', Object.assign(native('functools.reduce', (args, kwargs, vm) => {
      count(args, 2, 3, kwargs);
      const fn = args[0];
      const it = iterate(args[1], vm);
      let acc;
      if (args.length === 3) {
        acc = args[2];
      } else {
        const first = it.next();
        if (first.done) fail('TypeError', 'reduce() of empty iterable with no initial value.');
        acc = first.value;
      }
      while (true) {
        const item = it.next();
        if (item.done) break;
        acc = vm.call(fn, [acc, item.value]);
      }
      return acc;
    }), { _kynHofKind: 'reduce' })],
    ['partial', native('functools.partial', (args, kwargs, vm) => {
      if (args.length < 1) fail('TypeError', 'partial() requires at least 1 argument.');
      const fn = args[0];
      const boundArgs = args.slice(1);
      const boundKwargs = new Map(kwargs);
      const pfn = native('functools.partial_fn', (callArgs, callKwargs, callVm) => {
        const mergedKw = new Map(boundKwargs);
        for (const [k, v] of callKwargs) mergedKw.set(k, v);
        return (callVm || vm).call(fn, [...boundArgs, ...callArgs], mergedKw);
      });
      pfn._kynPartial = { fn, boundArgs, boundKwargs };
      return pfn;
    })],
  ]);

  const collectNumbers = (iterable, vm) => {
    const out = [];
    const it = iterate(iterable, vm);
    while (true) {
      const item = it.next();
      if (item.done) break;
      out.push(number(item.value));
      if (out.length > COLLECTION_LIMIT) fail('ResourceError', 'Input exceeds collection limit.');
    }
    if (!out.length) fail('ValueError', 'statistics requires at least one data point.');
    return out;
  };

  const statistics = new Map([
    ['mean', native('statistics.mean', (args, kwargs, vm) => {
      count(args, 1, 1, kwargs);
      const nums = collectNumbers(args[0], vm);
      return nums.reduce((a, b) => a + b, 0) / nums.length;
    })],
    ['median', native('statistics.median', (args, kwargs, vm) => {
      count(args, 1, 1, kwargs);
      const nums = collectNumbers(args[0], vm).sort((a, b) => a - b);
      const mid = Math.floor(nums.length / 2);
      return nums.length % 2 === 1 ? nums[mid] : (nums[mid - 1] + nums[mid]) / 2;
    })],
    ['variance', native('statistics.variance', (args, kwargs, vm) => {
      count(args, 1, 1, kwargs);
      const nums = collectNumbers(args[0], vm);
      if (nums.length < 2) fail('ValueError', 'variance requires at least two data points.');
      const mu = nums.reduce((a, b) => a + b, 0) / nums.length;
      return nums.reduce((acc, x) => acc + (x - mu) ** 2, 0) / (nums.length - 1);
    })],
    ['stdev', native('statistics.stdev', (args, kwargs, vm) => {
      count(args, 1, 1, kwargs);
      const nums = collectNumbers(args[0], vm);
      if (nums.length < 2) fail('ValueError', 'stdev requires at least two data points.');
      const mu = nums.reduce((a, b) => a + b, 0) / nums.length;
      return Math.sqrt(nums.reduce((acc, x) => acc + (x - mu) ** 2, 0) / (nums.length - 1));
    })],
  ]);

  const collections = new Map([
    ['Counter', native('collections.Counter', (args, kwargs, vm) => {
      count(args, 0, 1, kwargs);
      const counts = new Map();
      if (args.length === 1) {
        const it = iterate(args[0], vm);
        while (true) {
          const item = it.next();
          if (item.done) break;
          const k = item.value;
          let prev = 0n;
          for (const [ek, ev] of counts.entries()) {
            if (ek === k) { prev = ev; break; }
          }
          dictSet(counts, k, prev + 1n);
        }
      }
      return counts;
    })],
  ]);

  let prngState = null;
  const nextRand = () => {
    if (prngState === null) return Math.random();
    prngState = (prngState + 0x6D2B79F5) >>> 0;
    let t = Math.imul(prngState ^ (prngState >>> 15), 1 | prngState);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const randomMod = new Map([
    ['seed', native('random.seed', (args, kwargs) => {
      count(args, 0, 1, kwargs);
      if (args.length === 0 || args[0] === null) {
        prngState = null;
      } else {
        const s = typeof args[0] === 'bigint' ? Number(args[0] & 0xffffffffn) : (Math.trunc(number(args[0])) >>> 0);
        prngState = s >>> 0;
      }
      return null;
    })],
    ['random', native('random.random', (args, kwargs) => {
      count(args, 0, 0, kwargs);
      return nextRand();
    })],
    ['randint', native('random.randint', (args, kwargs) => {
      count(args, 2, 2, kwargs);
      const a = Math.trunc(number(args[0]));
      const b = Math.trunc(number(args[1]));
      if (a > b) fail('ValueError', 'empty range for randint()');
      const span = b - a + 1;
      return BigInt(a + Math.floor(nextRand() * span));
    })],
    ['choice', native('random.choice', (args, kwargs) => {
      count(args, 1, 1, kwargs);
      const seq = args[0];
      const items = typeof seq === 'string' ? [...seq] : Array.isArray(seq) ? seq : fail('TypeError', 'choice() requires a sequence.');
      if (!items.length) fail('IndexError', 'Cannot choose from an empty sequence.');
      return items[Math.floor(nextRand() * items.length)];
    })],
    ['shuffle', native('random.shuffle', (args, kwargs) => {
      count(args, 1, 1, kwargs);
      const arr = args[0];
      if (!Array.isArray(arr)) fail('TypeError', 'shuffle() requires a mutable list.');
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(nextRand() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
      return null;
    })],
    ['sample', native('random.sample', (args, kwargs) => {
      count(args, 2, 2, kwargs);
      const seq = args[0];
      const k = Math.trunc(number(args[1]));
      const items = typeof seq === 'string' ? [...seq] : Array.isArray(seq) ? [...seq] : fail('TypeError', 'sample() requires a sequence.');
      if (k < 0 || k > items.length) fail('ValueError', 'Sample larger than population or is negative.');
      for (let i = 0; i < k; i++) {
        const j = i + Math.floor(nextRand() * (items.length - i));
        [items[i], items[j]] = [items[j], items[i]];
      }
      return items.slice(0, k);
    })],
  ]);

  const baseModules = new Map([
    ['math', math], ['toán', math],
    ['json', json],
    ['time', time], ['thời_gian', time],
    ['path', paths], ['đường_dẫn', paths],
    ['fs', fsMod],
    ['itertools', itertools],
    ['functools', functools],
    ['statistics', statistics], ['thống_kê', statistics],
    ['collections', collections], ['bộ_sưu_tập', collections],
    ['random', randomMod], ['ngẫu_nhiên', randomMod],
  ]);
  const extModules = createExtendedStdlib({ fail, native, number, text, truthy, markModule });
  for (const [k, v] of extModules) baseModules.set(k, v);
  if (baseModules.has('re')) baseModules.set('biểu_thức', baseModules.get('re'));
  return baseModules;
}
