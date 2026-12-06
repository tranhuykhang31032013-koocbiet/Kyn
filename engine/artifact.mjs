const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
let createHash = typeof require === 'function' ? require('node:crypto').createHash : (isNode ? globalThis.process?.getBuiltinModule?.('node:crypto')?.createHash ?? null : null);
let types = typeof require === 'function' ? require('node:util').types : (isNode ? globalThis.process?.getBuiltinModule?.('node:util')?.types ?? null : null);
if (isNode && (!createHash || !types)) {
  import('node:crypto').then((m) => { createHash = m.createHash; }).catch(() => {});
  import('node:util').then((m) => { types = m.types; }).catch(() => {});
}
import { BYTECODE_VERSION, OPCODES, VERSION } from './protocol.mjs';
import { KynError } from './diagnostics.mjs';

const MAX_NODES = 2_000_000;
const MAX_DEPTH = 128;
const MAX_COUNT = 1_000_000;
const MAX_BYTES = 64 * 1024 * 1024;
const VALID_OPS = new Set(OPCODES);
const JUMPS = new Set(['JUMP', 'JUMP_IF_FALSE', 'JUMP_IF_TRUE', 'JUMP_IF_NOT_NULL', 'FOR_NEXT']);
const INPLACE_OPS = new Set(['+', '-', '*', '/', '//', '%', '**', '@', '&', '|', '^', '<<', '>>']);
const BINARY_OPS = new Set([...INPLACE_OPS, 'and', 'or', '|>', '..', '..=']);
const UNARY_OPS = new Set(['+', '-', '~', 'not']);
const COMPARE_OPS = new Set(['==', '!=', '<', '<=', '>', '>=', 'in', 'not in', 'is', 'is not']);
const IDENTIFIER = /^[\p{ID_Start}_][\p{ID_Continue}_]*$/u;
const INTERNAL_NAME = /^\u0000kyn:[a-zA-Z][a-zA-Z0-9_-]*:[0-9]+$/u;
const FLOAT_TAGS = new Map([['NaN', NaN], ['Infinity', Infinity], ['-Infinity', -Infinity], ['-0', -0]]);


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

function fail(message, span = null) { throw new KynError('E_BYTECODE', message, span); }
function bytecodeErrors(action) {
  try { return action(); }
  catch (error) {
    if (error instanceof KynError) throw error;
    fail('Cấu trúc bytecode không hợp lệ.');
  }
}

// Read data descriptors only; accessors and host hooks must never run here.
function inspectData(root) {
  let nodes = 0;
  const active = new Set();
  function walk(value, depth) {
    if (++nodes > MAX_NODES || depth > MAX_DEPTH) fail('Bytecode vượt giới hạn cấu trúc.');
    if (value === null || ['undefined', 'boolean', 'number', 'bigint', 'string'].includes(typeof value)) return;
    if (typeof value !== 'object' || Boolean(types?.isProxy(value))) fail('Bytecode chỉ được chứa dữ liệu thuần.');
    if (active.has(value)) fail('Bytecode có chu trình.');
    const array = Array.isArray(value);
    const prototype = Object.getPrototypeOf(value);
    if (array ? prototype !== Array.prototype : prototype !== Object.prototype && prototype !== null) fail('Đối tượng bytecode không hợp lệ.');
    if (array && value.length > MAX_NODES) fail('Bytecode vượt giới hạn cấu trúc.');
    active.add(value);
    try {
      const keys = Reflect.ownKeys(value);
      if (keys.length > MAX_NODES - nodes + 1) fail('Bytecode vượt giới hạn cấu trúc.');
      if (array && keys.length !== value.length + 1) fail('Mảng bytecode phải liên tục.');
      for (const key of keys) {
        if (array && key === 'length') continue;
        if (typeof key !== 'string' || array && !/^(?:0|[1-9][0-9]*)$/u.test(key)) fail('Thuộc tính bytecode không hợp lệ.');
        const property = Object.getOwnPropertyDescriptor(value, key);
        if (!Object.hasOwn(property, 'value') || !property.enumerable) fail('Bytecode không được chứa accessor hoặc thuộc tính ẩn.');
        walk(property.value, depth + 1);
      }
    } finally { active.delete(value); }
  }
  walk(root, 0);
}

function record(value, required, optional = []) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) fail('Mô tả toán hạng bytecode phải là đối tượng.');
  const allowed = new Set([...required, ...optional]);
  if (required.some(key => !Object.hasOwn(value, key)) || Object.keys(value).some(key => !allowed.has(key))) fail('Các trường mô tả bytecode không hợp lệ.');
}
function list(value, nonempty = false) {
  if (!Array.isArray(value) || value.length > MAX_COUNT || nonempty && !value.length) fail('Danh sách toán hạng bytecode không hợp lệ.');
}
function name(value) {
  if (typeof value !== 'string' || !IDENTIFIER.test(value) && !INTERNAL_NAME.test(value)) fail('Tên toán hạng bytecode không hợp lệ.');
}
function text(value) { if (typeof value !== 'string') fail('Toán hạng bytecode phải là chuỗi.'); }
function count(value, maximum = MAX_COUNT) {
  if (!Number.isSafeInteger(value) || value < 0 || Object.is(value, -0) || value > maximum) fail('Kích thước hoặc địa chỉ bytecode không hợp lệ.');
}
function flag(value) { if (typeof value !== 'boolean') fail('Cờ toán hạng bytecode không hợp lệ.'); }
function optionalName(value) { if (value !== null && value !== undefined) name(value); }
function pattern(value) {
  if (typeof value === 'string') name(value);
  else { list(value); value.forEach(pattern); }
}
function scope(value) {
  record(value, [], ['locals', 'globals', 'nonlocals', 'definingClass']);
  for (const field of ['locals', 'globals', 'nonlocals']) if (Object.hasOwn(value, field)) {
    list(value[field]); value[field].forEach(name);
  }
  if (Object.hasOwn(value, 'definingClass')) flag(value.definingClass);
}
function span(value) {
  if (value === null || value === undefined) return;
  record(value, [], ['filename', 'line', 'column', 'endLine', 'endColumn', 'offset', 'endOffset']);
  if (Object.hasOwn(value, 'filename')) text(value.filename);
  for (const field of ['line', 'column', 'endLine', 'endColumn', 'offset', 'endOffset']) if (Object.hasOwn(value, field)) {
    count(value[field], Number.MAX_SAFE_INTEGER);
    if (!field.includes('Offset') && field !== 'offset' && value[field] === 0) fail('Vị trí bytecode không hợp lệ.');
  }
}
function noOperand(value) { if (value !== null && value !== undefined) fail('Opcode không nhận toán hạng.'); }

function callDescriptors(args) {
  list(args);
  const keywords = new Set();
  let keywordSeen = false, kwstarSeen = false;
  for (const arg of args) {
    record(arg, ['kind'], arg.kind === 'keyword' ? ['name'] : []);
    switch (arg.kind) {
      case 'positional':
        if (keywordSeen || kwstarSeen) fail('Đối số vị trí đứng sau đối số theo tên.');
        break;
      case 'star': if (kwstarSeen) fail('*args đứng sau **kwargs.'); break;
      case 'keyword':
        name(arg.name);
        if (keywords.has(arg.name)) fail('Đối số theo tên bị trùng.');
        keywords.add(arg.name); keywordSeen = true;
        break;
      case 'kwstar': kwstarSeen = true; break;
      default: fail('Loại đối số CALL không hợp lệ.');
    }
  }
}

function parameters(params) {
  list(params);
  const names = new Set();
  let positionalSeen = false, keywordOnly = false, varargSeen = false, kwargSeen = false, defaultSeen = false, defaults = 0;
  for (const param of params) {
    record(param, ['name', 'kind'], ['hasDefault']);
    name(param.name);
    if (names.has(param.name) || kwargSeen) fail('Tham số bị trùng hoặc đứng sau **kwargs.');
    names.add(param.name);
    if (Object.hasOwn(param, 'hasDefault')) flag(param.hasDefault);
    const hasDefault = param.hasDefault === true;
    switch (param.kind) {
      case 'posonly': case 'positional':
        if (keywordOnly || param.kind === 'posonly' && positionalSeen) fail('Thứ tự tham số vị trí không hợp lệ.');
        if (param.kind === 'positional') positionalSeen = true;
        if (!hasDefault && defaultSeen) fail('Tham số bắt buộc đứng sau tham số mặc định.');
        defaultSeen ||= hasDefault;
        break;
      case 'keyword': keywordOnly = true; break;
      // Legacy VM descriptors may put vararg after keyword-only parameters.
      case 'vararg':
        if (varargSeen || hasDefault) fail('Tham số *args không hợp lệ.');
        varargSeen = true; keywordOnly = true;
        break;
      case 'kwarg':
        if (hasDefault) fail('Tham số **kwargs không được có mặc định.');
        kwargSeen = true; keywordOnly = true;
        break;
      default: fail('Loại tham số hàm không hợp lệ.');
    }
    if (hasDefault) defaults++;
  }
  return defaults;
}

function importDescriptor(arg) {
  record(arg, ['module', 'names'], ['level', 'alias']);
  text(arg.module);
  const level = arg.level ?? 0;
  if (Object.hasOwn(arg, 'level')) count(arg.level);
  if (arg.module === '') {
    if (!level || arg.names === null) fail('Tên mô-đun rỗng không hợp lệ.');
  } else if (!arg.module.split('.').every(part => IDENTIFIER.test(part))) fail('Tên mô-đun không hợp lệ.');
  optionalName(arg.alias);
  if (arg.names === null) {
    if (level !== 0) fail('import trực tiếp không được có mức tương đối.');
    return;
  }
  if (arg.alias !== null && arg.alias !== undefined) fail('from import không nhận alias mô-đun.');
  list(arg.names, true);
  for (const item of arg.names) {
    record(item, ['name'], ['alias']);
    optionalName(item.alias);
    if (item.name === '*') {
      if (arg.names.length !== 1 || item.alias !== null && item.alias !== undefined) fail('import * không hợp lệ.');
    } else name(item.name);
  }
}

// Unequal heights at a shared PC detect unsafe joins and stack-growing loops.
function checkStack(instructions, effects) {
  const heights = new Map([[0, 0]]), work = [0];
  const enqueue = (pc, height) => {
    if (height > MAX_NODES) fail('Ngăn xếp bytecode vượt giới hạn.');
    if (heights.has(pc)) {
      if (heights.get(pc) !== height) fail('Chiều cao ngăn xếp bytecode không nhất quán.', instructions[pc]?.span);
    } else { heights.set(pc, height); work.push(pc); }
  };
  for (let index = 0; index < work.length; index++) {
    const pc = work[index];
    if (pc === instructions.length) continue;
    const instruction = instructions[pc], height = heights.get(pc);
    const [required, produced] = effects[pc];
    if (height < required) fail('Ngăn xếp bytecode bị thiếu toán hạng.', instruction.span);
    const nextHeight = height - required + produced;
    if (instruction.op === 'RETURN' || instruction.op === 'HALT' || instruction.op === 'RAISE') continue;
    if (instruction.op === 'FOR_NEXT') {
      enqueue(instruction.arg, height - 1);
      enqueue(pc + 1, height + 1);
    } else if (instruction.op === 'JUMP') enqueue(instruction.arg, nextHeight);
    else {
      if (JUMPS.has(instruction.op)) enqueue(instruction.arg, nextHeight);
      enqueue(pc + 1, nextHeight);
    }
  }
}

export function validateChunk(code) {
  return bytecodeErrors(() => {
    inspectData(code);
    const checked = new Set();
    function chunk(value) {
      record(value, ['version', 'name', 'filename', 'instructions'], ['scope', 'locals', 'globals', 'nonlocals', 'definingClass']);
      if (value.version !== BYTECODE_VERSION) fail('Phiên bản bytecode không hợp lệ.');
      text(value.name); text(value.filename);
      if (!Array.isArray(value.instructions)) fail('Danh sách lệnh bytecode không hợp lệ.');
      for (const field of ['locals', 'globals', 'nonlocals']) if (Object.hasOwn(value, field)) {
        list(value[field]); value[field].forEach(name);
      }
      if (Object.hasOwn(value, 'scope')) scope(value.scope);
      if (Object.hasOwn(value, 'definingClass')) flag(value.definingClass);
      if (checked.has(value)) return;
      checked.add(value);
      const effects = value.instructions.map(instruction => {
        record(instruction, ['op'], ['arg', 'span']);
        span(instruction.span);
        const { op, arg } = instruction;
        if (!VALID_OPS.has(op)) fail('Opcode không hợp lệ.', instruction.span);
        if (JUMPS.has(op)) {
          count(arg, value.instructions.length);
          return [op === 'JUMP' ? 0 : 1, 0];
        }
        switch (op) {
          case 'CONST':
            if (arg !== null && !['boolean', 'bigint', 'number', 'string'].includes(typeof arg)) fail('CONST chỉ nhận giá trị vô hướng.');
            if (typeof arg === 'bigint' && arg.toString().length > MAX_COUNT) fail('Số nguyên bytecode quá lớn.');
            return [0, 1];
          case 'LOAD': name(arg); return [0, 1];
          case 'STORE': case 'DECLARE_CONST': case 'STORE_GLOBAL': case 'STORE_NONLOCAL': name(arg); return [1, 0];
          case 'DELETE': case 'DELETE_GLOBAL': case 'DELETE_NONLOCAL': name(arg); return [0, 0];
          case 'GET_ATTR':
            if (typeof arg === 'string') name(arg);
            else { record(arg, ['name'], ['optional']); name(arg.name); if (Object.hasOwn(arg, 'optional')) flag(arg.optional); }
            return [1, 1];
          case 'SET_ATTR':
            if (typeof arg === 'string') name(arg);
            else { record(arg, ['name']); name(arg.name); }
            return [2, 0];
          case 'DELETE_ATTR': name(arg); return [1, 0];
          case 'GET_ITEM':
            if (arg !== null && arg !== undefined) { record(arg, ['optional']); flag(arg.optional); }
            return [2, 1];
          case 'BINARY': case 'INPLACE': case 'UNARY': case 'COMPARE': {
            const operators = op === 'BINARY' ? BINARY_OPS : op === 'INPLACE' ? INPLACE_OPS : op === 'UNARY' ? UNARY_OPS : COMPARE_OPS;
            if (!operators.has(arg)) fail('Toán tử bytecode không hợp lệ.');
            return [op === 'UNARY' ? 1 : 2, 1];
          }
          case 'UNPACK_STARRED': return [1, 1];
          case 'BUILD_LIST': case 'BUILD_TUPLE': case 'BUILD_SET': case 'BUILD_DICT':
            count(arg); return [arg * (op === 'BUILD_DICT' ? 2 : 1), 1];
          case 'UNPACK': count(arg); return [1, arg];
          case 'UNPACK_STAR': record(arg, ['before', 'after']); count(arg.before); count(arg.after); return [1, arg.before + 1 + arg.after];
          case 'YIELD': case 'AWAIT': return [1, 1];
          case 'CALL': callDescriptors(arg); return [arg.length + 1, 1];
          case 'MAKE_FUNCTION': {
            record(arg, ['name', 'params', 'code'], ['isGenerator', 'isAsync']);
            text(arg.name); if (!arg.name.length) fail('Tên hàm không hợp lệ.');
            const defaults = parameters(arg.params);
            chunk(arg.code);
            return [defaults, 1];
          }
          case 'BUILD_CLASS':
            record(arg, ['name', 'code', 'baseCount'], ['hasMetaclass']); name(arg.name); count(arg.baseCount); chunk(arg.code);
            return [arg.baseCount + (arg.hasMetaclass ? 1 : 0), 1];
          case 'TRY':
            record(arg, ['body'], ['handlers', 'elseCode', 'finallyCode']); chunk(arg.body);
            if (Object.hasOwn(arg, 'handlers')) {
              list(arg.handlers);
              arg.handlers.forEach((handler, index) => {
                record(handler, ['type', 'body'], ['name']); optionalName(handler.name);
                if (handler.type === null) {
                  if (index !== arg.handlers.length - 1) fail('except không kiểu phải đứng cuối.');
                } else chunk(handler.type);
                chunk(handler.body);
              });
            }
            for (const field of ['elseCode', 'finallyCode']) if (arg[field] !== null && arg[field] !== undefined) chunk(arg[field]);
            return [0, 0];
          case 'WITH':
            record(arg, ['items', 'body']); list(arg.items, true);
            for (const item of arg.items) {
              record(item, ['context'], ['target']); chunk(item.context);
              if (item.target !== null && item.target !== undefined) pattern(item.target);
            }
            chunk(arg.body); return [0, 0];
          case 'IMPORT': importDescriptor(arg); return [0, 0];
          case 'COMPREHENSION':
            record(arg, ['kind', 'element', 'clauses'], ['key']);
            if (!['list', 'set', 'dict'].includes(arg.kind)) fail('Loại comprehension không hợp lệ.');
            chunk(arg.element);
            if (arg.kind === 'dict') chunk(arg.key);
            else if (arg.key !== null && arg.key !== undefined) fail('Comprehension không phải dict không nhận key.');
            list(arg.clauses, true);
            for (const clause of arg.clauses) {
              record(clause, ['target', 'iter'], ['filters']); pattern(clause.target); chunk(clause.iter);
              if (Object.hasOwn(clause, 'filters')) { list(clause.filters); clause.filters.forEach(chunk); }
            }
            return [0, 1];
          case 'FORMAT':
            list(arg);
            for (const part of arg) {
              if (part && Object.hasOwn(part, 'text')) { record(part, ['text']); text(part.text); }
              else {
                record(part, ['code'], ['conversion', 'spec']); chunk(part.code);
                if (part.conversion !== null && part.conversion !== undefined && !['s', 'r'].includes(part.conversion)) fail('Chuyển đổi FORMAT không hợp lệ.');
                if (Object.hasOwn(part, 'spec')) text(part.spec);
              }
            }
            return [0, 1];
          case 'DEFER': chunk(arg); return [0, 0];
          case 'ASSERT':
            if (typeof arg !== 'boolean') { record(arg, ['hasMessage']); flag(arg.hasMessage); }
            return [typeof arg === 'boolean' ? arg ? 2 : 1 : arg.hasMessage ? 2 : 1, 0];
          case 'RAISE': if (![0, 1, 2].includes(arg) || Object.is(arg, -0)) fail('Toán hạng RAISE không hợp lệ.'); return [arg, 0];
          default: {
            noOperand(arg);
            switch (op) {
              case 'POP': case 'RETURN': return [1, 0];
              case 'DUP': return [1, 2];
              case 'ROT2': return [2, 2];
              case 'ITER': return [1, 1];
              case 'GET_SLICE': return [4, 1];
              case 'SET_ITEM': return [3, 0];
              case 'SET_SLICE': return [5, 0];
              case 'DELETE_ITEM': return [2, 0];
              case 'DELETE_SLICE': return [4, 0];
              case 'HALT': return [0, 0];
              default: fail('Opcode chưa có lược đồ kiểm tra.');
            }
          }
        }
      });
      checkStack(value.instructions, effects);
    }
    chunk(code);
    return code;
  });
}

export function serializeArtifact(code, source = '') {
  return bytecodeErrors(() => {
    validateChunk(code);
    text(source);
    const serialized = JSON.stringify({
      magic: 'KYN', version: BYTECODE_VERSION, engine: VERSION,
      sourceHash: sha256Hex(source), chunk: code,
    }, (_key, value) => {
      if (typeof value === 'bigint') return { $kynInteger: value.toString() };
      if (typeof value === 'number' && (!Number.isFinite(value) || Object.is(value, -0))) {
        return { $kynFloat: Object.is(value, -0) ? '-0' : String(value) };
      }
      return value;
    }, 2) + '\n';
    const byteLen = typeof Buffer !== 'undefined' ? Buffer.byteLength(serialized, 'utf8') : new TextEncoder().encode(serialized).length;
    if (byteLen > MAX_BYTES) fail('Tệp bytecode quá lớn.');
    return serialized;
  });
}

// Only canonical, single-field tags encode values JSON cannot preserve.
function decodeNumbers(value) {
  if (typeof value === 'number' && (!Number.isFinite(value) || Object.is(value, -0))) fail('Số float đặc biệt phải dùng thẻ bytecode.');
  if (!value || typeof value !== 'object') return value;
  if (Object.hasOwn(value, '$kynInteger') || Object.hasOwn(value, '$kynFloat')) {
    if (Object.keys(value).length !== 1) fail('Thẻ số bytecode không hợp lệ.');
    if (Object.hasOwn(value, '$kynInteger')) {
      const integer = value.$kynInteger;
      if (typeof integer !== 'string' || integer.length > MAX_COUNT || !/^(?:0|-?[1-9][0-9]*)$/u.test(integer)) fail('Thẻ số nguyên bytecode không hợp lệ.');
      return BigInt(integer);
    }
    if (typeof value.$kynFloat !== 'string' || !FLOAT_TAGS.has(value.$kynFloat)) fail('Thẻ float bytecode không hợp lệ.');
    return FLOAT_TAGS.get(value.$kynFloat);
  }
  for (const key of Object.keys(value)) value[key] = decodeNumbers(value[key]);
  return value;
}

export function deserializeArtifact(serialized) {
  return bytecodeErrors(() => {
    const byteLen = typeof serialized === 'string' ? (typeof Buffer !== 'undefined' ? Buffer.byteLength(serialized, 'utf8') : new TextEncoder().encode(serialized).length) : 0;
    if (typeof serialized !== 'string' || byteLen > MAX_BYTES) fail('Tệp bytecode quá lớn hoặc không hợp lệ.');
    let artifact;
    try { artifact = JSON.parse(serialized); }
    catch { fail('Không đọc được JSON bytecode.'); }
    inspectData(artifact);
    record(artifact, ['magic', 'version', 'engine', 'sourceHash', 'chunk']);
    if (artifact.magic !== 'KYN' || artifact.version !== BYTECODE_VERSION || artifact.engine !== VERSION || typeof artifact.sourceHash !== 'string' || !/^[a-f0-9]{64}$/u.test(artifact.sourceHash)) fail('Tệp không phải bytecode Kyn tương thích.');
    return validateChunk(decodeNumbers(artifact.chunk));
  });
}
