import { parse } from './parser.mjs';
import { KynError } from './diagnostics.mjs';
import { t } from './i18n.mjs';

const VALTYPE_I32 = 0x7f;
const VALTYPE_I64 = 0x7e;
const VALTYPE_F64 = 0x7c;
const VOID_BLOCK = 0x40;

const INT64_MIN = -9223372036854775808n;
const INT64_MAX = 9223372036854775807n;

const OP = {
  UNREACHABLE: 0x00,
  NOP: 0x01,
  BLOCK: 0x02,
  LOOP: 0x03,
  IF: 0x04,
  ELSE: 0x05,
  END: 0x0b,
  BR: 0x0c,
  BR_IF: 0x0d,
  RETURN: 0x0f,
  CALL: 0x10,
  DROP: 0x1a,
  LOCAL_GET: 0x20,
  LOCAL_SET: 0x21,
  LOCAL_TEE: 0x22,
  GLOBAL_GET: 0x23,
  GLOBAL_SET: 0x24,
  I32_LOAD: 0x28,
  I32_STORE: 0x36,
  I32_CONST: 0x41,
  I64_CONST: 0x42,
  F64_CONST: 0x44,
  I32_EQZ: 0x45,
  I32_EQ: 0x46,
  I32_NE: 0x47,
  I32_LT_S: 0x48,
  I32_GT_S: 0x4a,
  I32_LE_S: 0x4c,
  I32_GE_S: 0x4e,
  I64_EQZ: 0x50,
  I64_EQ: 0x51,
  I64_NE: 0x52,
  I64_LT_S: 0x53,
  I64_GT_S: 0x55,
  I64_LE_S: 0x57,
  I64_GE_S: 0x59,
  F64_EQ: 0x61,
  F64_NE: 0x62,
  F64_LT: 0x63,
  F64_GT: 0x64,
  F64_LE: 0x65,
  F64_GE: 0x66,
  I32_ADD: 0x6a,
  I32_SUB: 0x6b,
  I32_MUL: 0x6c,
  I32_DIV_S: 0x6d,
  I32_REM_S: 0x6f,
  I32_AND: 0x71,
  I32_OR: 0x72,
  I32_XOR: 0x73,
  I32_SHL: 0x74,
  I32_SHR_S: 0x75,
  I64_ADD: 0x7c,
  I64_SUB: 0x7d,
  I64_MUL: 0x7e,
  I64_DIV_S: 0x7f,
  I64_REM_S: 0x81,
  I64_AND: 0x83,
  I64_OR: 0x84,
  I64_XOR: 0x85,
  I64_SHL: 0x86,
  I64_SHR_S: 0x87,
  F64_ABS: 0x99,
  F64_NEG: 0x9a,
  F64_CEIL: 0x9b,
  F64_FLOOR: 0x9c,
  F64_TRUNC: 0x9d,
  F64_SQRT: 0x9f,
  F64_ADD: 0xa0,
  F64_SUB: 0xa1,
  F64_MUL: 0xa2,
  F64_DIV: 0xa3,
  F64_MIN: 0xa4,
  F64_MAX: 0xa5,
  I32_WRAP_I64: 0xa7,
  I32_TRUNC_F64_S: 0xaa,
  I64_EXTEND_I32_S: 0xac,
  I64_TRUNC_F64_S: 0xb0,
  F64_CONVERT_I32_S: 0xb7,
  F64_CONVERT_I64_S: 0xb9,
};

function uleb128(value) {
  const out = [];
  let v = value >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) byte |= 0x80;
    out.push(byte);
  } while (v !== 0);
  return out;
}

function sleb128(value) {
  const out = [];
  let v = value | 0;
  let more = true;
  while (more) {
    let byte = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (byte & 0x40) === 0) || (v === -1 && (byte & 0x40) !== 0)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    out.push(byte);
  }
  return out;
}

function sleb128BigInt(value) {
  let v = BigInt(value);
  const out = [];
  while (true) {
    const byte = Number(v & 0x7fn);
    v >>= 7n;
    if ((v === 0n && (byte & 0x40) === 0) || (v === -1n && (byte & 0x40) !== 0)) {
      out.push(byte);
      break;
    }
    out.push(byte | 0x80);
  }
  return out;
}

function f64Bytes(value) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, value, true);
  return [...new Uint8Array(buf)];
}

function encodeString(str) {
  const bytes = new TextEncoder().encode(str);
  return [...uleb128(bytes.length), ...bytes];
}

function encodeSection(id, payload) {
  return [id, ...uleb128(payload.length), ...payload];
}

const PRINT_NAMES = new Set(['print']);
const LEN_NAMES = new Set(['len', 'độ_dài']);

export function emitWasm(source, filename = '<wasm>', options = {}) {
  return emitWasmFromAst(parse(source, filename), filename, options).bytes;
}

export function emitWasmFromAst(ast, filename = '<wasm>', options = {}) {
  const offloadMode = Boolean(options?.offload);
  const VALTYPE_INT = offloadMode ? VALTYPE_I64 : VALTYPE_I32;

  const functions = [];
  const topLevelStmts = [];

  for (const stmt of ast.body) {
    if (stmt.type === 'Function') {
      functions.push(stmt);
    } else if (stmt.type !== 'Pass') {
      topLevelStmts.push(stmt);
    }
  }

  if (topLevelStmts.length > 0) {
    functions.push({
      type: 'Function',
      name: '__kyn_main',
      params: [],
      body: topLevelStmts,
      span: topLevelStmts[0].span,
      isSyntheticMain: true,
    });
  }

  if (functions.length === 0) {
    throw new KynError('E_WASM', t('wasm.empty_module'), ast.span);
  }

  const stringChunks = [];
  let memoryOffset = 0;
  const stringMap = new Map();
  const internString = (str) => {
    if (stringMap.has(str)) return stringMap.get(str);
    const bytes = new TextEncoder().encode(str);
    const entry = { ptr: memoryOffset, len: bytes.length };
    stringChunks.push(bytes);
    memoryOffset += bytes.length;
    stringMap.set(str, entry);
    return entry;
  };

  const IMPORT_COUNT = offloadMode ? 4 : 3;
  const GLOBAL_FUEL = 1;
  const GLOBAL_TRAP = 2;
  const funcIndexByName = new Map();
  const funcSigByName = new Map();

  const isFloatAnnotation = (ann) => {
    if (!ann) return false;
    const n = ann.name || '';
    return n === 'float' || n === 'số_thực';
  };

  const exprUsesFloat = (expr, localTypes) => {
    if (!expr) return false;
    switch (expr.type) {
      case 'Literal': return typeof expr.value === 'number';
      case 'Name': return localTypes.get(expr.name) === VALTYPE_F64;
      case 'Unary': return exprUsesFloat(expr.operand, localTypes);
      case 'Binary':
        return expr.op === '/' || exprUsesFloat(expr.left, localTypes) || exprUsesFloat(expr.right, localTypes);
      case 'Compare': return false;
      case 'Call': {
        const cn = expr.callee?.name;
        if (expr.callee?.type === 'Name') {
          if (cn === 'float' || cn === 'số_thực') return true;
          if ((cn === 'abs' || cn === 'trị_tuyệt_đối') && expr.args?.length === 1) {
            return exprUsesFloat(expr.args[0].value ?? expr.args[0], localTypes);
          }
          if ((cn === 'min' || cn === 'max') && expr.args?.length === 2) {
            return exprUsesFloat(expr.args[0].value ?? expr.args[0], localTypes)
              || exprUsesFloat(expr.args[1].value ?? expr.args[1], localTypes);
          }
          return funcSigByName.get(cn)?.ret === VALTYPE_F64;
        }
        if (expr.callee?.type === 'Attribute' && ['math', 'toán'].includes(expr.callee.target?.name)) {
          return ['sqrt', 'căn_bậc_hai', 'fabs'].includes(expr.callee.name);
        }
        return false;
      }
      default: return false;
    }
  };

  for (const fn of functions) {
    const localTypes = new Map();
    const paramTypes = (fn.params || []).map((p) => {
      if (p.kind !== 'positional') throw new KynError('E_WASM', t('wasm.pos_params_only'), p.span);
      const vt = isFloatAnnotation(p.annotation) ? VALTYPE_F64 : VALTYPE_INT;
      localTypes.set(p.name, vt);
      return vt;
    });
    let retType = isFloatAnnotation(fn.returnAnnotation) ? VALTYPE_F64 : VALTYPE_INT;
    const scanStmts = (stmts) => {
      for (const s of stmts || []) {
        if (s.type === 'Assign' && s.targets?.length === 1 && s.targets[0].type === 'Name') {
          if (exprUsesFloat(s.value, localTypes)) localTypes.set(s.targets[0].name, VALTYPE_F64);
        } else if (s.type === 'AugAssign' && s.target?.type === 'Name') {
          if (s.op === '/' || exprUsesFloat(s.value, localTypes)) localTypes.set(s.target.name, VALTYPE_F64);
        } else if (s.type === 'Return' && s.value) {
          if (exprUsesFloat(s.value, localTypes)) retType = VALTYPE_F64;
        } else if (s.type === 'If') {
          for (const br of s.branches || []) scanStmts(br.body);
          scanStmts(s.otherwise);
        } else if (s.type === 'While' || s.type === 'For') {
          scanStmts(s.body);
        }
      }
    };
    scanStmts(fn.body);
    funcSigByName.set(fn.name, { params: paramTypes, ret: retType, localTypes });
  }

  functions.forEach((fn, idx) => {
    funcIndexByName.set(fn.name, IMPORT_COUNT + idx);
  });

  const typeEntries = [
    [0x60, 0x01, VALTYPE_I32, 0x00],
    [0x60, 0x01, VALTYPE_F64, 0x00],
    [0x60, 0x02, VALTYPE_I32, VALTYPE_I32, 0x00],
  ];
  if (offloadMode) {
    typeEntries.push([0x60, 0x01, VALTYPE_I64, 0x00]);
  }
  const funcTypeIndices = [];
  for (const fn of functions) {
    const sig = funcSigByName.get(fn.name);
    const typeIdx = typeEntries.length;
    typeEntries.push([0x60, ...uleb128(sig.params.length), ...sig.params, 0x01, sig.ret]);
    funcTypeIndices.push(typeIdx);
  }
  const typeSection = [...uleb128(typeEntries.length), ...typeEntries.flat()];

  const importEntries = [
    [...encodeString('env'), ...encodeString('print_i32'), 0x00, ...uleb128(0)],
    [...encodeString('env'), ...encodeString('print_f64'), 0x00, ...uleb128(1)],
    [...encodeString('env'), ...encodeString('print_str'), 0x00, ...uleb128(2)],
  ];
  if (offloadMode) {
    importEntries.push([...encodeString('env'), ...encodeString('print_i64'), 0x00, ...uleb128(3)]);
  }
  const importSection = [...uleb128(importEntries.length), ...importEntries.flat()];
  const funcSection = [...uleb128(functions.length), ...funcTypeIndices.flatMap((idx) => uleb128(idx))];
  const memorySection = [0x01, 0x00, 0x04];

  const exportEntries = [
    [...encodeString('memory'), 0x02, ...uleb128(0)],
    ...functions.map((fn, idx) => [...encodeString(fn.name), 0x00, ...uleb128(IMPORT_COUNT + idx)]),
  ];
  if (offloadMode) {
    exportEntries.push([...encodeString('__kyn_fuel'), 0x03, ...uleb128(GLOBAL_FUEL)]);
    exportEntries.push([...encodeString('__kyn_trap'), 0x03, ...uleb128(GLOBAL_TRAP)]);
  }
  const exportSection = [...uleb128(exportEntries.length), ...exportEntries.flat()];

  const codeBodies = [];
  functions.forEach((fn) => {
    const sig = funcSigByName.get(fn.name);
    const paramNames = (fn.params || []).map((p) => p.name);
    const locals = new Map();
    const localValTypes = new Map();
    const localValTypesByIdx = new Map();
    paramNames.forEach((name, i) => {
      locals.set(name, i);
      localValTypes.set(name, sig.params[i]);
      localValTypesByIdx.set(i, sig.params[i]);
    });
    let nextLocal = paramNames.length;

    const ensureLocal = (name, valType = VALTYPE_INT) => {
      if (locals.has(name)) return locals.get(name);
      const inferred = sig.localTypes.get(name) ?? valType;
      const idx = nextLocal++;
      locals.set(name, idx);
      localValTypes.set(name, inferred);
      localValTypesByIdx.set(idx, inferred);
      return idx;
    };
    let tempSeq = 0;
    const freshTemp = (prefix, vt = VALTYPE_INT) => {
      const name = `__wasm_${prefix}_${tempSeq++}`;
      const idx = nextLocal++;
      locals.set(name, idx);
      localValTypes.set(name, vt);
      localValTypesByIdx.set(idx, vt);
      return idx;
    };

    const code = [];
    const loopStack = [];

    const emitTrapOverflow = () => {
      code.push(OP.I32_CONST, ...sleb128(2), OP.GLOBAL_SET, ...uleb128(GLOBAL_TRAP), OP.UNREACHABLE);
    };

    const emitConsumeFuel = () => {
      if (!offloadMode) return;
      const fuelTmp = freshTemp('fuel', VALTYPE_I64);
      code.push(
        OP.GLOBAL_GET, ...uleb128(GLOBAL_FUEL),
        OP.I64_CONST, ...sleb128BigInt(1n),
        OP.I64_SUB,
        OP.LOCAL_TEE, ...uleb128(fuelTmp),
        OP.GLOBAL_SET, ...uleb128(GLOBAL_FUEL),
        OP.LOCAL_GET, ...uleb128(fuelTmp),
        OP.I64_CONST, ...sleb128BigInt(0n),
        OP.I64_LE_S,
        OP.IF, VOID_BLOCK,
          OP.I32_CONST, ...sleb128(1),
          OP.GLOBAL_SET, ...uleb128(GLOBAL_TRAP),
          OP.UNREACHABLE,
        OP.END,
      );
    };

    const inferExprType = (expr) => {
      if (!expr) return VALTYPE_INT;
      switch (expr.type) {
        case 'Literal': return typeof expr.value === 'number' ? VALTYPE_F64 : VALTYPE_INT;
        case 'Name': return localValTypes.get(expr.name) ?? sig.localTypes.get(expr.name) ?? VALTYPE_INT;
        case 'Unary': return expr.op === 'not' ? VALTYPE_I32 : inferExprType(expr.operand);
        case 'Binary':
          if (expr.op === '*' && (expr.left?.type === 'List' || expr.right?.type === 'List')) return VALTYPE_I32;
          if (expr.op === '/') return VALTYPE_F64;
          return (inferExprType(expr.left) === VALTYPE_F64 || inferExprType(expr.right) === VALTYPE_F64)
            ? VALTYPE_F64 : VALTYPE_INT;
        case 'Compare':
        case 'Logical':
        case 'List':
          return VALTYPE_I32;
        case 'Subscript':
          return VALTYPE_INT;
        case 'Conditional':
          return (inferExprType(expr.consequent) === VALTYPE_F64 || inferExprType(expr.alternate) === VALTYPE_F64)
            ? VALTYPE_F64 : VALTYPE_INT;
        case 'Call': {
          const cn = expr.callee?.name;
          if (expr.callee?.type === 'Name') {
            if (LEN_NAMES.has(cn) || cn === 'int' || cn === 'số_nguyên') return VALTYPE_INT;
            if (cn === 'float' || cn === 'số_thực') return VALTYPE_F64;
            if ((cn === 'abs' || cn === 'trị_tuyệt_đối') && expr.args?.length === 1) {
              return inferExprType(expr.args[0].value ?? expr.args[0]);
            }
            if ((cn === 'min' || cn === 'max') && expr.args?.length === 2) {
              return (inferExprType(expr.args[0].value ?? expr.args[0]) === VALTYPE_F64
                || inferExprType(expr.args[1].value ?? expr.args[1]) === VALTYPE_F64)
                ? VALTYPE_F64 : VALTYPE_INT;
            }
            return funcSigByName.get(cn)?.ret ?? VALTYPE_INT;
          }
          if (expr.callee?.type === 'Attribute' && ['math', 'toán'].includes(expr.callee.target?.name)) {
            if (['sqrt', 'căn_bậc_hai', 'fabs'].includes(expr.callee.name)) return VALTYPE_F64;
            if (['floor', 'ceil', 'trunc', 'sàn', 'trần'].includes(expr.callee.name)) return VALTYPE_INT;
          }
          return VALTYPE_INT;
        }
        default:
          return VALTYPE_INT;
      }
    };

    const emitConvert = (actual, targetType) => {
      if (actual === targetType) return targetType;
      if (actual === VALTYPE_I32 && targetType === VALTYPE_I64) code.push(OP.I64_EXTEND_I32_S);
      else if (actual === VALTYPE_I64 && targetType === VALTYPE_I32) code.push(OP.I32_WRAP_I64);
      else if (actual === VALTYPE_I32 && targetType === VALTYPE_F64) code.push(OP.F64_CONVERT_I32_S);
      else if (actual === VALTYPE_I64 && targetType === VALTYPE_F64) code.push(OP.F64_CONVERT_I64_S);
      else if (actual === VALTYPE_F64 && targetType === VALTYPE_I32) code.push(OP.I32_TRUNC_F64_S);
      else if (actual === VALTYPE_F64 && targetType === VALTYPE_I64) code.push(OP.I64_TRUNC_F64_S);
      return targetType;
    };

    const emitAsType = (expr, targetType) => {
      const actual = emitExpr(expr);
      return emitConvert(actual, targetType);
    };

    const emitAsBoolI32 = (expr) => {
      const actual = emitExpr(expr);
      if (actual === VALTYPE_I32) return VALTYPE_I32;
      if (actual === VALTYPE_I64) {
        code.push(OP.I64_EQZ, OP.I32_EQZ);
        return VALTYPE_I32;
      }
      if (actual === VALTYPE_F64) {
        code.push(OP.F64_CONST, ...f64Bytes(0), OP.F64_NE);
        return VALTYPE_I32;
      }
      return VALTYPE_I32;
    };

    // Emits checked i64 binary op assuming both operands are already on stack as VALTYPE_I64
    const emitCheckedI64Bin = (op, span) => {
      if (op === '&') { code.push(OP.I64_AND); return; }
      if (op === '|') { code.push(OP.I64_OR); return; }
      if (op === '^') { code.push(OP.I64_XOR); return; }

      const ta = freshTemp('ta', VALTYPE_I64);
      const tb = freshTemp('tb', VALTYPE_I64);
      const tr = freshTemp('tr', VALTYPE_I64);

      if (op === '+') {
        code.push(
          OP.LOCAL_SET, ...uleb128(tb),
          OP.LOCAL_SET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb),
          OP.I64_ADD,
          OP.LOCAL_SET, ...uleb128(tr),
          // overflow if ((ta ^ tr) & (tb ^ tr)) < 0
          OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tr), OP.I64_XOR,
          OP.LOCAL_GET, ...uleb128(tb), OP.LOCAL_GET, ...uleb128(tr), OP.I64_XOR,
          OP.I64_AND,
          OP.I64_CONST, ...sleb128BigInt(0n),
          OP.I64_LT_S,
          OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(OP.END, OP.LOCAL_GET, ...uleb128(tr));
        return;
      }

      if (op === '-') {
        code.push(
          OP.LOCAL_SET, ...uleb128(tb),
          OP.LOCAL_SET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb),
          OP.I64_SUB,
          OP.LOCAL_SET, ...uleb128(tr),
          // overflow if ((ta ^ tb) & (ta ^ tr)) < 0
          OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), OP.I64_XOR,
          OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tr), OP.I64_XOR,
          OP.I64_AND,
          OP.I64_CONST, ...sleb128BigInt(0n),
          OP.I64_LT_S,
          OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(OP.END, OP.LOCAL_GET, ...uleb128(tr));
        return;
      }

      if (op === '*') {
        code.push(
          OP.LOCAL_SET, ...uleb128(tb),
          OP.LOCAL_SET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb),
          OP.I64_MUL,
          OP.LOCAL_SET, ...uleb128(tr),
          // if ta != 0 && tb != 0:
          OP.LOCAL_GET, ...uleb128(ta), OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_NE,
          OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_NE,
          OP.I32_AND,
          OP.IF, VOID_BLOCK,
            // Check INT64_MIN * -1 (in either order)
            OP.LOCAL_GET, ...uleb128(ta), OP.I64_CONST, ...sleb128BigInt(INT64_MIN), OP.I64_EQ,
            OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(-1n), OP.I64_EQ,
            OP.I32_AND,
            OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(INT64_MIN), OP.I64_EQ,
            OP.LOCAL_GET, ...uleb128(ta), OP.I64_CONST, ...sleb128BigInt(-1n), OP.I64_EQ,
            OP.I32_AND,
            OP.I32_OR,
            OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(
            OP.END,
            // Check tr / tb != ta
            OP.LOCAL_GET, ...uleb128(tr),
            OP.LOCAL_GET, ...uleb128(tb),
            OP.I64_DIV_S,
            OP.LOCAL_GET, ...uleb128(ta),
            OP.I64_NE,
            OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(
            OP.END,
          OP.END,
          OP.LOCAL_GET, ...uleb128(tr),
        );
        return;
      }

      if (op === '//' || op === '%') {
        code.push(
          OP.LOCAL_SET, ...uleb128(tb),
          OP.LOCAL_SET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb), OP.I64_EQZ,
          OP.LOCAL_GET, ...uleb128(ta), OP.I64_CONST, ...sleb128BigInt(INT64_MIN), OP.I64_EQ,
          OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(-1n), OP.I64_EQ,
          OP.I32_AND,
          OP.I32_OR,
          OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(
          OP.END,
          OP.LOCAL_GET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb),
          OP.I64_REM_S,
          OP.LOCAL_TEE, ...uleb128(tr),
          OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_NE,
          OP.LOCAL_GET, ...uleb128(tr),
          OP.LOCAL_GET, ...uleb128(tb),
          OP.I64_XOR,
          OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_LT_S,
          OP.I32_AND,
        );
        if (op === '//') {
          code.push(
            OP.IF, VALTYPE_I64,
            OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), OP.I64_DIV_S,
            OP.I64_CONST, ...sleb128BigInt(1n), OP.I64_SUB,
            OP.ELSE,
            OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), OP.I64_DIV_S,
            OP.END,
          );
        } else {
          code.push(
            OP.IF, VALTYPE_I64,
            OP.LOCAL_GET, ...uleb128(tr), OP.LOCAL_GET, ...uleb128(tb), OP.I64_ADD,
            OP.ELSE,
            OP.LOCAL_GET, ...uleb128(tr),
            OP.END,
          );
        }
        return;
      }

      if (op === '<<') {
        code.push(
          OP.LOCAL_SET, ...uleb128(tb),
          OP.LOCAL_SET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_LT_S,
          OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(64n), OP.I64_GE_S,
          OP.I32_OR,
          OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(
          OP.END,
          OP.LOCAL_GET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb),
          OP.I64_SHL,
          OP.LOCAL_SET, ...uleb128(tr),
          OP.LOCAL_GET, ...uleb128(tb),
          OP.I64_SHR_S,
          OP.LOCAL_GET, ...uleb128(ta),
          OP.I64_NE,
          OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(OP.END, OP.LOCAL_GET, ...uleb128(tr));
        return;
      }

      if (op === '>>') {
        code.push(
          OP.LOCAL_SET, ...uleb128(tb),
          OP.LOCAL_SET, ...uleb128(ta),
          OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_LT_S,
          OP.LOCAL_GET, ...uleb128(tb), OP.I64_CONST, ...sleb128BigInt(64n), OP.I64_GE_S,
          OP.I32_OR,
          OP.IF, VOID_BLOCK,
        );
        emitTrapOverflow();
        code.push(OP.END, OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), OP.I64_SHR_S);
        return;
      }

      throw new KynError('E_WASM', t('wasm.unsupported_binary', op), span);
    };

    const emitExpr = (expr) => {
      if (!expr) {
        if (offloadMode) {
          code.push(OP.I64_CONST, ...sleb128BigInt(0n));
          return VALTYPE_I64;
        }
        code.push(OP.I32_CONST, ...sleb128(0));
        return VALTYPE_I32;
      }
      switch (expr.type) {
        case 'Literal': {
          if (typeof expr.value === 'bigint') {
            if (offloadMode) {
              if (expr.value < INT64_MIN || expr.value > INT64_MAX) {
                throw new KynError('E_WASM', t('wasm.unsupported_literal', 'bigint_range'), expr.span);
              }
              code.push(OP.I64_CONST, ...sleb128BigInt(expr.value));
              return VALTYPE_I64;
            }
            code.push(OP.I32_CONST, ...sleb128(Number(expr.value) | 0));
            return VALTYPE_I32;
          }
          if (typeof expr.value === 'number') {
            code.push(OP.F64_CONST, ...f64Bytes(expr.value));
            return VALTYPE_F64;
          }
          if (typeof expr.value === 'boolean') {
            if (offloadMode) {
              code.push(OP.I64_CONST, ...sleb128BigInt(expr.value ? 1n : 0n));
              return VALTYPE_I64;
            }
            code.push(OP.I32_CONST, ...sleb128(expr.value ? 1 : 0));
            return VALTYPE_I32;
          }
          throw new KynError('E_WASM', t('wasm.unsupported_literal', typeof expr.value), expr.span);
        }
        case 'Name': {
          if (!locals.has(expr.name)) {
            throw new KynError('E_WASM', t('wasm.unassigned_local', expr.name), expr.span);
          }
          code.push(OP.LOCAL_GET, ...uleb128(locals.get(expr.name)));
          return localValTypes.get(expr.name) ?? VALTYPE_INT;
        }
        case 'List': {
          const ptrVar = freshTemp('arr', VALTYPE_I32);
          const n = expr.elements.length;
          code.push(OP.GLOBAL_GET, ...uleb128(0), OP.LOCAL_TEE, ...uleb128(ptrVar));
          code.push(OP.I32_CONST, ...sleb128((1 + n) * 4), OP.I32_ADD, OP.GLOBAL_SET, ...uleb128(0));
          code.push(OP.LOCAL_GET, ...uleb128(ptrVar), OP.I32_CONST, ...sleb128(n), OP.I32_STORE, 0x02, 0x00);
          expr.elements.forEach((el, idx) => {
            code.push(OP.LOCAL_GET, ...uleb128(ptrVar));
            emitAsType(el, VALTYPE_I32);
            code.push(OP.I32_STORE, 0x02, ...uleb128(4 + idx * 4));
          });
          code.push(OP.LOCAL_GET, ...uleb128(ptrVar));
          return VALTYPE_I32;
        }
        case 'Subscript': {
          emitAsType(expr.target, VALTYPE_I32);
          emitAsType(expr.index, VALTYPE_I32);
          code.push(OP.I32_CONST, ...sleb128(4), OP.I32_MUL, OP.I32_ADD);
          code.push(OP.I32_LOAD, 0x02, 0x04);
          if (offloadMode) {
            code.push(OP.I64_EXTEND_I32_S);
            return VALTYPE_I64;
          }
          return VALTYPE_I32;
        }
        case 'Unary': {
          if (expr.op === '+') return emitExpr(expr.operand);
          if (expr.op === '-') {
            const vt = inferExprType(expr.operand);
            if (vt === VALTYPE_F64) {
              emitExpr(expr.operand);
              code.push(OP.F64_NEG);
              return VALTYPE_F64;
            }
            if (offloadMode) {
              const ta = freshTemp('neg', VALTYPE_I64);
              emitAsType(expr.operand, VALTYPE_I64);
              code.push(
                OP.LOCAL_TEE, ...uleb128(ta),
                OP.I64_CONST, ...sleb128BigInt(INT64_MIN),
                OP.I64_EQ,
                OP.IF, VOID_BLOCK,
              );
              emitTrapOverflow();
              code.push(
                OP.END,
                OP.I64_CONST, ...sleb128BigInt(0n),
                OP.LOCAL_GET, ...uleb128(ta),
                OP.I64_SUB,
              );
              return VALTYPE_I64;
            }
            code.push(OP.I32_CONST, ...sleb128(0));
            emitAsType(expr.operand, VALTYPE_I32);
            code.push(OP.I32_SUB);
            return VALTYPE_I32;
          }
          if (expr.op === 'not') {
            emitAsBoolI32(expr.operand);
            code.push(OP.I32_EQZ);
            return VALTYPE_I32;
          }
          throw new KynError('E_WASM', t('wasm.unsupported_unary', expr.op), expr.span);
        }
        case 'Binary': {
          if (expr.op === '*' && ((expr.left?.type === 'List' && expr.left.elements?.length === 1)
            || (expr.right?.type === 'List' && expr.right.elements?.length === 1))) {
            const listExpr = expr.left?.type === 'List' ? expr.left : expr.right;
            const countExpr = expr.left?.type === 'List' ? expr.right : expr.left;
            const ptrVar = freshTemp('arr_dyn', VALTYPE_I32);
            const lenVar = freshTemp('arr_len', VALTYPE_I32);
            const valVar = freshTemp('arr_val', VALTYPE_I32);
            const idxVar = freshTemp('arr_idx', VALTYPE_I32);
            emitAsType(countExpr, VALTYPE_I32);
            code.push(OP.LOCAL_SET, ...uleb128(lenVar));
            emitAsType(listExpr.elements[0], VALTYPE_I32);
            code.push(OP.LOCAL_SET, ...uleb128(valVar));
            code.push(OP.GLOBAL_GET, ...uleb128(0), OP.LOCAL_TEE, ...uleb128(ptrVar));
            code.push(OP.LOCAL_GET, ...uleb128(lenVar), OP.I32_CONST, ...sleb128(1), OP.I32_ADD);
            code.push(OP.I32_CONST, ...sleb128(4), OP.I32_MUL, OP.I32_ADD, OP.GLOBAL_SET, ...uleb128(0));
            code.push(OP.LOCAL_GET, ...uleb128(ptrVar), OP.LOCAL_GET, ...uleb128(lenVar), OP.I32_STORE, 0x02, 0x00);
            code.push(OP.I32_CONST, ...sleb128(0), OP.LOCAL_SET, ...uleb128(idxVar));
            code.push(OP.BLOCK, VOID_BLOCK, OP.LOOP, VOID_BLOCK);
            code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(lenVar), OP.I32_GE_S, OP.BR_IF, ...uleb128(1));
            code.push(OP.LOCAL_GET, ...uleb128(ptrVar), OP.LOCAL_GET, ...uleb128(idxVar), OP.I32_CONST, ...sleb128(4), OP.I32_MUL, OP.I32_ADD);
            code.push(OP.LOCAL_GET, ...uleb128(valVar), OP.I32_STORE, 0x02, 0x04);
            code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.I32_CONST, ...sleb128(1), OP.I32_ADD, OP.LOCAL_SET, ...uleb128(idxVar));
            code.push(OP.BR, ...uleb128(0), OP.END, OP.END);
            code.push(OP.LOCAL_GET, ...uleb128(ptrVar));
            return VALTYPE_I32;
          }
          const isFloat = expr.op === '/' || inferExprType(expr.left) === VALTYPE_F64 || inferExprType(expr.right) === VALTYPE_F64;
          if (isFloat) {
            emitAsType(expr.left, VALTYPE_F64);
            emitAsType(expr.right, VALTYPE_F64);
            const fMap = { '+': OP.F64_ADD, '-': OP.F64_SUB, '*': OP.F64_MUL, '/': OP.F64_DIV };
            const opByte = fMap[expr.op];
            if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_binary', expr.op), expr.span);
            code.push(opByte);
            return VALTYPE_F64;
          }
          if (offloadMode) {
            emitAsType(expr.left, VALTYPE_I64);
            emitAsType(expr.right, VALTYPE_I64);
            emitCheckedI64Bin(expr.op, expr.span);
            return VALTYPE_I64;
          }
          emitAsType(expr.left, VALTYPE_I32);
          emitAsType(expr.right, VALTYPE_I32);
          if (expr.op === '//' || expr.op === '%') {
            const ta = freshTemp('i32_da', VALTYPE_I32);
            const tb = freshTemp('i32_db', VALTYPE_I32);
            const tr = freshTemp('i32_dr', VALTYPE_I32);
            code.push(
              OP.LOCAL_SET, ...uleb128(tb),
              OP.LOCAL_SET, ...uleb128(ta),
              OP.LOCAL_GET, ...uleb128(tb), OP.I32_EQZ,
              OP.LOCAL_GET, ...uleb128(ta), OP.I32_CONST, ...sleb128(-2147483648), OP.I32_EQ,
              OP.LOCAL_GET, ...uleb128(tb), OP.I32_CONST, ...sleb128(-1), OP.I32_EQ,
              OP.I32_AND,
              OP.I32_OR,
              OP.IF, VOID_BLOCK,
              OP.UNREACHABLE,
              OP.END,
              OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), OP.I32_REM_S,
              OP.LOCAL_TEE, ...uleb128(tr),
              OP.I32_CONST, ...sleb128(0), OP.I32_NE,
              OP.LOCAL_GET, ...uleb128(tr), OP.LOCAL_GET, ...uleb128(tb), OP.I32_XOR,
              OP.I32_CONST, ...sleb128(0), OP.I32_LT_S,
              OP.I32_AND,
            );
            if (expr.op === '//') {
              code.push(
                OP.IF, VALTYPE_I32,
                OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), OP.I32_DIV_S,
                OP.I32_CONST, ...sleb128(1), OP.I32_SUB,
                OP.ELSE,
                OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), OP.I32_DIV_S,
                OP.END,
              );
            } else {
              code.push(
                OP.IF, VALTYPE_I32,
                OP.LOCAL_GET, ...uleb128(tr), OP.LOCAL_GET, ...uleb128(tb), OP.I32_ADD,
                OP.ELSE,
                OP.LOCAL_GET, ...uleb128(tr),
                OP.END,
              );
            }
            return VALTYPE_I32;
          }
          const binMap = {
            '+': OP.I32_ADD, '-': OP.I32_SUB, '*': OP.I32_MUL,
            '&': OP.I32_AND, '|': OP.I32_OR, '^': OP.I32_XOR,
            '<<': OP.I32_SHL, '>>': OP.I32_SHR_S,
          };
          const opByte = binMap[expr.op];
          if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_binary', expr.op), expr.span);
          code.push(opByte);
          return VALTYPE_I32;
        }
        case 'Compare': {
          const ops = expr.operators || expr.ops || [];
          const operands = expr.operands || (expr.left ? [expr.left, ...(expr.comparators || [])] : []);
          if (ops.length !== 1 || operands.length !== 2) throw new KynError('E_WASM', t('wasm.single_compare_only'), expr.span);
          const isFloat = inferExprType(operands[0]) === VALTYPE_F64 || inferExprType(operands[1]) === VALTYPE_F64;
          if (isFloat) {
            emitAsType(operands[0], VALTYPE_F64);
            emitAsType(operands[1], VALTYPE_F64);
            const fCmp = {
              '==': OP.F64_EQ, '!=': OP.F64_NE,
              '<': OP.F64_LT, '<=': OP.F64_LE,
              '>': OP.F64_GT, '>=': OP.F64_GE,
            };
            const opByte = fCmp[ops[0]];
            if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_compare', ops[0]), expr.span);
            code.push(opByte);
            return VALTYPE_I32;
          }
          if (offloadMode) {
            emitAsType(operands[0], VALTYPE_I64);
            emitAsType(operands[1], VALTYPE_I64);
            const cmpMap64 = {
              '==': OP.I64_EQ, '!=': OP.I64_NE,
              '<': OP.I64_LT_S, '<=': OP.I64_LE_S,
              '>': OP.I64_GT_S, '>=': OP.I64_GE_S,
            };
            const opByte = cmpMap64[ops[0]];
            if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_compare', ops[0]), expr.span);
            code.push(opByte);
            return VALTYPE_I32;
          }
          emitAsType(operands[0], VALTYPE_I32);
          emitAsType(operands[1], VALTYPE_I32);
          const cmpMap = {
            '==': OP.I32_EQ, '!=': OP.I32_NE,
            '<': OP.I32_LT_S, '<=': OP.I32_LE_S,
            '>': OP.I32_GT_S, '>=': OP.I32_GE_S,
          };
          const opByte = cmpMap[ops[0]];
          if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_compare', ops[0]), expr.span);
          code.push(opByte);
          return VALTYPE_I32;
        }
        case 'Logical': {
          if (expr.op === 'and') {
            emitAsBoolI32(expr.left);
            code.push(OP.IF, VALTYPE_I32);
            emitAsBoolI32(expr.right);
            code.push(OP.ELSE, OP.I32_CONST, ...sleb128(0), OP.END);
            return VALTYPE_I32;
          }
          if (expr.op === 'or') {
            const tmp = freshTemp('or', VALTYPE_I32);
            emitAsBoolI32(expr.left);
            code.push(OP.LOCAL_TEE, ...uleb128(tmp));
            code.push(OP.IF, VALTYPE_I32, OP.LOCAL_GET, ...uleb128(tmp), OP.ELSE);
            emitAsBoolI32(expr.right);
            code.push(OP.END);
            return VALTYPE_I32;
          }
          throw new KynError('E_WASM', t('wasm.unsupported_binary', expr.op), expr.span);
        }
        case 'Conditional': {
          const vt = inferExprType(expr);
          emitAsBoolI32(expr.test);
          code.push(OP.IF, vt);
          emitAsType(expr.consequent, vt);
          code.push(OP.ELSE);
          emitAsType(expr.alternate, vt);
          code.push(OP.END);
          return vt;
        }
        case 'Call': {
          const calleeName = expr.callee?.name;
          if (expr.callee?.type === 'Name' && LEN_NAMES.has(calleeName) && expr.args?.length === 1) {
            emitAsType(expr.args[0].value ?? expr.args[0], VALTYPE_I32);
            code.push(OP.I32_LOAD, 0x02, 0x00);
            if (offloadMode) {
              code.push(OP.I64_EXTEND_I32_S);
              return VALTYPE_I64;
            }
            return VALTYPE_I32;
          }
          if (expr.callee?.type === 'Name' && (calleeName === 'int' || calleeName === 'số_nguyên') && expr.args?.length === 1) {
            emitAsType(expr.args[0].value ?? expr.args[0], VALTYPE_INT);
            return VALTYPE_INT;
          }
          if (expr.callee?.type === 'Name' && (calleeName === 'float' || calleeName === 'số_thực') && expr.args?.length === 1) {
            const arg0 = expr.args[0].value ?? expr.args[0];
            if (arg0?.type === 'Literal' && typeof arg0.value === 'string') {
              const s = arg0.value.trim().toLowerCase();
              if (s === 'nan' || s === '+nan' || s === '-nan') {
                code.push(OP.F64_CONST, ...f64Bytes(Number.NaN));
                return VALTYPE_F64;
              }
              if (s === 'inf' || s === '+inf' || s === 'infinity' || s === '+infinity') {
                code.push(OP.F64_CONST, ...f64Bytes(Infinity));
                return VALTYPE_F64;
              }
              if (s === '-inf' || s === '-infinity') {
                code.push(OP.F64_CONST, ...f64Bytes(-Infinity));
                return VALTYPE_F64;
              }
            }
            emitAsType(arg0, VALTYPE_F64);
            return VALTYPE_F64;
          }
          if (expr.callee?.type === 'Name' && (calleeName === 'abs' || calleeName === 'trị_tuyệt_đối') && expr.args?.length === 1) {
            const argExpr = expr.args[0].value ?? expr.args[0];
            if (inferExprType(argExpr) === VALTYPE_F64) {
              emitAsType(argExpr, VALTYPE_F64);
              code.push(OP.F64_ABS);
              return VALTYPE_F64;
            }
            if (offloadMode) {
              const tmp = freshTemp('abs', VALTYPE_I64);
              emitAsType(argExpr, VALTYPE_I64);
              code.push(OP.LOCAL_TEE, ...uleb128(tmp), OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_LT_S);
              code.push(OP.IF, VALTYPE_I64);
              code.push(OP.LOCAL_GET, ...uleb128(tmp), OP.I64_CONST, ...sleb128BigInt(INT64_MIN), OP.I64_EQ, OP.IF, VOID_BLOCK);
              emitTrapOverflow();
              code.push(OP.END, OP.I64_CONST, ...sleb128BigInt(0n), OP.LOCAL_GET, ...uleb128(tmp), OP.I64_SUB);
              code.push(OP.ELSE, OP.LOCAL_GET, ...uleb128(tmp), OP.END);
              return VALTYPE_I64;
            }
            const tmp = freshTemp('abs', VALTYPE_I32);
            emitAsType(argExpr, VALTYPE_I32);
            code.push(OP.LOCAL_TEE, ...uleb128(tmp), OP.I32_CONST, ...sleb128(0), OP.I32_LT_S);
            code.push(OP.IF, VALTYPE_I32, OP.I32_CONST, ...sleb128(0), OP.LOCAL_GET, ...uleb128(tmp), OP.I32_SUB);
            code.push(OP.ELSE, OP.LOCAL_GET, ...uleb128(tmp), OP.END);
            return VALTYPE_I32;
          }
          if (expr.callee?.type === 'Name' && (calleeName === 'min' || calleeName === 'max') && expr.args?.length === 2) {
            const aExpr = expr.args[0].value ?? expr.args[0];
            const bExpr = expr.args[1].value ?? expr.args[1];
            const isMax = calleeName === 'max';
            if (inferExprType(aExpr) === VALTYPE_F64 || inferExprType(bExpr) === VALTYPE_F64) {
              emitAsType(aExpr, VALTYPE_F64);
              emitAsType(bExpr, VALTYPE_F64);
              code.push(isMax ? OP.F64_MAX : OP.F64_MIN);
              return VALTYPE_F64;
            }
            if (offloadMode) {
              const ta = freshTemp('mm_a', VALTYPE_I64);
              const tb = freshTemp('mm_b', VALTYPE_I64);
              emitAsType(aExpr, VALTYPE_I64);
              code.push(OP.LOCAL_SET, ...uleb128(ta));
              emitAsType(bExpr, VALTYPE_I64);
              code.push(OP.LOCAL_SET, ...uleb128(tb));
              code.push(OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), isMax ? OP.I64_GT_S : OP.I64_LT_S);
              code.push(OP.IF, VALTYPE_I64, OP.LOCAL_GET, ...uleb128(ta), OP.ELSE, OP.LOCAL_GET, ...uleb128(tb), OP.END);
              return VALTYPE_I64;
            }
            const ta = freshTemp('mm_a', VALTYPE_I32);
            const tb = freshTemp('mm_b', VALTYPE_I32);
            emitAsType(aExpr, VALTYPE_I32);
            code.push(OP.LOCAL_SET, ...uleb128(ta));
            emitAsType(bExpr, VALTYPE_I32);
            code.push(OP.LOCAL_SET, ...uleb128(tb));
            code.push(OP.LOCAL_GET, ...uleb128(ta), OP.LOCAL_GET, ...uleb128(tb), isMax ? OP.I32_GT_S : OP.I32_LT_S);
            code.push(OP.IF, VALTYPE_I32, OP.LOCAL_GET, ...uleb128(ta), OP.ELSE, OP.LOCAL_GET, ...uleb128(tb), OP.END);
            return VALTYPE_I32;
          }
          if (expr.callee?.type === 'Attribute' && ['math', 'toán'].includes(expr.callee.target?.name) && expr.args?.length === 1) {
            const prop = expr.callee.name;
            const argExpr = expr.args[0].value ?? expr.args[0];
            if (prop === 'sqrt' || prop === 'căn_bậc_hai') {
              emitAsType(argExpr, VALTYPE_F64); code.push(OP.F64_SQRT); return VALTYPE_F64;
            }
            if (prop === 'fabs') {
              emitAsType(argExpr, VALTYPE_F64); code.push(OP.F64_ABS); return VALTYPE_F64;
            }
            if (prop === 'floor' || prop === 'sàn') {
              emitAsType(argExpr, VALTYPE_F64);
              code.push(OP.F64_FLOOR, offloadMode ? OP.I64_TRUNC_F64_S : OP.I32_TRUNC_F64_S);
              return VALTYPE_INT;
            }
            if (prop === 'ceil' || prop === 'trần') {
              emitAsType(argExpr, VALTYPE_F64);
              code.push(OP.F64_CEIL, offloadMode ? OP.I64_TRUNC_F64_S : OP.I32_TRUNC_F64_S);
              return VALTYPE_INT;
            }
            if (prop === 'trunc') {
              emitAsType(argExpr, VALTYPE_F64);
              code.push(OP.F64_TRUNC, offloadMode ? OP.I64_TRUNC_F64_S : OP.I32_TRUNC_F64_S);
              return VALTYPE_INT;
            }
          }
          if (expr.callee?.type !== 'Name' || !funcIndexByName.has(calleeName)) {
            throw new KynError('E_WASM', t('wasm.undefined_call', calleeName || '?'), expr.span);
          }
          const targetSig = funcSigByName.get(calleeName);
          expr.args.forEach((arg, idx) => {
            emitAsType(arg.value ?? arg, targetSig.params[idx] ?? VALTYPE_INT);
          });
          code.push(OP.CALL, ...uleb128(funcIndexByName.get(calleeName)));
          return targetSig.ret;
        }
        default:
          throw new KynError('E_WASM', t('wasm.unsupported_expr', expr.type), expr.span);
      }
    };

    const emitPrintCall = (callExpr) => {
      for (const arg of callExpr.args || []) {
        const val = arg.value ?? arg;
        if (val.type === 'Literal' && typeof val.value === 'string') {
          const { ptr, len } = internString(val.value);
          code.push(OP.I32_CONST, ...sleb128(ptr), OP.I32_CONST, ...sleb128(len), OP.CALL, ...uleb128(2));
        } else {
          const vt = emitExpr(val);
          if (vt === VALTYPE_F64) code.push(OP.CALL, ...uleb128(1));
          else if (vt === VALTYPE_I64) code.push(OP.CALL, ...uleb128(3));
          else code.push(OP.CALL, ...uleb128(0));
        }
      }
    };

    const emitBlock = (stmts) => {
      for (const s of stmts) emitStmt(s);
    };

    const emitIf = (branches, otherwise) => {
      if (!branches.length) {
        if (otherwise?.length) emitBlock(otherwise);
        return;
      }
      const [head, ...tail] = branches;
      emitAsBoolI32(head.test);
      code.push(OP.IF, VOID_BLOCK);
      loopStack.forEach((l) => { l.breakDepth++; l.continueDepth++; });
      emitBlock(head.body);
      if (tail.length || otherwise?.length) {
        code.push(OP.ELSE);
        emitIf(tail, otherwise);
      }
      loopStack.forEach((l) => { l.breakDepth--; l.continueDepth--; });
      code.push(OP.END);
    };

    const emitStmt = (stmt) => {
      switch (stmt.type) {
        case 'Pass': break;
        case 'Import': {
          if (stmt.imports?.every((n) => ['math', 'toán'].includes(n.module))) break;
          throw new KynError('E_WASM', t('wasm.unsupported_stmt', stmt.type), stmt.span);
        }
        case 'Return': {
          emitAsType(stmt.value, sig.ret);
          code.push(OP.RETURN);
          break;
        }
        case 'Expr':
        case 'Expression': {
          if (stmt.value?.type === 'Call' && stmt.value.callee?.type === 'Name' && PRINT_NAMES.has(stmt.value.callee.name)) {
            emitPrintCall(stmt.value);
            break;
          }
          emitExpr(stmt.value);
          code.push(OP.DROP);
          break;
        }
        case 'Assign': {
          if (stmt.targets.length !== 1) {
            throw new KynError('E_WASM', t('wasm.single_assign_only'), stmt.span);
          }
          const target = stmt.targets[0];
          if (target.type === 'Subscript') {
            emitAsType(target.target, VALTYPE_I32);
            emitAsType(target.index, VALTYPE_I32);
            code.push(OP.I32_CONST, ...sleb128(4), OP.I32_MUL, OP.I32_ADD);
            emitAsType(stmt.value, VALTYPE_I32);
            code.push(OP.I32_STORE, 0x02, 0x04);
            break;
          }
          if (target.type !== 'Name') {
            throw new KynError('E_WASM', t('wasm.single_assign_only'), stmt.span);
          }
          const inferred = inferExprType(stmt.value);
          const idx = ensureLocal(target.name, inferred === VALTYPE_F64 ? VALTYPE_F64 : VALTYPE_INT);
          const targetType = localValTypes.get(target.name);
          emitAsType(stmt.value, targetType);
          code.push(OP.LOCAL_SET, ...uleb128(idx));
          break;
        }
        case 'AugAssign': {
          if (stmt.target.type === 'Subscript') {
            const opMap = { '+': OP.I32_ADD, '-': OP.I32_SUB, '*': OP.I32_MUL, '//': OP.I32_DIV_S, '%': OP.I32_REM_S };
            const opByte = opMap[stmt.op];
            if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_binary', `${stmt.op}=`), stmt.span);
            const addrVar = freshTemp('aug_addr', VALTYPE_I32);
            emitAsType(stmt.target.target, VALTYPE_I32);
            emitAsType(stmt.target.index, VALTYPE_I32);
            code.push(OP.I32_CONST, ...sleb128(4), OP.I32_MUL, OP.I32_ADD, OP.LOCAL_TEE, ...uleb128(addrVar));
            code.push(OP.LOCAL_GET, ...uleb128(addrVar), OP.I32_LOAD, 0x02, 0x04);
            emitAsType(stmt.value, VALTYPE_I32);
            code.push(opByte, OP.I32_STORE, 0x02, 0x04);
            break;
          }
          if (stmt.target.type !== 'Name') throw new KynError('E_WASM', t('wasm.single_assign_only'), stmt.span);
          const inferred = stmt.op === '/' ? VALTYPE_F64 : inferExprType(stmt.value);
          const idx = ensureLocal(stmt.target.name, inferred === VALTYPE_F64 ? VALTYPE_F64 : VALTYPE_INT);
          const targetType = localValTypes.get(stmt.target.name);
          if (targetType === VALTYPE_F64) {
            const fMap = { '+': OP.F64_ADD, '-': OP.F64_SUB, '*': OP.F64_MUL, '/': OP.F64_DIV };
            const opByte = fMap[stmt.op];
            if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_binary', `${stmt.op}=`), stmt.span);
            code.push(OP.LOCAL_GET, ...uleb128(idx));
            emitAsType(stmt.value, VALTYPE_F64);
            code.push(opByte, OP.LOCAL_SET, ...uleb128(idx));
            break;
          }
          if (offloadMode) {
            code.push(OP.LOCAL_GET, ...uleb128(idx));
            emitAsType(stmt.value, VALTYPE_I64);
            emitCheckedI64Bin(stmt.op, stmt.span);
            code.push(OP.LOCAL_SET, ...uleb128(idx));
            break;
          }
          const opMap = { '+': OP.I32_ADD, '-': OP.I32_SUB, '*': OP.I32_MUL, '//': OP.I32_DIV_S, '%': OP.I32_REM_S };
          const opByte = opMap[stmt.op];
          if (!opByte) throw new KynError('E_WASM', t('wasm.unsupported_binary', `${stmt.op}=`), stmt.span);
          code.push(OP.LOCAL_GET, ...uleb128(idx));
          emitAsType(stmt.value, VALTYPE_I32);
          code.push(opByte, OP.LOCAL_SET, ...uleb128(idx));
          break;
        }
        case 'If': {
          emitIf(stmt.branches, stmt.otherwise);
          break;
        }
        case 'While': {
          code.push(OP.BLOCK, VOID_BLOCK, OP.LOOP, VOID_BLOCK);
          loopStack.forEach((l) => { l.breakDepth += 2; l.continueDepth += 2; });
          const loopCtx = { breakDepth: 1, continueDepth: 0 };
          loopStack.push(loopCtx);
          emitConsumeFuel();
          emitAsBoolI32(stmt.test);
          code.push(OP.I32_EQZ, OP.BR_IF, ...uleb128(loopCtx.breakDepth));
          emitBlock(stmt.body);
          code.push(OP.BR, ...uleb128(loopCtx.continueDepth));
          loopStack.pop();
          loopStack.forEach((l) => { l.breakDepth -= 2; l.continueDepth -= 2; });
          code.push(OP.END, OP.END);
          break;
        }
        case 'For': {
          if (stmt.target.type !== 'Name' || stmt.iterable?.type !== 'Call' || stmt.iterable.callee?.name !== 'range') {
            throw new KynError('E_WASM', t('wasm.for_range_only'), stmt.span);
          }
          const rArgs = stmt.iterable.args;
          const idxVar = ensureLocal(stmt.target.name, VALTYPE_INT);
          const stopVar = freshTemp('stop', VALTYPE_INT);
          let stepVar = null;
          if (rArgs.length === 1) {
            if (offloadMode) {
              code.push(OP.I64_CONST, ...sleb128BigInt(0n), OP.LOCAL_SET, ...uleb128(idxVar));
            } else {
              code.push(OP.I32_CONST, ...sleb128(0), OP.LOCAL_SET, ...uleb128(idxVar));
            }
            emitAsType(rArgs[0].value ?? rArgs[0], VALTYPE_INT);
            code.push(OP.LOCAL_SET, ...uleb128(stopVar));
          } else if (rArgs.length === 2 || rArgs.length === 3) {
            emitAsType(rArgs[0].value ?? rArgs[0], VALTYPE_INT);
            code.push(OP.LOCAL_SET, ...uleb128(idxVar));
            emitAsType(rArgs[1].value ?? rArgs[1], VALTYPE_INT);
            code.push(OP.LOCAL_SET, ...uleb128(stopVar));
            if (rArgs.length === 3) {
              stepVar = freshTemp('step', VALTYPE_INT);
              emitAsType(rArgs[2].value ?? rArgs[2], VALTYPE_INT);
              code.push(OP.LOCAL_SET, ...uleb128(stepVar));
            }
          } else {
            throw new KynError('E_WASM', t('wasm.range_arity'), stmt.span);
          }
          code.push(OP.BLOCK, VOID_BLOCK, OP.LOOP, VOID_BLOCK);
          loopStack.forEach((l) => { l.breakDepth += 2; l.continueDepth += 2; });
          const loopCtx = { breakDepth: 1, continueDepth: 0 };
          loopStack.push(loopCtx);
          emitConsumeFuel();
          if (stepVar !== null) {
            if (offloadMode) {
              code.push(
                OP.LOCAL_GET, ...uleb128(stepVar), OP.I64_CONST, ...sleb128BigInt(0n), OP.I64_GT_S,
                OP.IF, VALTYPE_I32,
                  OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stopVar), OP.I64_GE_S,
                OP.ELSE,
                  OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stopVar), OP.I64_LE_S,
                OP.END,
                OP.BR_IF, ...uleb128(loopCtx.breakDepth),
              );
            } else {
              code.push(
                OP.LOCAL_GET, ...uleb128(stepVar), OP.I32_CONST, ...sleb128(0), OP.I32_GT_S,
                OP.IF, VALTYPE_I32,
                  OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stopVar), OP.I32_GE_S,
                OP.ELSE,
                  OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stopVar), OP.I32_LE_S,
                OP.END,
                OP.BR_IF, ...uleb128(loopCtx.breakDepth),
              );
            }
          } else if (offloadMode) {
            code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stopVar), OP.I64_GE_S, OP.BR_IF, ...uleb128(loopCtx.breakDepth));
          } else {
            code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stopVar), OP.I32_GE_S, OP.BR_IF, ...uleb128(loopCtx.breakDepth));
          }
          code.push(OP.BLOCK, VOID_BLOCK);
          loopStack.forEach((l) => { l.breakDepth += 1; l.continueDepth += 1; });
          const savedCont = loopCtx.continueDepth;
          loopCtx.continueDepth = 0;
          emitBlock(stmt.body);
          loopCtx.continueDepth = savedCont;
          loopStack.forEach((l) => { l.breakDepth -= 1; l.continueDepth -= 1; });
          code.push(OP.END);
          if (stepVar !== null) {
            if (offloadMode) {
              code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stepVar), OP.I64_ADD, OP.LOCAL_SET, ...uleb128(idxVar));
            } else {
              code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.LOCAL_GET, ...uleb128(stepVar), OP.I32_ADD, OP.LOCAL_SET, ...uleb128(idxVar));
            }
          } else if (offloadMode) {
            code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.I64_CONST, ...sleb128BigInt(1n), OP.I64_ADD, OP.LOCAL_SET, ...uleb128(idxVar));
          } else {
            code.push(OP.LOCAL_GET, ...uleb128(idxVar), OP.I32_CONST, ...sleb128(1), OP.I32_ADD, OP.LOCAL_SET, ...uleb128(idxVar));
          }
          code.push(OP.BR, ...uleb128(loopCtx.continueDepth));
          loopStack.pop();
          loopStack.forEach((l) => { l.breakDepth -= 2; l.continueDepth -= 2; });
          code.push(OP.END, OP.END);
          break;
        }
        case 'Break': {
          if (!loopStack.length) throw new KynError('E_WASM', t('wasm.break_outside_loop'), stmt.span);
          code.push(OP.BR, ...uleb128(loopStack.at(-1).breakDepth));
          break;
        }
        case 'Continue': {
          if (!loopStack.length) throw new KynError('E_WASM', t('wasm.continue_outside_loop'), stmt.span);
          code.push(OP.BR, ...uleb128(loopStack.at(-1).continueDepth));
          break;
        }
        default:
          throw new KynError('E_WASM', t('wasm.unsupported_stmt', stmt.type), stmt.span);
      }
    };

    emitConsumeFuel();
    emitBlock(fn.body);
    if (sig.ret === VALTYPE_F64) {
      code.push(OP.F64_CONST, ...f64Bytes(0), OP.END);
    } else if (sig.ret === VALTYPE_I64) {
      code.push(OP.I64_CONST, ...sleb128BigInt(0n), OP.END);
    } else {
      code.push(OP.I32_CONST, ...sleb128(0), OP.END);
    }

    const extraDecl = [];
    for (let i = paramNames.length; i < nextLocal; i++) {
      const vt = localValTypesByIdx.get(i) ?? VALTYPE_INT;
      if (extraDecl.length && extraDecl.at(-1).vt === vt) extraDecl.at(-1).count++;
      else extraDecl.push({ count: 1, vt });
    }
    const localsHeader = [
      ...uleb128(extraDecl.length),
      ...extraDecl.flatMap((d) => [...uleb128(d.count), d.vt]),
    ];
    const bodyBytes = [...localsHeader, ...code];
    codeBodies.push(...uleb128(bodyBytes.length), ...bodyBytes);
  });

  // Global section: global 0 = heap_ptr (mutable i32), global 1 = __kyn_fuel (mutable i64), global 2 = __kyn_trap (mutable i32)
  const heapBase = Math.max(4096, (memoryOffset + 15) & ~15);
  const globalEntries = [
    [VALTYPE_I32, 0x01, OP.I32_CONST, ...sleb128(heapBase), OP.END],
  ];
  if (offloadMode) {
    globalEntries.push([VALTYPE_I64, 0x01, OP.I64_CONST, ...sleb128BigInt(0n), OP.END]);
    globalEntries.push([VALTYPE_I32, 0x01, OP.I32_CONST, ...sleb128(0), OP.END]);
  }
  const globalSection = [...uleb128(globalEntries.length), ...globalEntries.flat()];

  const codeSection = [...uleb128(functions.length), ...codeBodies];

  const sections = [
    ...encodeSection(0x01, typeSection),
    ...encodeSection(0x02, importSection),
    ...encodeSection(0x03, funcSection),
    ...encodeSection(0x05, memorySection),
    ...encodeSection(0x06, globalSection),
    ...encodeSection(0x07, exportSection),
    ...encodeSection(0x0a, codeSection),
  ];

  if (stringChunks.length > 0) {
    const totalBytes = new Uint8Array(memoryOffset);
    let offset = 0;
    for (const chunk of stringChunks) {
      totalBytes.set(chunk, offset);
      offset += chunk.length;
    }
    const dataPayload = [
      ...uleb128(1),
      0x00,
      OP.I32_CONST, ...sleb128(0), OP.END,
      ...uleb128(totalBytes.length),
      ...totalBytes,
    ];
    sections.push(...encodeSection(0x0b, dataPayload));
  }

  const wasm = [
    0x00, 0x61, 0x73, 0x6d, // \0asm
    0x01, 0x00, 0x00, 0x00, // version 1
    ...sections,
  ];
  return { bytes: new Uint8Array(wasm), signatures: funcSigByName };
}

export async function instantiateWasm(source, filename = '<wasm>', options = {}) {
  const bytes = emitWasm(source, filename, options);
  const out = [];
  const emitLine = (text) => {
    out.push(text);
    if (typeof options.onPrint === 'function') options.onPrint(text);
  };
  let memRef = null;
  const decoder = new TextDecoder();
  const imports = {
    env: {
      print_i32: (v) => emitLine(String(v)),
      print_i64: (v) => emitLine(String(v)),
      print_f64: (v) => emitLine(String(v)),
      print_str: (ptr, len) => {
        const view = new Uint8Array(memRef.buffer, ptr, len);
        emitLine(decoder.decode(view));
      },
    },
  };
  const { instance } = await WebAssembly.instantiate(bytes, imports);
  memRef = instance.exports.memory;
  if (typeof instance.exports.__kyn_main === 'function') {
    instance.exports.__kyn_main();
  }
  return { bytes, instance, exports: instance.exports, stdout: out.join('\n') };
}
