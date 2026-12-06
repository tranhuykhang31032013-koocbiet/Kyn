import { emitWasmFromAst } from './wasm_emitter.mjs';
import { FUNCTION_AST } from './compiler.mjs';
import { KynException, KynFunction, floatValue, KynNaN, strValue } from './values.mjs';
import { t } from './i18n.mjs';

export const WASM_FALLBACK = Symbol('wasm_fallback');

const VALTYPE_I32 = 0x7f;
const VALTYPE_I64 = 0x7e;
const VALTYPE_F64 = 0x7c;
const I32_MIN = -2147483648;
const I32_MAX = 2147483647;
const I32_MIN_BIG = -2147483648n;
const I32_MAX_BIG = 2147483647n;
const I64_MIN_BIG = -9223372036854775808n;
const I64_MAX_BIG = 9223372036854775807n;

const WASM_OFFLOAD_BUILTINS = new Set(['print', 'abs', 'min', 'max', 'int', 'float', 'len', 'range']);

function lookupBindingInEnv(env, name) {
  let cur = env;
  while (cur) {
    if (cur.bindings && cur.bindings.has(name)) {
      return { env: cur, found: true, value: cur.bindings.get(name) };
    }
    cur = cur.parent || null;
  }
  return { env: null, found: false, value: undefined };
}

function collectParamNames(fnAst) {
  const names = new Set();
  if (Array.isArray(fnAst.params)) {
    for (const p of fnAst.params) {
      if (p?.name) names.add(p.name);
    }
  }
  return names;
}

export function tryCompileWasmFunction(fn, vm = null) {
  if (!(fn instanceof KynFunction)) return null;
  if (fn.isGenerator || fn.isAsync) return null;
  if (fn.defaults && fn.defaults.size > 0) return null;
  if (typeof WebAssembly !== 'object' || typeof WebAssembly.Module !== 'function') return null;

  const fnAst = FUNCTION_AST.get(fn.code);
  if (!fnAst || fnAst.type !== 'Function') return null;

  const collected = [];
  const visited = new Set([fn.name]);
  // Snapshot of external bindings (sibling @wasm/pure functions & non-shadowed builtins)
  // so any later rebinding/shadowing in Kyn invalidates the cached WASM artifact immediately.
  const depSnapshots = [];
  const recordedDeps = new WeakMap();

  const recordDep = (closureEnv, name) => {
    if (!closureEnv) return;
    let names = recordedDeps.get(closureEnv);
    if (!names) { names = new Set(); recordedDeps.set(closureEnv, names); }
    if (names.has(name)) return;
    names.add(name);
    const resolved = lookupBindingInEnv(closureEnv, name);
    depSnapshots.push({
      rootEnv: closureEnv,
      name,
      found: resolved.found,
      value: resolved.value,
    });
  };

  const collectCalls = (node, localScopeNames, closureEnv) => {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
      for (const item of node) collectCalls(item, localScopeNames, closureEnv);
      return;
    }
    if (node.type === 'Assign') {
      const targets = Array.isArray(node.targets) ? node.targets : (node.target ? [node.target] : []);
      for (const tgt of targets) {
        if (tgt?.type === 'Name') localScopeNames.add(tgt.name);
      }
    } else if (node.type === 'For' && node.target?.type === 'Name') {
      localScopeNames.add(node.target.name);
    } else if (node.type === 'Call' && node.callee?.type === 'Name') {
      const depName = node.callee.name;
      if (depName && depName !== fn.name && !localScopeNames.has(depName)) {
        if (WASM_OFFLOAD_BUILTINS.has(depName)) {
          recordDep(closureEnv, depName);
        } else if (!visited.has(depName)) {
          visited.add(depName);
          const resolved = lookupBindingInEnv(closureEnv, depName);
          recordDep(closureEnv, depName);
          const depVal = resolved.value;
          if (depVal instanceof KynFunction && !depVal.isGenerator && !depVal.isAsync && !(depVal.defaults?.size > 0)) {
            const depAst = FUNCTION_AST.get(depVal.code);
            if (depAst && depAst.type === 'Function') {
              collectCalls(depAst.body, collectParamNames(depAst), depVal.closure || closureEnv);
              collected.push(depAst);
            }
          }
        }
      }
    }
    for (const k of Object.keys(node)) {
      if (k !== 'span' && node[k] && typeof node[k] === 'object') {
        collectCalls(node[k], localScopeNames, closureEnv);
      }
    }
  };
  collectCalls(fnAst.body, collectParamNames(fnAst), fn.closure);

  // If any builtin used by the function was already shadowed in user scope, bail out to Stack VM.
  for (const dep of depSnapshots) {
    if (WASM_OFFLOAD_BUILTINS.has(dep.name) && dep.found) {
      const ownerEnv = lookupBindingInEnv(dep.rootEnv, dep.name).env;
      if (ownerEnv && !ownerEnv.isBuiltins) {
        return null;
      }
    }
  }

  let bytes, signatures;
  try {
    ({ bytes, signatures } = emitWasmFromAst(
      { type: 'Module', body: [...collected, fnAst], span: fnAst.span },
      fn.code.filename || '<wasm-offload>',
      { offload: true },
    ));
  } catch {
    return null;
  }

  const sig = signatures.get(fn.name);
  if (!sig) return null;

  let instance;
  let bufferedLines = null;
  try {
    const mod = new WebAssembly.Module(bytes);
    let memRef = null;
    const decoder = new TextDecoder();
    const writeLine = (line) => {
      if (bufferedLines) {
        bufferedLines.push(line);
        return;
      }
      if (vm && typeof vm.stdout === 'function') {
        vm.stdout(line + '\n');
        if (vm.traceEnabled && typeof vm._recordTrace === 'function') {
          vm._recordTrace({ step: vm.steps, line: vm._span?.line ?? null, stdout: line + '\n', memoryBytes: vm.memoryBytes });
        }
      }
    };
    const formatPyF64 = (v) => {
      if (Number.isNaN(v)) return 'nan';
      if (v === Infinity) return 'inf';
      if (v === -Infinity) return '-inf';
      if (Object.is(v, -0)) return '-0.0';
      return strValue(floatValue(v), vm);
    };
    const imports = {
      env: {
        print_i32: (v) => writeLine(String(v)),
        print_i64: (v) => writeLine(String(v)),
        print_f64: (v) => writeLine(formatPyF64(v)),
        print_str: (ptr, len) => {
          const view = new Uint8Array(memRef.buffer, ptr, len);
          writeLine(decoder.decode(view));
        },
      },
    };
    instance = new WebAssembly.Instance(mod, imports);
    memRef = instance.exports.memory;
  } catch {
    return null;
  }

  const exportedFn = instance.exports[fn.name];
  if (typeof exportedFn !== 'function') return null;

  const fuelGlobal = instance.exports.__kyn_fuel ?? null;
  const trapGlobal = instance.exports.__kyn_trap ?? null;
  const paramTypes = sig.params;
  const retType = sig.ret;

  return (args, callVm) => {
    for (let i = 0; i < depSnapshots.length; i++) {
      const dep = depSnapshots[i];
      const current = lookupBindingInEnv(dep.rootEnv, dep.name);
      if (current.found !== dep.found || current.value !== dep.value) {
        return WASM_FALLBACK;
      }
    }

    if (args.length !== paramTypes.length) return WASM_FALLBACK;
    const wasmArgs = new Array(paramTypes.length);
    for (let i = 0; i < paramTypes.length; i++) {
      const a = args[i];
      if (paramTypes[i] === VALTYPE_I64) {
        if (typeof a === 'bigint') {
          if (a < I64_MIN_BIG || a > I64_MAX_BIG) return WASM_FALLBACK;
          wasmArgs[i] = a;
        } else if (typeof a === 'boolean') {
          wasmArgs[i] = a ? 1n : 0n;
        } else if (typeof a === 'number' && Number.isInteger(a) && Number.isSafeInteger(a)) {
          wasmArgs[i] = BigInt(a);
        } else {
          return WASM_FALLBACK;
        }
      } else if (paramTypes[i] === VALTYPE_I32) {
        if (typeof a === 'bigint') {
          if (a < I32_MIN_BIG || a > I32_MAX_BIG) return WASM_FALLBACK;
          wasmArgs[i] = Number(a);
        } else if (typeof a === 'boolean') {
          wasmArgs[i] = a ? 1 : 0;
        } else if (typeof a === 'number' && Number.isInteger(a) && a >= I32_MIN && a <= I32_MAX) {
          wasmArgs[i] = a | 0;
        } else {
          return WASM_FALLBACK;
        }
      } else if (paramTypes[i] === VALTYPE_F64) {
        if (a instanceof KynNaN) wasmArgs[i] = NaN;
        else if (typeof a === 'number') wasmArgs[i] = a;
        else if (typeof a === 'bigint' || typeof a === 'boolean') wasmArgs[i] = Number(a);
        else return WASM_FALLBACK;
      } else {
        return WASM_FALLBACK;
      }
    }

    const maxSteps = callVm?.maxSteps ?? 1e7;
    const curSteps = callVm?.steps ?? 0;
    const remaining = Math.max(0, Math.floor(maxSteps - curSteps));
    const startFuel = BigInt(remaining);
    if (fuelGlobal) fuelGlobal.value = startFuel;
    if (trapGlobal) trapGlobal.value = 0;

    const syncFuel = () => {
      if (callVm && fuelGlobal) {
        const endFuel = fuelGlobal.value;
        const consumed = Number(startFuel - endFuel);
        if (consumed > 0) callVm.steps += consumed;
      }
    };

    bufferedLines = [];
    const flushStdout = () => {
      const lines = bufferedLines;
      bufferedLines = null;
      if (lines && vm && typeof vm.stdout === 'function') {
        for (const line of lines) {
          vm.stdout(line + '\n');
          if (vm.traceEnabled && typeof vm._recordTrace === 'function') {
            vm._recordTrace({ step: vm.steps, line: vm._span?.line ?? null, stdout: line + '\n', memoryBytes: vm.memoryBytes });
          }
        }
      }
    };
    let rawResult;
    try {
      rawResult = exportedFn(...wasmArgs);
    } catch (err) {
      const trapReason = trapGlobal ? trapGlobal.value : 0;
      if (typeof WebAssembly.RuntimeError === 'function' && err instanceof WebAssembly.RuntimeError && trapReason === 2) {
        bufferedLines = null;
        return WASM_FALLBACK;
      }
      flushStdout();
      syncFuel();
      if (err instanceof RangeError) {
        if (callVm && typeof callVm._checkWallTime === 'function') callVm._checkWallTime();
        if (callVm && typeof callVm._error === 'function') {
          throw callVm._error('E_RECURSION_LIMIT', 'WASM recursion limit exceeded');
        }
        throw new KynException('RecursionError', 'WASM recursion limit exceeded');
      }
      if (typeof WebAssembly.RuntimeError === 'function' && err instanceof WebAssembly.RuntimeError) {
        const trapReason = trapGlobal ? trapGlobal.value : 0;
        if (trapReason === 1) {
          if (callVm && typeof callVm._checkWallTime === 'function') callVm._checkWallTime();
          if (callVm && typeof callVm._error === 'function') {
            throw callVm._error('E_STEP_LIMIT', t('vm.step_limit', callVm.maxSteps));
          }
          throw new KynException('RuntimeError', 'WASM step limit exceeded');
        }
        if (trapReason === 2) {
          return WASM_FALLBACK;
        }
        if (/divide by zero|remainder by zero/i.test(err.message)) {
          throw new KynException('ZeroDivisionError', 'integer division or modulo by zero');
        }
        throw new KynException('RuntimeError', err.message);
      }
      throw err;
    }

    flushStdout();
    syncFuel();
    if (callVm && typeof callVm._checkWallTime === 'function') callVm._checkWallTime();

    if (retType === VALTYPE_I64) return typeof rawResult === 'bigint' ? rawResult : BigInt(rawResult);
    if (retType === VALTYPE_I32) return BigInt(rawResult);
    if (retType === VALTYPE_F64) return floatValue(rawResult);
    return rawResult;
  };
}
