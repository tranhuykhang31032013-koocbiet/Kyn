import { t } from './i18n.mjs';
import { KynError } from './diagnostics.mjs';
import { validateChunk } from './artifact.mjs';
import { tryCompileWasmFunction, WASM_FALLBACK } from './wasm_offload.mjs';
import {
  Environment, NativeFunction, KynFunction, KynBoundMethod, KynClass, KynInstance,
  KynTuple, KynSlice, KynException, KynExceptionType, KynIterator, KynGenerator, KynCoroutine, integer, typeName,
  truthy, repr, strValue, binary, unary, compare, iterate, getItem, setItem,
  getSlice, getAttr, setAttr, dictSet, setAdd, markModule, withValueContext,
  inplace, setSlice, deleteAttr, deleteItem, floatValue,
} from './values.mjs';

const EXCEPTION_NAMES = [
  'BaseException', 'Exception', 'ArithmeticError', 'ZeroDivisionError', 'OverflowError',
  'LookupError', 'IndexError', 'KeyError', 'TypeError', 'ValueError', 'NameError',
  'UnboundLocalError', 'AttributeError', 'RuntimeError', 'RecursionError', 'StopIteration',
  'AssertionError', 'ImportError', 'ModuleNotFoundError', 'NotImplementedError',
  'SyntaxError', 'MemoryError', 'OSError', 'FileNotFoundError',
];
class ReturnSignal { constructor(value) { this.value = value; } }
const NO_ERROR = Symbol('no error');
const EMPTY_MAP = new Map();
const EMPTY_ARGS = Object.freeze([]);

export class VirtualMachine {
  constructor({ builtins = {}, stdout, maxSteps = 1e7, maxFrames = 256, maxMemoryBytes = 128 * 1024 * 1024, maxWallTimeMs = null, moduleLoader, sandbox = false, policy = null, policyChecker = null, wasmOffload = false, trace = false, traceLimit = 1000 } = {}) {
    if (!Number.isSafeInteger(maxSteps) || maxSteps < 1 || !Number.isSafeInteger(maxFrames) || maxFrames < 1 || !Number.isSafeInteger(maxMemoryBytes) || maxMemoryBytes < 1) {
      throw new KynError('E_VM_LIMIT', 'VM limits must be positive safe integers', null);
    }
    const bindings = new Map(EXCEPTION_NAMES.map(name => [name, new KynExceptionType(name)]));
    const supplied = builtins instanceof Environment ? builtins.entries()
      : builtins instanceof Map ? builtins.entries() : Object.entries(builtins);
    for (const [name, value] of supplied) bindings.set(name, value);
    this.builtins = new Environment(null, bindings);
    this.builtins.isBuiltins = true;
    this.stdout = stdout || (text => process.stdout.write(String(text)));
    this.maxSteps = maxSteps;
    this.maxFrames = maxFrames;
    this.maxMemoryBytes = maxMemoryBytes;
    this.memoryBytes = 0;
    this.moduleLoader = moduleLoader;
    this.steps = 0;
    this._depth = 0;
    this._active = 0;
    this._activations = [];
    this._currentEnv = null;
    this._verified = new WeakSet();
    this._exceptions = [];
    this._span = null;
    this.currentChunk = null;
    this.sandbox = Boolean(sandbox || policy?.restricted);
    this.policy = policy || null;
    this._policyChecker = policyChecker || null;
    this.maxWallTimeMs = maxWallTimeMs ?? policy?.limits?.maxWallTimeMs ?? null;
    this.wasmOffload = Boolean(wasmOffload || policy?.wasmOffload);
    this.traceEnabled = Boolean(trace || policy?.trace);
    this.traceLimit = Number.isSafeInteger(traceLimit) && traceLimit > 0 ? traceLimit : (policy?.traceLimit ?? 1000);
    this._traceBuffer = [];
    this._traceHead = 0;
    this._wasmHits = 0;
    this._netRequests = 0;
    this._wallStart = 0;
    this._lastWallTimeMs = 0;
    this._wasmCache = new WeakMap();
    this._tryDepth = 0;
    this._deferChunks = new WeakSet();
    this._tryChunks = new WeakSet();
  }
  allocateMemory(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0 || this.memoryBytes + bytes > this.maxMemoryBytes) {
      this.memoryBytes = this.maxMemoryBytes + 1;
      throw this._error('E_MEMORY_LIMIT', t('vm.memory_limit', this.memoryBytes + bytes, this.maxMemoryBytes));
    }
    this.memoryBytes += bytes;
  }
  remainingWallTimeMs() {
    if (this.maxWallTimeMs === null || this._wallStart <= 0) return null;
    return Math.max(0, this.maxWallTimeMs - (performance.now() - this._wallStart));
  }
  _recordTrace(entry) {
    if (!this.traceEnabled) return;
    if (this._traceBuffer.length < this.traceLimit) {
      this._traceBuffer.push(entry);
    } else {
      this._traceBuffer[this._traceHead] = entry;
      this._traceHead = (this._traceHead + 1) % this.traceLimit;
    }
  }
  getTrace() {
    if (this._traceBuffer.length < this.traceLimit) return this._traceBuffer.slice();
    return [...this._traceBuffer.slice(this._traceHead), ...this._traceBuffer.slice(0, this._traceHead)];
  }
  getStats() {
    const wallTimeMs = this._active > 0 && this._wallStart > 0
      ? Number((performance.now() - this._wallStart).toFixed(3))
      : this._lastWallTimeMs;
    return {
      steps: this.steps,
      maxSteps: this.maxSteps,
      memoryBytes: this.memoryBytes,
      maxMemoryBytes: this.maxMemoryBytes,
      wasmHits: this._wasmHits,
      wallTimeMs,
    };
  }
  resetStats() {
    this.steps = 0;
    this.memoryBytes = 0;
    this._wasmHits = 0;
    this._netRequests = 0;
    this._wallStart = 0;
    this._lastWallTimeMs = 0;
    this._traceBuffer = [];
    this._traceHead = 0;
  }
  _checkWallTime() {
    if (this.maxWallTimeMs !== null && this._wallStart > 0 && (performance.now() - this._wallStart) > this.maxWallTimeMs) {
      throw this._error('E_TIMEOUT', `execution exceeded maxWallTimeMs limit (${this.maxWallTimeMs}ms)`);
    }
  }
  consumeStep(amount = 1) {
    if (this.maxWallTimeMs !== null && (this.steps & 1023) === 0) this._checkWallTime();
    if (amount === 1) {
      if (++this.steps > this.maxSteps) {
        this.steps = this.maxSteps + 1;
        throw this._error('E_STEP_LIMIT', t('vm.step_limit', this.maxSteps));
      }
      return;
    }
    const next = this.steps + Math.ceil(amount);
    if (!Number.isFinite(amount) || amount < 0 || next > this.maxSteps) {
      this.steps = this.maxSteps + 1;
      throw this._error('E_STEP_LIMIT', t('vm.step_limit', this.maxSteps));
    }
    this.steps = next;
  }
  _error(code, message, span = this._span) { return new KynError(code, message, span); }
  _normalize(error) {
    if (error instanceof KynError || error instanceof KynException || error instanceof ReturnSignal) return error;
    if (error instanceof RangeError && /stack|recursion/i.test(error.message)) return this._error('E_RECURSION_LIMIT', 'host recursion safety limit exceeded');
    return new KynException(error instanceof TypeError ? 'TypeError' : error instanceof RangeError ? 'ValueError' : 'RuntimeError',
      error instanceof Error ? error.message : 'native operation failed');
  }
  _frame(error, name, span) {
    if (error instanceof KynError || error instanceof KynException) {
      if (!Array.isArray(error.frames)) error.frames = [];
      error.frames.push({ name: name || '<module>', span: span || null });
    }
    return error;
  }
  _withDepth(name, span, action) {
    this.consumeStep();
    if (this._depth >= this.maxFrames) throw this._frame(this._error('E_RECURSION_LIMIT', t('vm.frame_limit', this.maxFrames), span), name, span);
    this._depth++;
    try { return action(); }
    catch (error) { throw this._frame(this._normalize(error), name, error?.span || this._span || span); }
    finally { this._depth--; }
  }
  _boundary(action, translate = true) {
    const outermost = this._active === 0;
    if (outermost) { this.steps = 0; this.memoryBytes = 0; this._span = null; this._currentEnv = null; this._wallStart = performance.now(); }
    this._active++;
    try { return withValueContext(this, action); }
    catch (raw) {
      const error = this._normalize(raw);
      if (error instanceof ReturnSignal) throw this._error('E_CONTROL_FLOW', 'return outside a function');
      if (translate && outermost && error instanceof KynException) {
        const diagnostic = this._error(error.type, error.message, error.span || this._span);
        diagnostic.frames = error.frames.slice();
        diagnostic.exception = error;
        throw diagnostic;
      }
      throw error;
    } finally {
      if (outermost && this._wallStart > 0) this._lastWallTimeMs = Number((performance.now() - this._wallStart).toFixed(3));
      this._active--;
    }
  }
  _activation(name, env, action) {
    const activation = { name, env, defers: [] };
    this._activations.push(activation);
    let result = null, pending = NO_ERROR;
    try {
      try { result = action(); } catch (error) { pending = error; }
      // Deferred expressions see the final environment, not a snapshot at registration.
      while (activation.defers.length) {
        const deferred = activation.defers.pop();
        const activeException = pending instanceof KynException;
        if (activeException) this._exceptions.push(pending);
        try { this._eval(deferred.code, deferred.env); }
        catch (error) { pending = error; }
        finally { if (activeException) this._exceptions.pop(); }
      }
    } finally { this._activations.pop(); }
    if (pending !== NO_ERROR) throw pending;
    return result;
  }
  run(chunk, globals = {}) {
    return this._boundary(() => {
      this._prepare(chunk);
      const env = globals instanceof Environment ? globals : new Environment(this.builtins, globals);
      if (!env.parent && env !== this.builtins) env.parent = this.builtins;
      this._activation(chunk?.name || '<module>', env, () => {
        try { this._execute(chunk, env); }
        catch (error) { if (!(error instanceof ReturnSignal)) throw error; }
      });
      return env;
    });
  }
  execute(chunk, env = new Environment(this.builtins)) {
    return this._boundary(() => {
      this._prepare(chunk);
      if (!(env instanceof Environment)) env = new Environment(this.builtins, env);
      if (!env.parent && env !== this.builtins) env.parent = this.builtins;
      return this._activations.length ? this._eval(chunk, env)
        : this._activation(chunk?.name || '<expression>', env, () => this._eval(chunk, env));
    });
  }
  _eval(chunk, env) {
    try { return this._execute(chunk, env); }
    catch (error) { if (error instanceof ReturnSignal) return error.value; throw error; }
  }
  call(callable, args = [], kwargs = new Map()) {
    return this._boundary(() => {
      if (!Array.isArray(args) || !(kwargs instanceof Map)) throw new KynException('TypeError', 'call requires an argument Array and keyword Map');
      for (const key of kwargs.keys()) if (typeof key !== 'string') throw new KynException('TypeError', 'keywords must be strings');
      return this._call(callable, args, kwargs);
    }, false);
  }
  _call(callable, args, kwargs) {
    this.consumeStep();
    const span = this._span;
    const callName = callable?.name || typeName(callable);
    if (this._depth >= this.maxFrames) throw this._frame(this._error('E_RECURSION_LIMIT', t('vm.frame_limit', this.maxFrames), span), callName, span);
    this._depth++;
    try {
      if (callable instanceof KynBoundMethod) return this._call(callable.callable, [callable.self, ...args], kwargs);
      if (callable instanceof NativeFunction) {
        const value = callable.callback(args, kwargs, this);
        this._checkWallTime();
        if (value instanceof Promise) throw new KynException('TypeError', 'asynchronous native functions are not supported');
        if (value !== undefined && typeName(value) === 'unsupported host value' && !(value instanceof KynIterator) && !value?.__kynAwaitable) throw new KynException('TypeError', 'native function returned an unsupported host value');
        return value === undefined ? null : typeof value === 'number' ? floatValue(value) : value;
      }
      if (callable instanceof KynExceptionType) {
        if (kwargs.size) throw new KynException('TypeError', `${callable.name}() does not take keyword arguments`);
        const exception = new KynException(callable, args.length === 0 ? '' : args.length === 1 ? strValue(args[0], this) : strValue(new KynTuple(args), this));
        exception.args = new KynTuple(args);
        return exception;
      }
      if (callable instanceof KynClass) {
        const instance = new KynInstance(callable);
        let init;
        try { init = getAttr(instance, '__init__', this); }
        catch (error) { if (!(error instanceof KynException) || error.type !== 'AttributeError') throw error; }
        if (init) {
          const returned = this._call(init, args, kwargs);
          if (returned !== null) throw new KynException('TypeError', '__init__() should return None');
        } else if (args.length || kwargs.size) throw new KynException('TypeError', `${callable.name}() takes no arguments`);
        return instance;
      }
      if (callable instanceof KynInstance) return this._call(getAttr(callable, '__call__', this), args, kwargs);
      if (!(callable instanceof KynFunction)) throw new KynException('TypeError', `'${typeName(callable)}' object is not callable`);
      if (kwargs.size === 0 && !callable.isGenerator && !callable.isAsync) {
        let wasmInvoke = callable._wasmInvoke;
        if (wasmInvoke === undefined && this.wasmOffload) {
          if (this._wasmCache.has(callable)) {
            wasmInvoke = this._wasmCache.get(callable);
          } else {
            wasmInvoke = tryCompileWasmFunction(callable, this);
            this._wasmCache.set(callable, wasmInvoke);
          }
        }
        if (typeof wasmInvoke === 'function') {
          const wasmResult = wasmInvoke(args, this);
          this._checkWallTime();
          if (wasmResult !== WASM_FALLBACK) {
            this._wasmHits++;
            if (this.traceEnabled) this._recordTrace({ step: this.steps, line: span?.line ?? null, call: callName, wasm: true, memoryBytes: this.memoryBytes });
            return wasmResult;
          }
        }
      }
      if (this.traceEnabled) this._recordTrace({ step: this.steps, line: span?.line ?? null, call: callName, wasm: false, memoryBytes: this.memoryBytes });
      this._prepare(callable.code);
      const env = this._bind(callable, args, kwargs);
      if (callable.isGenerator) return new KynGenerator(this, callable, env);
      if (callable.isAsync) return new KynCoroutine(this, callable, env);
      return this._runFunctionBody(callable, env);
    } catch (error) {
      throw this._frame(this._normalize(error), callName, error?.span || this._span || span);
    } finally {
      this._depth--;
    }
  }
  _runFunctionBody(fn, env) {
    if (!this._deferChunks.has(fn.code) && !this._tryChunks.has(fn.code) && this._tryDepth === 0 && !env.methodClass) {
      return this._execute(fn.code, env, null, true);
    }
    return this._activation(fn.name, env, () => {
      try { return this._execute(fn.code, env, null, true); }
      catch (error) { if (error instanceof ReturnSignal) return error.value; throw error; }
    });
  }
  _stepGenerator(gen, sentValue = null) {
    if (gen._done) return { done: true, value: undefined };
    if (!gen._started && sentValue !== null) {
      throw new KynException('TypeError', "can't send non-None value to a just-started generator");
    }
    return this._activation(gen._fn.name, gen._env, () => {
      try {
        if (gen._started) gen._stack.push(sentValue);
        else gen._started = true;
        const res = this._execute(gen._chunk, gen._env, gen);
        if (res && res.__kynYielded) return { done: false, value: res.value };
        gen._done = true;
        return { done: true, value: undefined };
      } catch (error) {
        gen._done = true;
        if (error instanceof ReturnSignal) return { done: true, value: error.value };
        throw error;
      }
    });
  }
  _bind(fn, args, kwargs) {
    const env = new Environment(fn.closure || this.builtins);
    // Kế hoạch tham số không đổi theo lần gọi: cache theo identity của hàm
    // (params đã bị freeze sau _prepare nên không thể thay đổi).
    if (!this._paramPlanCache) this._paramPlanCache = new WeakMap();
    let plan = this._paramPlanCache.get(fn);
    if (!plan) {
      const positional = fn.params.filter(param => param.kind === 'positional' || param.kind === 'posonly');
      const vararg = fn.params.find(param => param.kind === 'vararg') || null;
      const kwarg = fn.params.find(param => param.kind === 'kwarg') || null;
      const simple = !vararg && !kwarg && fn.defaults.size === 0 && positional.length === fn.params.length;
      plan = { positional, vararg, kwarg, simple };
      this._paramPlanCache.set(fn, plan);
    }
    const { positional, vararg, kwarg, simple } = plan;
    if (simple && kwargs.size === 0 && args.length === positional.length && !fn.classNamespace && !fn.closure?.methodClass) {
      for (let i = 0; i < positional.length; i++) env.bindings.set(positional[i].name, args[i]);
      if (positional.length) env.methodReceiver = args[0];
      this._functionScope(fn.code, env, true);
      return env;
    }
    if (args.length > positional.length && !vararg) throw new KynException('TypeError', `${fn.name}() received too many positional arguments`);
    for (let i = 0; i < Math.min(args.length, positional.length); i++) env.set(positional[i].name, args[i]);
    if (vararg) env.set(vararg.name, new KynTuple(args.slice(positional.length)));
    const extra = kwarg ? new Map() : null;
    for (const [name, value] of kwargs) {
      const param = fn.params.find(item => item.name === name && (item.kind === 'positional' || item.kind === 'keyword'));
      if (param) {
        if (env.bindings.has(name)) throw new KynException('TypeError', `${fn.name}() got multiple values for '${name}'`);
        env.set(name, value);
      } else if (kwarg) extra.set(name, value);
      else throw new KynException('TypeError', `${fn.name}() got unexpected keyword '${name}'`);
    }
    if (kwarg) env.set(kwarg.name, extra);
    for (const param of fn.params) if ((param.kind === 'posonly' || param.kind === 'positional' || param.kind === 'keyword') && !env.bindings.has(param.name)) {
      if (fn.defaults.has(param.name)) env.set(param.name, fn.defaults.get(param.name));
      else throw new KynException('TypeError', `${fn.name}() missing required argument '${param.name}'`);
    }
    env.methodClass = fn.classNamespace?.bindings.get('__class__') ?? fn.closure?.methodClass ?? null;
    env.methodReceiver = positional.length ? env.bindings.get(positional[0].name) : undefined;
    if (env.methodClass && !env.bindings.has('__class__')) env.bindings.set('__class__', env.methodClass);
    this._functionScope(fn.code, env);
    return env;
  }
  _functionScope(code, env, isSimpleCall = false) {
    const info = this._scopeInfo(code);
    if (isSimpleCall && info.simpleLocals) {
      env.declaredLocals = info.simpleLocals;
      return;
    }
    // locals phụ thuộc tham số của lần gọi này; phần còn lại tính một lần/chunk.
    const locals = new Set(env.bindings.keys());
    for (const name of info.locals) locals.add(name);
    const globals = info.globals;
    const nonlocals = info.nonlocals;
    for (const name of globals) {
      if (nonlocals.has(name)) throw new KynException('SyntaxError', `'${name}' is nonlocal and global`);
      locals.delete(name); env.globalNames.add(name);
    }
    for (const name of nonlocals) { locals.delete(name); env.setNonlocal(name); }
    env.declaredLocals = locals;
    if (isSimpleCall && globals.size === 0 && nonlocals.size === 0) {
      info.simpleLocals = locals;
    }
  }
  // Phân tích phạm vi của chunk, tính MỘT lần cho mỗi code object (trước đây chạy
  // lại toàn bộ quét instruction cho MỖI lần gọi hàm — vừa chậm vừa đốt ngân sách
  // bước 1 lần nữa cho đúng các instruction đó).
  _scopeInfo(code) {
    if (!this._scopeCache) this._scopeCache = new WeakMap();
    let info = this._scopeCache.get(code);
    if (info) return info;
    const locals = new Set(), globals = new Set(), nonlocals = new Set();
    const metadata = code?.scope || code || {};
    for (const name of metadata.locals || []) locals.add(name);
    for (const name of metadata.globals || []) globals.add(name);
    for (const name of metadata.nonlocals || []) nonlocals.add(name);
    const scan = current => this._withDepth('<scope>', this._span, () => {
      for (const { op, arg } of current?.instructions || []) {
        this.consumeStep();
        if (op === 'STORE' || op === 'DELETE' || op === 'DECLARE_CONST') locals.add(arg);
        else if (op === 'STORE_GLOBAL' || op === 'DELETE_GLOBAL') globals.add(arg);
        else if (op === 'STORE_NONLOCAL' || op === 'DELETE_NONLOCAL') nonlocals.add(arg);
        else if (op === 'TRY') {
          scan(arg.body);
          for (const handler of arg.handlers || []) { if (handler.name) locals.add(handler.name); scan(handler.body); }
          if (arg.elseCode) scan(arg.elseCode);
          if (arg.finallyCode) scan(arg.finallyCode);
        } else if (op === 'WITH') {
          for (const item of arg.items) if (item.target) locals.add(item.target);
          scan(arg.body);
        } else if (op === 'IMPORT') {
          if (arg.names === null) locals.add(arg.alias || arg.module.split('.')[0]);
          else for (const item of arg.names) if (item.name !== '*') locals.add(item.alias || item.name);
        }
      }
    });
    scan(code);
    info = { locals, globals, nonlocals };
    this._scopeCache.set(code, info);
    return info;
  }
  _prepare(chunk) {
    if (this._verified.has(chunk)) return;
    try { validateChunk(chunk); }
    catch (error) {
      if (error instanceof KynError) {
        if (/Ngăn xếp|Chiều cao ngăn xếp/u.test(error.message)) error.code = 'E_BYTECODE_STACK';
        else if (error.message === 'Phiên bản bytecode không hợp lệ.') error.code = 'E_BYTECODE_VERSION';
        else if (error.message === 'Opcode không hợp lệ.') error.code = 'E_BYTECODE_OPCODE';
      }
      throw error;
    }
    const seen = new Set();
    const scanFlags = c => {
      if (!c || typeof c !== 'object' || seen.has(c) || !Array.isArray(c.instructions)) return { d: false, t: false };
      seen.add(c);
      let d = false, t = false;
      for (const ins of c.instructions) {
        if (ins.op === 'DEFER') d = true;
        else if (ins.op === 'TRY') {
          t = true;
          const r1 = scanFlags(ins.arg?.body); d = d || r1.d;
          for (const h of ins.arg?.handlers || []) { const rh = scanFlags(h.body); d = d || rh.d; }
          const r2 = scanFlags(ins.arg?.elseCode); d = d || r2.d;
          const r3 = scanFlags(ins.arg?.finallyCode); d = d || r3.d;
        } else if (ins.op === 'WITH') {
          t = true;
          const rw = scanFlags(ins.arg?.body); d = d || rw.d;
        } else if (ins.op === 'MAKE_FUNCTION') {
          scanFlags(ins.arg?.code);
        } else if (ins.op === 'BUILD_CLASS') {
          scanFlags(ins.arg?.code);
        }
      }
      if (d) this._deferChunks.add(c);
      if (t) this._tryChunks.add(c);
      return { d, t };
    };
    scanFlags(chunk);
    const visited = new Set();
    const freeze = value => {
      if (value === null || typeof value !== 'object' || visited.has(value)) return;
      visited.add(value);
      for (const child of Object.values(value)) freeze(child);
      Object.freeze(value);
      if (Object.hasOwn(value, 'instructions')) this._verified.add(value);
    };
    freeze(chunk);
  }
  _execute(chunk, env, genState = null, isFunc = false) {
    this._prepare(chunk);
    this.consumeStep();
    if (this._depth >= this.maxFrames) throw this._frame(this._error('E_RECURSION_LIMIT', `execution exceeded ${this.maxFrames} frames`), chunk.name, null);
    this._depth++;
    const previousChunk = this.currentChunk, previousSpan = this._span, previousEnv = this._currentEnv;
    this.currentChunk = chunk;
    this._currentEnv = env;
    try {
      const instructions = chunk.instructions;
      const instrLen = instructions.length;
      const stack = genState ? genState._stack : [];
      let pc = genState ? genState._pc : 0;
      const pop = () => {
        if (!stack.length) throw this._error('E_BYTECODE_STACK', 'bytecode stack underflow');
        return stack.pop();
      };
      const take = count => {
        if (!Number.isSafeInteger(count) || count < 0 || count > stack.length) throw this._error('E_BYTECODE_STACK', 'invalid bytecode operand count');
        return stack.splice(stack.length - count, count);
      };
      const jump = target => {
        if (!Number.isSafeInteger(target) || target < 0 || target > instrLen) throw this._error('E_BYTECODE_JUMP', `invalid jump target '${target}'`);
        pc = target;
      };
      const nameArg = arg => {
        if (typeof arg !== 'string') throw this._error('E_BYTECODE_ARGUMENT', 'expected a name operand');
        return arg;
      };
      try {
        while (pc < instrLen) {
          const instruction = instructions[pc++], op = instruction.op, arg = instruction.arg;
          this._span = instruction.span || null;
          if (this.maxWallTimeMs !== null && (this.steps & 1023) === 0) this._checkWallTime();
          if (++this.steps > this.maxSteps) throw this._error('E_STEP_LIMIT', t('vm.step_limit', this.maxSteps));
          if (this.traceEnabled) this._recordTrace({ step: this.steps, line: this._span?.line ?? null, op, memoryBytes: this.memoryBytes });
          switch (op) {
              case 'CONST': {
                const t = typeof arg;
                if (arg !== null && t !== 'boolean' && t !== 'bigint' && t !== 'number' && t !== 'string') throw this._error('E_BYTECODE_ARGUMENT', 'CONST accepts only language primitives');
                stack.push(t === 'number' ? floatValue(arg) : arg); break;
              }
              case 'LOAD': stack.push(env.get(arg)); break;
              case 'STORE': env.set(arg, pop()); break;
              case 'DELETE': env.delete(nameArg(arg)); break;
              case 'DELETE_GLOBAL': env.globalScope().delete(nameArg(arg)); break;
              case 'DELETE_NONLOCAL': env.nonlocalScope(nameArg(arg)).delete(arg); break;
              case 'DECLARE_CONST': env.setConst(nameArg(arg), pop()); break;
              case 'STORE_GLOBAL': env.setGlobal(nameArg(arg), pop()); break;
              case 'STORE_NONLOCAL': env.setNonlocal(nameArg(arg), pop()); break;
              case 'POP': pop(); break;
              case 'DUP': { const value = pop(); stack.push(value, value); break; }
              case 'ROT2': { const right = pop(), left = pop(); stack.push(right, left); break; }
              case 'BINARY': { const right = pop(), left = pop(); stack.push(binary(arg, left, right, this)); break; }
              case 'INPLACE': { const right = pop(), left = pop(); stack.push(inplace(arg, left, right, this)); break; }
              case 'UNARY': stack.push(unary(arg, pop(), this)); break;
              case 'COMPARE': { const right = pop(), left = pop(); stack.push(compare(arg, left, right, this)); break; }
              case 'JUMP': pc = arg; break;
              case 'JUMP_IF_FALSE': if (!truthy(pop(), this)) pc = arg; break;
              case 'JUMP_IF_TRUE': if (truthy(pop(), this)) pc = arg; break;
              case 'JUMP_IF_NOT_NULL': if (pop() !== null) pc = arg; break;
              case 'BUILD_LIST': { this.allocateMemory(arg * 8); stack.push(take(arg)); break; }
              case 'BUILD_TUPLE': { this.allocateMemory(arg * 8); stack.push(new KynTuple(take(arg))); break; }
              case 'BUILD_SET': { this.allocateMemory(arg * 16);
                const result = new Set(); for (const item of take(arg)) setAdd(result, item, this); stack.push(result); break;
              }
              case 'BUILD_DICT': {
                if (!Number.isSafeInteger(arg) || arg < 0) throw this._error('E_BYTECODE_ARGUMENT', 'invalid dictionary size');
                this.allocateMemory(arg * 32); const items = take(arg * 2), result = new Map();
                for (let i = 0; i < items.length; i += 2) dictSet(result, items[i], items[i + 1], this);
                stack.push(result); break;
              }
              case 'GET_ITEM': {
                const index = pop(), target = pop();
                stack.push(arg?.optional && target === null ? null : this._access(!!arg?.optional, () => getItem(target, index, this))); break;
              }
              case 'GET_SLICE': { const step = pop(), stop = pop(), start = pop(), target = pop(); stack.push(getSlice(target, start, stop, step, this)); break; }
              case 'GET_ATTR': {
                const target = pop(), name = typeof arg === 'string' ? arg : arg?.name;
                stack.push(arg?.optional && target === null ? null : this._access(!!arg?.optional, () => getAttr(target, name, this))); break;
              }
              case 'SET_ATTR': { const value = pop(), target = pop(); setAttr(target, typeof arg === 'string' ? arg : arg?.name, value, this); break; }
              case 'SET_ITEM': { const value = pop(), index = pop(), target = pop(); setItem(target, index, value, this); break; }
              case 'SET_SLICE': {
                const value = pop(), step = pop(), stop = pop(), start = pop(), target = pop();
                setSlice(target, start, stop, step, value, this); break;
              }
              case 'DELETE_ATTR': deleteAttr(pop(), nameArg(arg), this); break;
              case 'DELETE_ITEM': { const index = pop(), target = pop(); deleteItem(target, index, this); break; }
              case 'DELETE_SLICE': {
                const step = pop(), stop = pop(), start = pop(), target = pop();
                deleteItem(target, new KynSlice(start, stop, step), this); break;
              }
              case 'UNPACK': {
                if (!Number.isSafeInteger(arg) || arg < 0) throw this._error('E_BYTECODE_ARGUMENT', 'invalid unpack size');
                const iterator = iterate(pop(), this), items = [];
                for (let i = 0; i <= arg; i++) { const next = iterator.next(); if (next.done) break; items.push(next.value); }
                if (items.length !== arg) throw new KynException('ValueError', items.length < arg ? 'not enough values to unpack' : 'too many values to unpack');
                for (let i = items.length - 1; i >= 0; i--) stack.push(items[i]); break;
              }
              case 'UNPACK_STAR': {
                const before = arg?.before ?? 0, after = arg?.after ?? 0;
                const items = [...iterate(pop(), this)];
                if (items.length < before + after) throw new KynException('ValueError', 'not enough values to unpack');
                const midStart = before, midEnd = items.length - after;
                for (let i = items.length - 1; i >= midEnd; i--) stack.push(items[i]);
                stack.push(items.slice(midStart, midEnd));
                for (let i = before - 1; i >= 0; i--) stack.push(items[i]);
                break;
              }
              case 'CALL': {
                if (!Array.isArray(arg)) throw this._error('E_BYTECODE_ARGUMENT', 'CALL requires argument descriptors');
                const argc = arg.length;
                if (argc === 0) {
                  stack.push(this._call(pop(), EMPTY_ARGS, EMPTY_MAP)); break;
                }
                if (argc === 1 && arg[0].kind === 'positional') {
                  const a0 = pop();
                  stack.push(this._call(pop(), [a0], EMPTY_MAP)); break;
                }
                if (argc === 2 && arg[0].kind === 'positional' && arg[1].kind === 'positional') {
                  const a1 = pop(), a0 = pop();
                  stack.push(this._call(pop(), [a0, a1], EMPTY_MAP)); break;
                }
                const values = take(argc), callable = pop(), args = [];
                let kwargs = null;
                const keyword = (name, value) => {
                  if (typeof name !== 'string') throw new KynException('TypeError', 'keywords must be strings');
                  if (!kwargs) kwargs = new Map();
                  if (kwargs.has(name)) throw new KynException('TypeError', `multiple values for keyword '${name}'`);
                  kwargs.set(name, value);
                };
                for (let i = 0; i < argc; i++) {
                  const descriptor = arg[i], value = values[i];
                  if (descriptor.kind === 'positional') args.push(value);
                  else if (descriptor.kind === 'keyword') keyword(descriptor.name, value);
                  else if (descriptor.kind === 'star') for (const item of iterate(value, this)) args.push(item);
                  else if (descriptor.kind === 'kwstar') {
                    if (!(value instanceof Map)) throw new KynException('TypeError', '** argument must be a dictionary');
                    for (const [name, item] of value) { this.consumeStep(); keyword(name, item); }
                  } else throw this._error('E_BYTECODE_ARGUMENT', 'invalid call argument kind');
                }
                stack.push(this._call(callable, args, kwargs || EMPTY_MAP)); break;
              }
              case 'MAKE_FUNCTION': {
                if (!arg || !Array.isArray(arg.params)) throw this._error('E_BYTECODE_ARGUMENT', 'invalid function descriptor');
                const names = new Set();
                for (const param of arg.params) {
                  if (typeof param.name !== 'string' || names.has(param.name) || !['posonly', 'positional', 'keyword', 'vararg', 'kwarg'].includes(param.kind)) throw this._error('E_BYTECODE_ARGUMENT', 'invalid function parameter');
                  names.add(param.name);
                }
                const defaults = new Map();
                for (const param of arg.params.filter(param => param.hasDefault).reverse()) defaults.set(param.name, pop());
                const fn = new KynFunction(arg.name, arg.params, arg.code, env.functionClosure || env, defaults, arg.isGenerator, arg.isAsync);
                if (arg.code.definingClass) fn.classNamespace = env;
                stack.push(fn); break;
              }
              case 'RETURN': {
                if (!stack.length) throw this._error('E_BYTECODE_STACK', 'bytecode stack underflow');
                const retVal = stack.pop();
                if (isFunc && !genState && this._tryDepth === 0) return retVal;
                throw new ReturnSignal(retVal);
              }
              case 'YIELD': {
                if (!genState) throw new KynException('SyntaxError', "'yield' outside generator function");
                const yielded = pop();
                genState._pc = pc;
                return { __kynYielded: true, value: yielded };
              }
              case 'AWAIT': {
                const aw = pop();
                if (aw && typeof aw.runSync === 'function') stack.push(aw.runSync(this));
                else if (aw && aw.__kynAwaitable) stack.push(aw.resolveSync());
                else if (aw instanceof KynInstance) {
                  const awaitMethod = getAttr(aw, '__await__', this);
                  const iter = this._call(awaitMethod, [], EMPTY_MAP);
                  const vals = [...iterate(iter, this)];
                  stack.push(vals.length ? vals[vals.length - 1] : null);
                } else {
                  throw new KynException('TypeError', `object ${typeName(aw)} can't be used in 'await' expression`);
                }
                break;
              }
              case 'ITER': stack.push(iterate(pop(), this)); break;
              case 'FOR_NEXT': {
                if (!(stack.at(-1) instanceof KynIterator)) throw this._error('E_BYTECODE_STACK', 'FOR_NEXT requires an iterator');
                const next = stack.at(-1).next();
                if (next.done) { pop(); jump(arg); } else stack.push(next.value);
                break;
              }
              case 'BUILD_CLASS': {
                if (!arg || !Number.isSafeInteger(arg.baseCount) || arg.baseCount < 0) throw this._error('E_BYTECODE_ARGUMENT', 'invalid class descriptor');
                const metaclass = arg.hasMetaclass ? pop() : null;
                const bases = take(arg.baseCount), namespace = new Environment(env);
                namespace.functionClosure = env;
                namespace.set('__module__', chunk.name || '__main__');
                namespace.set('__qualname__', arg.name);
                this._execute(arg.code, namespace);
                if (metaclass !== null) {
                  const nsDict = new Map(namespace.entries());
                  stack.push(this.call(metaclass, [arg.name, new KynTuple(bases), nsDict]));
                } else if (bases.length && bases.every(base => base instanceof KynExceptionType)) {
                  if (bases.length !== 1) throw new KynException('TypeError', 'exception classes require one base');
                  const exceptionType = new KynExceptionType(arg.name, bases[0]);
                  exceptionType.attributes = new Map(namespace.entries()); stack.push(exceptionType);
                } else {
                  const cls = new KynClass(arg.name, namespace, bases);
                  namespace.set('__class__', cls);
                  stack.push(cls);
                }
                break;
              }
              case 'TRY': this._try(arg, env); break;
              case 'RAISE': {
                if (![0, 1, 2].includes(arg)) throw this._error('E_BYTECODE_ARGUMENT', 'invalid RAISE operand');
                let cause = arg === 2 ? pop() : null;
                let exception = arg ? pop() : this._exceptions.at(-1);
                if (!exception) throw new KynException('RuntimeError', 'no active exception to reraise');
                if (exception instanceof KynExceptionType) exception = this.call(exception, []);
                if (!(exception instanceof KynException)) throw new KynException('TypeError', 'exceptions must derive from BaseException');
                if (arg === 2) {
                  if (cause instanceof KynExceptionType) cause = this.call(cause, []);
                  if (cause !== null && !(cause instanceof KynException)) throw new KynException('TypeError', 'exception cause must derive from BaseException');
                  exception.cause = cause;
                }
                exception.span = instruction.span || exception.span;
                throw exception;
              }
              case 'ASSERT': {
                const hasMessage = typeof arg === 'boolean' ? arg : arg?.hasMessage;
                const message = hasMessage ? pop() : '';
                if (!truthy(pop(), this)) throw new KynException('AssertionError', strValue(message, this));
                break;
              }
              case 'IMPORT': this._import(arg, env, chunk.filename); break;
              case 'COMPREHENSION': stack.push(this._comprehension(arg, env)); break;
              case 'FORMAT': stack.push(this._format(arg, env)); break;
              case 'WITH': this._with(arg, env); break;
              case 'DEFER': {
                const activation = this._activations.at(-1);
                if (!activation) throw this._error('E_CONTROL_FLOW', 'defer outside an execution scope');
                activation.defers.push({ code: arg, env }); break;
              }
              case 'HALT': return stack.length ? stack.at(-1) : null;
          }
        }
        return isFunc ? null : (stack.length ? stack.at(-1) : null);
      } catch (error) {
        if (error instanceof KynException && !error.span) error.span = this._span;
        throw error;
      } finally { this.currentChunk = previousChunk; this._span = previousSpan; this._currentEnv = previousEnv; }
    } catch (error) {
      if (error instanceof ReturnSignal) throw error;
      throw this._frame(this._normalize(error), chunk.name, error?.span || this._span || null);
    } finally { this._depth--; }
  }
  _access(optional, action) {
    try { return action(); }
    catch (error) {
      if (optional && error instanceof KynException && ['AttributeError', 'IndexError', 'KeyError'].includes(error.type)) return null;
      throw error;
    }
  }
  _matches(type, error) {
    if (type instanceof KynTuple) return type.items.some(item => this._matches(item, error));
    if (!(type instanceof KynExceptionType)) throw new KynException('TypeError', 'catching classes must derive from BaseException');
    return type.matches(error);
  }
  _try(descriptor, env) {
    this._tryDepth++;
    try {
    let pending = NO_ERROR, completed = false;
    try {
      try { this._execute(descriptor.body, env); completed = true; }
      catch (error) {
        if (!(error instanceof KynException)) throw error;
        let handled = false;
        this._exceptions.push(error);
        try {
          for (const handler of descriptor.handlers || []) {
            if (handler.type === null || this._matches(this._eval(handler.type, env), error)) {
              handled = true;
              if (handler.name) env.set(handler.name, error);
              try { this._execute(handler.body, env); }
              finally { if (handler.name) env.delete(handler.name); }
              break;
            }
          }
        } finally { this._exceptions.pop(); }
        if (!handled) throw error;
      }
      if (completed && descriptor.elseCode) this._execute(descriptor.elseCode, env);
    } catch (error) { pending = error; }
    if (descriptor.finallyCode) {
      const activeException = pending instanceof KynException;
      if (activeException) this._exceptions.push(pending);
      try { this._execute(descriptor.finallyCode, env); }
      catch (error) { pending = error; }
      finally { if (activeException) this._exceptions.pop(); }
    }
    if (pending !== NO_ERROR) throw pending;
    } finally { this._tryDepth--; }
  }
  _with(descriptor, env) {
    this._tryDepth++;
    try {
    const entered = [];
    let pending = NO_ERROR;
    try {
      for (const item of descriptor.items) {
        const context = this._eval(item.context, env);
        const enter = getAttr(context, '__enter__', this), exit = getAttr(context, '__exit__', this);
        const value = this.call(enter, []);
        entered.push(exit);
        if (item.target) env.set(item.target, value);
      }
      this._execute(descriptor.body, env);
    } catch (error) { pending = error; }
    while (entered.length) {
      const exit = entered.pop(), exception = pending instanceof KynException ? pending : null;
      if (exception) this._exceptions.push(exception);
      try {
        const type = exception ? exception.exceptionType || this.builtins.bindings.get(exception.type) || new KynExceptionType(exception.type) : null;
        const suppress = this.call(exit, [type, exception, null]);
        if (exception && truthy(suppress, this)) pending = NO_ERROR;
      } catch (error) { pending = error; }
      finally { if (exception) this._exceptions.pop(); }
    }
    if (pending !== NO_ERROR) throw pending;
    } finally { this._tryDepth--; }
  }
  _import(descriptor, env, filename) {
    if (this.policy) {
      const mod = descriptor?.module;
      if ((mod === 'py_bridge') && !this.policy.pyBridge.allowModules.length) {
        throw new KynException('PermissionError', `Module '${mod}' bị vô hiệu hóa trong chế độ --sandbox (sandbox policy).`);
      }
      if ((mod === 'web' || mod === 'máy_chủ_web') && !this.policy.net.allowDomains.length) {
        throw new KynException('PermissionError', `Module '${mod}' bị vô hiệu hóa trong chế độ --sandbox (sandbox policy).`);
      }
      if ((mod === 'path' || mod === 'đường_dẫn' || mod === 'fs') && !this.policy.fs.read.length && !this.policy.fs.write.length) {
        throw new KynException('PermissionError', `Module '${mod}' bị vô hiệu hóa trong chế độ --sandbox (sandbox policy).`);
      }
    } else if (this.sandbox && ['path', 'đường_dẫn', 'fs', 'web', 'máy_chủ_web', 'py_bridge'].includes(descriptor?.module)) {
      throw new KynException('PermissionError', `Module '${descriptor.module}' bị vô hiệu hóa trong chế độ --sandbox.`);
    }
    if (typeof this.moduleLoader !== 'function') throw new KynException('ImportError', 'no allowed module loader is configured');
    if (!descriptor || typeof descriptor.module !== 'string') throw this._error('E_BYTECODE_ARGUMENT', 'invalid import descriptor');
    this.consumeStep();
    const global = env.globalScope();
    const moduleFilename = global.bindings.get('__file__');
    const module = markModule(this.moduleLoader(descriptor.module, this, typeof moduleFilename === 'string' ? moduleFilename : filename, descriptor, global));
    if (descriptor.names === null) {
      env.set(descriptor.alias || descriptor.module.split('.')[0], module);
      return;
    }
    for (const item of descriptor.names) {
      if (item.name === '*') {
        const names = module.has('__all__') ? [...iterate(module.get('__all__'), this)] : [...module.keys()].filter(name => typeof name === 'string' && !name.startsWith('_') && !name.startsWith('\u0000'));
        for (const name of names) {
          if (typeof name !== 'string' || !module.has(name)) throw new KynException('ImportError', 'invalid module export');
          env.set(name, module.get(name));
        }
      } else {
        if (!module.has(item.name)) throw new KynException('ImportError', `cannot import '${item.name}' from '${descriptor.module}'`);
        env.set(item.alias || item.name, module.get(item.name));
      }
    }
  }
  _assign(target, value, env) {
    this.consumeStep();
    if (typeof target === 'string') { env.set(target, value); return; }
    if (!Array.isArray(target)) throw this._error('E_BYTECODE_ARGUMENT', 'invalid comprehension target');
    this._withDepth('<unpack>', this._span, () => {
      const iterator = iterate(value, this), items = [];
      for (let i = 0; i <= target.length; i++) { const next = iterator.next(); if (next.done) break; items.push(next.value); }
      if (items.length !== target.length) throw new KynException('ValueError', 'wrong number of values to unpack');
      for (let i = 0; i < target.length; i++) this._assign(target[i], items[i], env);
    });
  }
  _comprehension(descriptor, parent) {
    const env = new Environment(parent);
    const result = descriptor.kind === 'list' ? [] : descriptor.kind === 'set' ? new Set() : descriptor.kind === 'dict' ? new Map() : null;
    if (!result) throw this._error('E_BYTECODE_ARGUMENT', 'invalid comprehension kind');
    const visit = index => this._withDepth('<comprehension>', this._span, () => {
      if (index === descriptor.clauses.length) {
        if (result instanceof Map) {
          const key = this._eval(descriptor.key, env), value = this._eval(descriptor.element, env);
          dictSet(result, key, value, this);
        } else {
          const value = this._eval(descriptor.element, env);
          if (result instanceof Set) setAdd(result, value, this); else result.push(value);
        }
        return;
      }
      const clause = descriptor.clauses[index];
      for (const value of iterate(this._eval(clause.iter, env), this)) {
        this._assign(clause.target, value, env);
        if ((clause.filters || []).every(filter => truthy(this._eval(filter, env), this))) visit(index + 1);
      }
    });
    visit(0);
    return result;
  }
  _format(parts, env) {
    if (!Array.isArray(parts)) throw this._error('E_BYTECODE_ARGUMENT', 'invalid format descriptor');
    let result = '';
    for (const part of parts) {
      this.consumeStep();
      if (Object.hasOwn(part, 'text')) {
        if (typeof part.text !== 'string') throw this._error('E_BYTECODE_ARGUMENT', 'format literal must be a string');
        result += part.text;
      } else {
        let value = this._eval(part.code, env);
        if (part.conversion === 's') value = strValue(value, this);
        else if (part.conversion === 'r') value = repr(value, this);
        else if (part.conversion !== null && part.conversion !== undefined) throw new KynException('ValueError', 'invalid format conversion');
        result += this._formatValue(value, part.spec || '');
      }
      if (result.length > 10000000) throw new KynException('MemoryError', 'formatted string is too large');
    }
    return result;
  }
  _formatValue(value, spec) {
    if (!spec) return strValue(value, this);
    if (value instanceof KynInstance) {
      const result = this.call(getAttr(value, '__format__', this), [spec]);
      if (typeof result !== 'string') throw new KynException('TypeError', '__format__ returned non-string');
      return result;
    }
    const match = /^(?:(.)([<>=^])|([<>=^]))?([+ -])?(#)?(0)?(\d+)?([,_])?(?:\.(\d+))?([bcdeEfFgGnosxX%])?$/u.exec(spec);
    if (!match) throw new KynException('ValueError', `invalid format specifier '${spec}'`);
    const [, suppliedFill, suppliedAlign, simpleAlign, signOption, alternate, zero, widthText, grouping, precisionText, suppliedType] = match;
    const isString = typeof value === 'string';
    const width = Number(widthText || 0), precision = precisionText === undefined ? null : Number(precisionText);
    if (!Number.isSafeInteger(width) || width > 10000000) throw new KynException('ValueError', 'format width is too large');
    this.consumeStep(width);
    const align = suppliedAlign || simpleAlign || (zero && !isString ? '=' : isString ? '<' : '>');
    const fill = suppliedFill || (zero ? '0' : ' '), type = suppliedType || (isString ? 's' : precision === null ? typeof value === 'bigint' || typeof value === 'boolean' ? 'd' : '' : 'g');
    let text;
    if (isString) {
      if (type !== 's' || signOption || alternate || align === '=') throw new KynException('ValueError', 'invalid string format');
      text = precision === null ? value : Array.from(value).slice(0, precision).join('');
    } else if (['b', 'c', 'd', 'o', 'x', 'X', 'n'].includes(type)) {
      const number = integer(value), negative = number < 0n, magnitude = negative ? -number : number;
      if (precision !== null) throw new KynException('ValueError', 'precision not allowed in integer format');
      if (type === 'c') {
        if (number < 0n || number > 0x10ffffn) throw new KynException('OverflowError', 'character code out of range');
        text = String.fromCodePoint(Number(number));
      } else {
        const base = type === 'b' ? 2 : type === 'o' ? 8 : type === 'x' || type === 'X' ? 16 : 10;
        const prefix = alternate && base !== 10 ? base === 2 ? '0b' : base === 8 ? '0o' : type === 'X' ? '0X' : '0x' : '';
        const digits = type === 'X' ? magnitude.toString(base).toUpperCase() : magnitude.toString(base);
        text = (negative ? '-' : signOption === '+' ? '+' : signOption === ' ' ? ' ' : '') + prefix + digits;
      }
    } else {
      if (typeName(value) !== 'float' && !['bigint', 'boolean'].includes(typeof value)) throw new KynException('TypeError', 'unsupported value for formatting');
      if (!['', 'e', 'E', 'f', 'F', 'g', 'G', '%'].includes(type)) throw new KynException('ValueError', 'unknown numeric format code');
      let number = Number(value);
      if (!Number.isFinite(number) && typeof value === 'bigint') throw new KynException('OverflowError', 'integer too large to convert to float');
      if (precision !== null && (!Number.isSafeInteger(precision) || precision > 100)) throw new KynException('ValueError', 'float format precision must not exceed 100');
      const p = precision ?? 6, negative = number < 0 || Object.is(number, -0);
      number = Math.abs(number);
      let digits = type.toLowerCase() === 'f' ? number.toFixed(p) : type.toLowerCase() === 'e' ? number.toExponential(p)
        : type.toLowerCase() === 'g' ? number.toPrecision(Math.max(1, p)) : type === '%' ? (number * 100).toFixed(p) + '%' : strValue(value, this);
      if (!Number.isFinite(number) && type !== '') digits = (Number.isNaN(number) ? 'nan' : 'inf') + (type === '%' ? '%' : '');
      if (type.toLowerCase() === 'g' && !alternate && digits.includes('.')) digits = digits.replace(/(\.\d*?)0+(e|$)/i, '$1$2').replace(/\.(e|$)/i, '$1');
      if (type === 'E' || type === 'F' || type === 'G') digits = digits.toUpperCase();
      text = type === '' ? digits : (negative ? '-' : signOption === '+' ? '+' : signOption === ' ' ? ' ' : '') + digits;
      if (type === '' && !negative && (signOption === '+' || signOption === ' ')) text = signOption + text;
    }
    if (grouping && !isString) {
      const m = /^([+-]?)(\d+)(.*)$/u.exec(text);
      if (m) text = m[1] + m[2].replace(/\B(?=(\d{3})+(?!\d))/g, grouping) + m[3];
    }
    const padding = Math.max(0, width - Array.from(text).length);
    if (align === '<') return text + fill.repeat(padding);
    if (align === '^') return fill.repeat(Math.floor(padding / 2)) + text + fill.repeat(Math.ceil(padding / 2));
    if (align === '=') {
      const prefix = /^[+ -]?(?:0[bBoOxX])?/.exec(text)[0];
      return prefix + fill.repeat(padding) + text.slice(prefix.length);
    }
    return fill.repeat(padding) + text;
  }
}
