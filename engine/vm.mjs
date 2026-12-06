import { t } from './i18n.mjs';
import { KynError } from './diagnostics.mjs';
import { validateChunk } from './artifact.mjs';
import { tryCompileWasmFunction, WASM_FALLBACK } from './wasm_offload.mjs';
import { captureSnapshot, restoreSnapshot, Snapshot, NO_ERROR } from './snapshot.mjs';
import {
  Environment, NativeFunction, KynFunction, KynBoundMethod, KynClass, KynInstance, HostResourceRegistry,
  KynTuple, KynSlice, KynException, KynExceptionType, KynIterator, KynGenerator, KynCoroutine, integer, typeName,
  truthy, repr, strValue, binary, unary, compare, iterate, getItem, setItem,
  getSlice, getAttr, special, setAttr, dictSet, setAdd, markModule, withValueContext,
  inplace, setSlice, deleteAttr, deleteItem, floatValue,
} from './values.mjs';

const EXCEPTION_NAMES = [
  'BaseException', 'Exception', 'ArithmeticError', 'ZeroDivisionError', 'OverflowError',
  'LookupError', 'IndexError', 'KeyError', 'TypeError', 'ValueError', 'NameError',
  'UnboundLocalError', 'AttributeError', 'RuntimeError', 'RecursionError', 'StopIteration',
  'AssertionError', 'ImportError', 'ModuleNotFoundError', 'NotImplementedError',
  'SyntaxError', 'MemoryError', 'OSError', 'FileNotFoundError',
];

const EMPTY_MAP = new Map();
const EMPTY_ARGS = Object.freeze([]);

export class VirtualMachine {
  constructor({
    builtins = {}, stdout, maxSteps = 1e7, maxFrames = 256, maxMemoryBytes = 128 * 1024 * 1024,
    maxWallTimeMs = null, moduleLoader, sandbox = false, policy = null, policyChecker = null,
    wasmOffload = false, autoPreempt = false, trace = false, traceLimit = 1000,
    hostId = 'local', hostRegistry = null, sealedKey = null,
  } = {}) {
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
    this.frames = [];
    this._active = 0;
    this._nativeDepth = 0;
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
    this.autoPreempt = Boolean(autoPreempt);
    this.traceEnabled = Boolean(trace || policy?.trace);
    this.traceLimit = Number.isSafeInteger(traceLimit) && traceLimit > 0 ? traceLimit : (policy?.traceLimit ?? 1000);
    this._traceBuffer = [];
    this._traceHead = 0;
    this._wasmHits = 0;
    this._netRequests = 0;
    this._wallStart = 0;
    this._lastWallTimeMs = 0;
    this._wasmCache = new WeakMap();
    this._suspended = null;
    this.hostId = typeof hostId === 'string' && hostId.trim() ? hostId.trim() : 'local';
    this.hostRegistry = hostRegistry || new HostResourceRegistry();
    this.sealedKey = sealedKey || null;
    this._nativeRegistry = new Map();
    this._indexBuiltins();
  }

  _indexBuiltins() {
    for (const [name, val] of this.builtins.bindings) {
      if (val instanceof NativeFunction) this._nativeRegistry.set(val.name || name, val);
    }
  }

  registerNativeModules(modulesMap) {
    if (!modulesMap) return;
    for (const [modName, mod] of modulesMap.entries()) {
      if (mod instanceof Map) {
        for (const [k, v] of mod.entries()) {
          if (v instanceof NativeFunction) {
            const fullKey = `${modName}.${k}`;
            if (!this._nativeRegistry.has(fullKey)) this._nativeRegistry.set(fullKey, v);
            const shortKey = v.name || k;
            if (!this._nativeRegistry.has(shortKey)) this._nativeRegistry.set(shortKey, v);
          }
        }
      }
    }
  }

  _resolveNativeFunction(name) {
    if (this._nativeRegistry.has(name)) return this._nativeRegistry.get(name);
    for (const [, val] of this.builtins.bindings) {
      if (val instanceof NativeFunction && val.name === name) return val;
    }
    return null;
  }

  get isSuspended() {
    return this._suspended !== null;
  }

  suspend(value = null, reason = 'suspend', extra = {}) {
    this._suspended = {
      reason,
      value,
      pushResumeValue: true,
      targetHost: extra?.targetHost ?? null,
      sourceHost: extra?.sourceHost ?? this.hostId,
    };
    return null;
  }

  freeze({ includeChunks = false } = {}) {
    const info = this._suspended || { reason: 'manual', value: null, pushResumeValue: false };
    return captureSnapshot(this, {
      reason: info.reason,
      suspendValue: info.value ?? null,
      pushResumeValue: Boolean(info.pushResumeValue),
      includeChunks: Boolean(includeChunks),
      sourceHost: info.sourceHost ?? this.hostId,
      targetHost: info.targetHost ?? null,
    });
  }

  allocateMemory(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0 || this.memoryBytes + bytes > this.maxMemoryBytes) {
      const attempted = this.memoryBytes + bytes;
      this.memoryBytes = this.maxMemoryBytes + 1;
      throw this._error('E_MEMORY_LIMIT', t('vm.memory_limit', attempted, this.maxMemoryBytes));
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
      if (++this.steps > this.maxSteps && !this.autoPreempt) {
        this.steps = this.maxSteps + 1;
        throw this._error('E_STEP_LIMIT', t('vm.step_limit', this.maxSteps));
      }
      return;
    }
    const next = this.steps + Math.ceil(amount);
    if (!Number.isFinite(amount) || amount < 0 || (next > this.maxSteps && !this.autoPreempt)) {
      this.steps = this.maxSteps + 1;
      throw this._error('E_STEP_LIMIT', t('vm.step_limit', this.maxSteps));
    }
    this.steps = next;
  }

  _error(code, message, span = this._span) { return new KynError(code, message, span); }

  _normalize(error) {
    if (error instanceof KynError || error instanceof KynException) return error;
    if (error instanceof RangeError && /stack|recursion/i.test(error.message)) {
      return this._error('E_RECURSION_LIMIT', 'host recursion safety limit exceeded');
    }
    return new KynException(
      error instanceof TypeError ? 'TypeError' : error instanceof RangeError ? 'ValueError' : 'RuntimeError',
      error instanceof Error ? error.message : 'native operation failed',
    );
  }

  _frame(error, name, span) {
    if (error instanceof KynError || error instanceof KynException) {
      if (!Array.isArray(error.frames)) error.frames = [];
      error.frames.push({ name: name || '<module>', span: span || null });
    }
    return error;
  }

  _makeFrame(opts) {
    return {
      kind: opts.kind || 'block',
      name: opts.name || '<block>',
      fn: opts.fn || null,
      chunk: opts.chunk || null,
      ip: opts.ip ?? 0,
      stack: opts.stack || [],
      env: opts.env || null,
      defers: opts.defers || [],
      isActivation: Boolean(opts.isActivation),
      isFunc: Boolean(opts.isFunc),
      returnInstance: opts.returnInstance || null,
      tryDescriptor: opts.tryDescriptor || null,
      tryPhase: opts.tryPhase || null,
      tryHandlerIdx: opts.tryHandlerIdx ?? 0,
      tryCompleted: Boolean(opts.tryCompleted),
      tryPendingError: opts.tryPendingError !== undefined ? opts.tryPendingError : NO_ERROR,
      tryPendingReturn: opts.tryPendingReturn || null,
      tryBoundHandlerName: opts.tryBoundHandlerName || null,
      tryPushedException: Boolean(opts.tryPushedException),
      withDescriptor: opts.withDescriptor || null,
      withPhase: opts.withPhase || null,
      withEntered: opts.withEntered || [],
      withItemIdx: opts.withItemIdx ?? 0,
      withPendingError: opts.withPendingError !== undefined ? opts.withPendingError : NO_ERROR,
      withPendingReturn: opts.withPendingReturn || null,
      withPushedException: Boolean(opts.withPushedException),
      deferActive: Boolean(opts.deferActive),
      deferPendingError: opts.deferPendingError !== undefined ? opts.deferPendingError : NO_ERROR,
      deferPendingReturn: opts.deferPendingReturn || null,
      deferPushedException: Boolean(opts.deferPushedException),
      hofState: opts.hofState || null,
      compDescriptor: opts.compDescriptor || null,
      compState: opts.compState || null,
      genState: opts.genState || null,
    };
  }

  _pushFrame(frame) {
    if (this.frames.length + this._nativeDepth >= this.maxFrames) {
      throw this._frame(this._error('E_RECURSION_LIMIT', t('vm.frame_limit', this.maxFrames), this._span), frame.name, this._span);
    }
    this.frames.push(frame);
    return frame;
  }

  _boundary(action, translate = true) {
    const outermost = this._active === 0;
    if (outermost) {
      this.steps = 0;
      this.memoryBytes = 0;
      this._span = null;
      this._currentEnv = null;
      this._suspended = null;
      this.frames = [];
      this._exceptions = [];
      this._nativeDepth = 0;
      this._wallStart = performance.now();
    }
    this._active++;
    try { return withValueContext(this, action); }
    catch (raw) {
      const error = this._normalize(raw);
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

  run(chunk, globals = {}) {
    return this._boundary(() => {
      this._prepare(chunk);
      const env = globals instanceof Environment ? globals : new Environment(this.builtins, globals);
      if (!env.parent && env !== this.builtins) env.parent = this.builtins;
      const stopDepth = this.frames.length;
      this._pushFrame(this._makeFrame({
        kind: 'module',
        name: chunk?.name || '<module>',
        chunk,
        env,
        isActivation: true,
      }));
      this._trampoline(stopDepth);
      return env;
    });
  }

  runWithPreemption(chunk, globals = {}, options = {}) {
    const prevPreempt = this.autoPreempt;
    this.autoPreempt = true;
    try {
      let moduleEnv = null;
      let lastVal = null;
      this._boundary(() => {
        this._prepare(chunk);
        const env = globals instanceof Environment ? globals : new Environment(this.builtins, globals);
        if (!env.parent && env !== this.builtins) env.parent = this.builtins;
        moduleEnv = env;
        this._pushFrame(this._makeFrame({
          kind: 'module',
          name: chunk?.name || '<module>',
          chunk,
          env,
          isActivation: true,
        }));
        lastVal = this._trampoline(0);
      });
      if (this._suspended) {
        return { status: 'suspended', reason: this._suspended.reason, targetHost: this._suspended.targetHost ?? null, snapshot: this.freeze({ includeChunks: Boolean(options.includeChunks) }) };
      }
      return { status: 'completed', env: moduleEnv, result: lastVal };
    } finally {
      this.autoPreempt = prevPreempt;
    }
  }

  resume(snapshot, resumeValue = null, options = {}) {
    const prevPreempt = this.autoPreempt;
    if (options.autoPreempt !== undefined) this.autoPreempt = Boolean(options.autoPreempt);
    if (typeof options.hostId === 'string' && options.hostId.trim()) this.hostId = options.hostId.trim();
    if (options.hostRegistry) this.hostRegistry = options.hostRegistry;
    if (options.sealedKey !== undefined) this.sealedKey = options.sealedKey;
    try {
      let result = null;
      let rootEnv = null;
      this._boundary(() => {
        const restored = restoreSnapshot(this, snapshot, { chunk: options.chunk || null });
        this.frames = restored.frames;
        this._exceptions = restored.exceptions;
        this._suspended = null;
        for (const f of this.frames) {
          if (f.chunk) this._prepare(f.chunk);
        }
        rootEnv = this.frames[0]?.env || null;
        if (restored.pushResumeValue && this.frames.length > 0) {
          this.frames[this.frames.length - 1].stack.push(resumeValue);
        }
        result = this._trampoline(0);
      });
      if (this._suspended) {
        return { status: 'suspended', reason: this._suspended.reason, targetHost: this._suspended.targetHost ?? null, snapshot: this.freeze({ includeChunks: Boolean(options.includeChunks) }) };
      }
      return { status: 'completed', env: rootEnv, result };
    } finally {
      this.autoPreempt = prevPreempt;
    }
  }

  execute(chunk, env = new Environment(this.builtins)) {
    return this._boundary(() => {
      this._prepare(chunk);
      if (!(env instanceof Environment)) env = new Environment(this.builtins, env);
      if (!env.parent && env !== this.builtins) env.parent = this.builtins;
      const stopDepth = this.frames.length;
      this._pushFrame(this._makeFrame({
        kind: 'eval',
        name: chunk?.name || '<expression>',
        chunk,
        env,
        isActivation: stopDepth === 0,
        isFunc: true,
      }));
      return this._trampoline(stopDepth);
    });
  }

  call(callable, args = [], kwargs = new Map()) {
    return this._boundary(() => {
      if (!Array.isArray(args) || !(kwargs instanceof Map)) throw new KynException('TypeError', 'call requires an argument Array and keyword Map');
      for (const key of kwargs.keys()) if (typeof key !== 'string') throw new KynException('TypeError', 'keywords must be strings');
      const stopDepth = this.frames.length;
      const syncResult = this._dispatchCall(callable, args, kwargs, { inlineAllowed: true });
      if (this._suspended) return null;
      if (this.frames.length > stopDepth) {
        return this._trampoline(stopDepth);
      }
      return syncResult;
    }, false);
  }

  _dispatchCall(callable, args, kwargs, { callerFrame = null, inlineAllowed = false } = {}) {
    this.consumeStep();
    const span = this._span;
    const callName = callable?.name || typeName(callable);
    if (this.frames.length + this._nativeDepth >= this.maxFrames) {
      throw this._frame(this._error('E_RECURSION_LIMIT', t('vm.frame_limit', this.maxFrames), span), callName, span);
    }

    // Unwrap bound methods and functools.partial iteratively
    while (callable instanceof KynBoundMethod || (callable instanceof NativeFunction && callable._kynPartial)) {
      if (callable instanceof KynBoundMethod) {
        args = [callable.self, ...args];
        callable = callable.callable;
      } else {
        const p = callable._kynPartial;
        args = [...p.boundArgs, ...args];
        if (p.boundKwargs && p.boundKwargs.size > 0) {
          const merged = new Map(p.boundKwargs);
          for (const [k, v] of kwargs) merged.set(k, v);
          kwargs = merged;
        }
        callable = p.fn;
      }
    }

    if (callable instanceof NativeFunction) {
      // Check for VM-frame higher-order functions (sorted with key, functools.reduce)
      if (callable._kynHofKind === 'list' && args.length === 1 && kwargs.size === 0) {
        const it = iterate(args[0], this);
        if (it.state && (it.state.kind === 'map_hof' || it.state.kind === 'filter_hof')) {
          this._pushFrame(this._makeFrame({
            kind: 'hof_collect',
            name: 'list',
            hofState: { iter: it, result: [], waitingForCallback: false, pendingItem: null },
          }));
          return undefined;
        }
      }
      if (callable._kynHofKind === 'sorted') {
        const keyFn = kwargs.get('key') ?? null;
        if ((keyFn instanceof KynFunction || keyFn instanceof KynBoundMethod) && args.length === 1) {
          const items = [...iterate(args[0], this)];
          const reverse = truthy(kwargs.get('reverse') ?? false, this);
          this._pushFrame(this._makeFrame({
            kind: 'hof_sort',
            name: 'sorted',
            hofState: { items, keyFn, reverse, keys: [], idx: 0, targetList: null, waitingForKey: false },
          }));
          return undefined;
        }
      }
      if (callable._kynHofKind === 'reduce') {
        if (args.length >= 2 && args.length <= 3 && args[0] instanceof KynFunction) {
          const iter = iterate(args[1], this);
          let acc = null;
          let initialized = false;
          if (args.length === 3) {
            acc = args[2];
            initialized = true;
          } else {
            const first = iter.next();
            if (first.done) throw new KynException('TypeError', 'reduce() of empty iterable with no initial value.');
            acc = first.value;
            initialized = true;
          }
          this._pushFrame(this._makeFrame({
            kind: 'hof_reduce',
            name: 'functools.reduce',
            hofState: { fn: args[0], iter, acc, initialized, waitingForCallback: false },
          }));
          return undefined;
        }
      }

      this._nativeDepth++;
      let value;
      try { value = callable.callback(args, kwargs, this); } finally { this._nativeDepth--; }
      this._checkWallTime();
      if (this._suspended) return null;
      if (value instanceof Promise) throw new KynException('TypeError', 'asynchronous native functions are not supported');
      if (value !== undefined && typeName(value) === 'unsupported host value' && !(value instanceof KynIterator) && !value?.__kynAwaitable) {
        throw new KynException('TypeError', 'native function returned an unsupported host value');
      }
      const normalized = value === undefined ? null : typeof value === 'number' ? floatValue(value) : value;
      if (callerFrame) callerFrame.stack.push(normalized);
      return normalized;
    }

    if (callable instanceof KynExceptionType) {
      if (kwargs.size) throw new KynException('TypeError', `${callable.name}() does not take keyword arguments`);
      const exception = new KynException(callable, args.length === 0 ? '' : args.length === 1 ? strValue(args[0], this) : strValue(new KynTuple(args), this));
      exception.args = new KynTuple(args);
      if (callerFrame) callerFrame.stack.push(exception);
      return exception;
    }

    if (callable instanceof KynClass) {
      const instance = new KynInstance(callable);
      let init = null;
      try { init = getAttr(instance, '__init__', this); }
      catch (error) { if (!(error instanceof KynException) || error.type !== 'AttributeError') throw error; }
      if (init) {
        if (init instanceof KynBoundMethod && init.callable instanceof KynFunction && !init.callable.isGenerator && !init.callable.isAsync) {
          this._prepare(init.callable.code);
          const env = this._bind(init.callable, [init.self, ...args], kwargs);
          this._pushFrame(this._makeFrame({
            kind: 'function',
            name: init.callable.name || `${callable.name}.__init__`,
            fn: init.callable,
            chunk: init.callable.code,
            env,
            isActivation: true,
            isFunc: true,
            returnInstance: instance,
          }));
          return undefined;
        }
        const stopDepth = this.frames.length;
        const returned = this._dispatchCall(init, args, kwargs, { inlineAllowed: true });
        if (this.frames.length > stopDepth) {
          const top = this.frames[this.frames.length - 1];
          top.returnInstance = instance;
          return undefined;
        }
        if (this._suspended) return null;
        if (returned !== null) throw new KynException('TypeError', '__init__() should return None');
      } else if (args.length || kwargs.size) {
        throw new KynException('TypeError', `${callable.name}() takes no arguments`);
      }
      if (callerFrame) callerFrame.stack.push(instance);
      return instance;
    }

    if (callable instanceof KynInstance) {
      const callMethod = getAttr(callable, '__call__', this);
      return this._dispatchCall(callMethod, args, kwargs, { callerFrame, inlineAllowed });
    }

    if (!(callable instanceof KynFunction)) {
      throw new KynException('TypeError', `'${typeName(callable)}' object is not callable`);
    }

    // Optional WASM offload ONLY for pure leaf functions when autoPreempt is off
    if (kwargs.size === 0 && !callable.isGenerator && !callable.isAsync && !this.autoPreempt) {
      let wasmInvoke = callable._wasmInvoke;
      if (wasmInvoke === undefined && this.wasmOffload) {
        if (this._wasmCache.has(callable)) wasmInvoke = this._wasmCache.get(callable);
        else {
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
          if (callerFrame) callerFrame.stack.push(wasmResult);
          return wasmResult;
        }
      }
    }

    if (this.traceEnabled) this._recordTrace({ step: this.steps, line: span?.line ?? null, call: callName, wasm: false, memoryBytes: this.memoryBytes });
    this._prepare(callable.code);
    const env = this._bind(callable, args, kwargs);
    if (callable.isGenerator) {
      const gen = new KynGenerator(this, callable, env);
      if (callerFrame) callerFrame.stack.push(gen);
      return gen;
    }
    if (callable.isAsync) {
      const coro = new KynCoroutine(this, callable, env);
      if (callerFrame) callerFrame.stack.push(coro);
      return coro;
    }

    this._pushFrame(this._makeFrame({
      kind: 'function',
      name: callable.name || '<lambda>',
      fn: callable,
      chunk: callable.code,
      env,
      isActivation: true,
      isFunc: true,
    }));
    return undefined;
  }

  _stepGenerator(gen, sentValue = null, throwExc = null) {
    if (gen._done) {
      if (throwExc) throw throwExc;
      return { done: true, value: undefined };
    }
    if (!gen._started && sentValue !== null && !throwExc) {
      throw new KynException('TypeError', "can't send non-None value to a just-started generator");
    }
    const stopDepth = this.frames.length;
    if (gen._savedFrames && gen._savedFrames.length) {
      for (const sf of gen._savedFrames) this._pushFrame(sf);
      gen._savedFrames = null;
    } else {
      const frame = this._makeFrame({
        kind: 'function',
        name: gen._fn.name || '<generator>',
        fn: gen._fn,
        chunk: gen._chunk,
        ip: gen._pc,
        stack: gen._stack,
        env: gen._env,
        isActivation: true,
        isFunc: true,
        genState: gen,
      });
      this._pushFrame(frame);
    }
    if (throwExc) {
      if (!gen._started) {
        this.frames.length = stopDepth;
        gen._done = true;
        throw throwExc;
      }
      try {
        this._unwindError(throwExc, stopDepth);
      } catch (uncaught) {
        this.frames.length = stopDepth;
        gen._done = true;
        throw uncaught;
      }
    } else if (gen._started) {
      this.frames[this.frames.length - 1].stack.push(sentValue);
    } else {
      gen._started = true;
    }
    try {
      const res = this._trampoline(stopDepth);
      if (this._suspended) return { done: false, value: null, suspended: true };
      if (res && res.__kynYielded) {
        return { done: false, value: res.value };
      }
      gen._done = true;
      return { done: true, value: res === undefined ? undefined : res };
    } catch (error) {
      gen._done = true;
      throw error;
    }
  }

  _unwindReturn(value, stopDepth) {
    while (this.frames.length > stopDepth) {
      const top = this.frames[this.frames.length - 1];
      if (top.kind === 'defer_body' || top.kind === 'eval' || top.kind === 'module') {
        if (top.isActivation && top.defers.length > 0 && !top.deferActive) {
          top.deferActive = true;
          top.deferPendingReturn = { active: true, value };
          top.deferPendingError = NO_ERROR;
          return { action: 'continue' };
        }
        return this._finishFrame(top, value, stopDepth);
      }
      if (top.kind === 'try_ctrl') {
        if (top.tryPhase === 'handler' && top.tryBoundHandlerName) {
          try { top.env.delete(top.tryBoundHandlerName); } catch {}
          top.tryBoundHandlerName = null;
        }
        if (top.tryPushedException) {
          this._exceptions.pop();
          top.tryPushedException = false;
        }
        if (top.tryDescriptor.finallyCode && top.tryPhase !== 'finally') {
          top.tryPendingReturn = { active: true, value };
          top.tryPendingError = NO_ERROR;
          top.tryPhase = 'finally';
          this._pushFrame(this._makeFrame({
            kind: 'block',
            name: '<finally>',
            chunk: top.tryDescriptor.finallyCode,
            env: top.env,
          }));
          return { action: 'continue' };
        }
        this.frames.pop();
        continue;
      }
      if (top.kind === 'with_ctrl') {
        if (top.withEntered.length > 0 && top.withPhase !== 'exit') {
          top.withPendingReturn = { active: true, value };
          top.withPendingError = NO_ERROR;
          top.withPhase = 'exit';
          return { action: 'continue' };
        }
        this.frames.pop();
        continue;
      }
      if (top.isFunc) {
        if (top.defers.length > 0 && !top.deferActive) {
          top.deferActive = true;
          top.deferPendingReturn = { active: true, value };
          top.deferPendingError = NO_ERROR;
          return { action: 'continue' };
        }
        return this._finishFrame(top, value, stopDepth);
      }
      this.frames.pop();
    }
    throw this._error('E_CONTROL_FLOW', 'return outside a function');
  }

  _finishFrame(frame, value, stopDepth) {
    if (frame.returnInstance) {
      if (value !== null && value !== undefined) {
        throw new KynException('TypeError', '__init__() should return None');
      }
      value = frame.returnInstance;
    }
    if (frame.genState) {
      frame.genState._done = true;
    }
    this.frames.pop();
    if (this.frames.length > stopDepth) {
      const caller = this.frames[this.frames.length - 1];
      if (caller.kind === 'hof_reduce') {
        caller.hofState.acc = value;
        caller.hofState.waitingForCallback = false;
      } else if (caller.kind === 'hof_sort') {
        caller.hofState.keys.push(value);
        caller.hofState.idx++;
        caller.hofState.waitingForKey = false;
      } else if (caller.kind === 'hof_collect') {
        caller.hofState.lastResult = value;
        caller.hofState.hasResult = true;
      } else if (caller.kind === 'hof_filter') {
        caller.hofState.lastPredResult = value;
        caller.hofState.waitingForPred = false;
      } else if (caller.kind === 'with_ctrl' && caller.withPhase === 'exit') {
        caller.hofState = { exitResult: value };
      } else {
        if (caller.pendingPostOp === 'bool') {
          value = truthy(value, this);
          caller.pendingPostOp = null;
        } else if (caller.pendingPostOp === 'not_bool') {
          value = !truthy(value, this);
          caller.pendingPostOp = null;
        }
        caller.stack.push(value);
      }
    }
    return { action: 'done', value };
  }

  _unwindError(rawError, stopDepth) {
    const error = this._normalize(rawError);
    if (error instanceof KynException && !error.span) error.span = this._span;

    while (this.frames.length > stopDepth) {
      const top = this.frames[this.frames.length - 1];
      if (top.kind === 'try_ctrl') {
        if (top.tryPhase === 'body') {
          if (error instanceof KynException) {
            top.tryPhase = 'match_handler';
            top.tryHandlerIdx = 0;
            top.tryPendingError = error;
            this._exceptions.push(error);
            top.tryPushedException = true;
            return { action: 'continue' };
          }
          // Non-KynException (e.g. KynError) skips except handlers, still runs finally
          if (top.tryDescriptor.finallyCode) {
            top.tryPhase = 'finally';
            top.tryPendingError = error;
            top.tryPendingReturn = null;
            this._pushFrame(this._makeFrame({
              kind: 'block', name: '<finally>', chunk: top.tryDescriptor.finallyCode, env: top.env,
            }));
            return { action: 'continue' };
          }
          this.frames.pop();
          continue;
        }
        if (top.tryPhase === 'handler') {
          if (top.tryBoundHandlerName) {
            try { top.env.delete(top.tryBoundHandlerName); } catch {}
            top.tryBoundHandlerName = null;
          }
        }
        if (top.tryPushedException) {
          this._exceptions.pop();
          top.tryPushedException = false;
        }
        if (top.tryDescriptor.finallyCode && top.tryPhase !== 'finally') {
          top.tryPhase = 'finally';
          top.tryPendingError = error;
          top.tryPendingReturn = null;
          if (error instanceof KynException) {
            this._exceptions.push(error);
            top.tryPushedException = true;
          }
          this._pushFrame(this._makeFrame({
            kind: 'block', name: '<finally>', chunk: top.tryDescriptor.finallyCode, env: top.env,
          }));
          return { action: 'continue' };
        }
        this.frames.pop();
        continue;
      }

      if (top.kind === 'with_ctrl') {
        if (top.withPhase !== 'exit') {
          if (top.withPhase === 'enter_wait') {
            top.withEntered.pop();
            top.hofState = null;
          }
          top.withPendingError = error;
          top.withPendingReturn = null;
          top.withPhase = 'exit';
          return { action: 'continue' };
        }
        // Error happened inside __exit__ itself
        if (top.withPushedException) {
          this._exceptions.pop();
          top.withPushedException = false;
        }
        top.withPendingError = error;
        top.withPendingReturn = null;
        // Continue exiting remaining context managers if any
        if (top.withEntered.length > 0) return { action: 'continue' };
        this.frames.pop();
        continue;
      }

      if (top.isActivation && top.defers.length > 0 && !top.deferActive) {
        top.deferActive = true;
        top.deferPendingError = error;
        top.deferPendingReturn = null;
        if (error instanceof KynException) {
          this._exceptions.push(error);
          top.deferPushedException = true;
        }
        return { action: 'continue' };
      }

      if (top.isActivation && top.deferActive) {
        if (top.deferPushedException) {
          this._exceptions.pop();
          top.deferPushedException = false;
        }
        top.deferPendingError = error;
        top.deferPendingReturn = null;
        if (top.defers.length > 0) {
          if (error instanceof KynException) {
            this._exceptions.push(error);
            top.deferPushedException = true;
          }
          return { action: 'continue' };
        }
        this.frames.pop();
        this._frame(error, top.name, error?.span || this._span || null);
        continue;
      }

      this.frames.pop();
      this._frame(error, top.name, error?.span || this._span || null);
    }
    throw error;
  }

  _trampoline(stopDepth = 0) {
    let lastResult = null;
    while (this.frames.length > stopDepth) {
      if (this._suspended) return null;
      const frame = this.frames[this.frames.length - 1];
      this.currentChunk = frame.chunk;
      this._currentEnv = frame.env;

      try {
        // 1. Handle active defer queue on activation frame
        if (frame.deferActive) {
          if (frame.defers.length > 0) {
            const deferred = frame.defers.pop();
            this._pushFrame(this._makeFrame({
              kind: 'defer_body',
              name: '<defer>',
              chunk: deferred.code,
              env: deferred.env,
            }));
            continue;
          }
          if (frame.deferPushedException) {
            this._exceptions.pop();
            frame.deferPushedException = false;
          }
          if (frame.deferPendingError !== NO_ERROR) {
            const err = frame.deferPendingError;
            this.frames.pop();
            this._unwindError(err, stopDepth);
            continue;
          }
          if (frame.deferPendingReturn?.active) {
            const retVal = frame.deferPendingReturn.value;
            const res = this._finishFrame(frame, retVal, stopDepth);
            lastResult = res.value;
            continue;
          }
          const finalVal = frame.isFunc ? null : (frame.stack.length ? frame.stack.at(-1) : null);
          const res = this._finishFrame(frame, finalVal, stopDepth);
          lastResult = res.value;
          continue;
        }

        // 2. Handle try_ctrl state machine
        if (frame.kind === 'try_ctrl') {
          const desc = frame.tryDescriptor;
          if (frame.tryPhase === 'enter_body') {
            frame.tryPhase = 'body';
            this._pushFrame(this._makeFrame({
              kind: 'block', name: '<try>', chunk: desc.body, env: frame.env,
            }));
            continue;
          }
          if (frame.tryPhase === 'body') {
            frame.tryCompleted = true;
            if (desc.elseCode) {
              frame.tryPhase = 'else';
              this._pushFrame(this._makeFrame({
                kind: 'block', name: '<try-else>', chunk: desc.elseCode, env: frame.env,
              }));
              continue;
            }
            if (desc.finallyCode) {
              frame.tryPhase = 'finally';
              this._pushFrame(this._makeFrame({
                kind: 'block', name: '<finally>', chunk: desc.finallyCode, env: frame.env,
              }));
              continue;
            }
            this.frames.pop();
            continue;
          }
          if (frame.tryPhase === 'match_handler') {
            const handlers = desc.handlers || [];
            let matched = false;
            while (frame.tryHandlerIdx < handlers.length) {
              const handler = handlers[frame.tryHandlerIdx++];
              const matchType = handler.type === null ? null : this._evalInline(handler.type, frame.env);
              if (handler.type === null || this._matches(matchType, frame.tryPendingError)) {
                matched = true;
                frame.tryPhase = 'handler';
                const errObj = frame.tryPendingError;
                frame.tryPendingError = NO_ERROR;
                if (handler.name) {
                  frame.env.set(handler.name, errObj);
                  frame.tryBoundHandlerName = handler.name;
                }
                this._pushFrame(this._makeFrame({
                  kind: 'block', name: '<except>', chunk: handler.body, env: frame.env,
                }));
                break;
              }
            }
            if (matched) continue;
            // No handler matched
            if (frame.tryPushedException) {
              this._exceptions.pop();
              frame.tryPushedException = false;
            }
            const err = frame.tryPendingError;
            if (desc.finallyCode) {
              frame.tryPhase = 'finally';
              if (err instanceof KynException) {
                this._exceptions.push(err);
                frame.tryPushedException = true;
              }
              this._pushFrame(this._makeFrame({
                kind: 'block', name: '<finally>', chunk: desc.finallyCode, env: frame.env,
              }));
              continue;
            }
            this.frames.pop();
            this._unwindError(err, stopDepth);
            continue;
          }
          if (frame.tryPhase === 'handler') {
            if (frame.tryBoundHandlerName) {
              try { frame.env.delete(frame.tryBoundHandlerName); } catch {}
              frame.tryBoundHandlerName = null;
            }
            if (frame.tryPushedException) {
              this._exceptions.pop();
              frame.tryPushedException = false;
            }
            if (desc.finallyCode) {
              frame.tryPhase = 'finally';
              this._pushFrame(this._makeFrame({
                kind: 'block', name: '<finally>', chunk: desc.finallyCode, env: frame.env,
              }));
              continue;
            }
            this.frames.pop();
            continue;
          }
          if (frame.tryPhase === 'else') {
            if (desc.finallyCode) {
              frame.tryPhase = 'finally';
              this._pushFrame(this._makeFrame({
                kind: 'block', name: '<finally>', chunk: desc.finallyCode, env: frame.env,
              }));
              continue;
            }
            this.frames.pop();
            continue;
          }
          if (frame.tryPhase === 'finally') {
            if (frame.tryPushedException) {
              this._exceptions.pop();
              frame.tryPushedException = false;
            }
            const pendingErr = frame.tryPendingError;
            const pendingRet = frame.tryPendingReturn;
            this.frames.pop();
            if (pendingErr !== NO_ERROR) {
              this._unwindError(pendingErr, stopDepth);
              continue;
            }
            if (pendingRet?.active) {
              const res = this._unwindReturn(pendingRet.value, stopDepth);
              if (res.action === 'done') lastResult = res.value;
              continue;
            }
            continue;
          }
        }

        // 3. Handle with_ctrl state machine
        if (frame.kind === 'with_ctrl') {
          const desc = frame.withDescriptor;
          if (frame.withPhase === 'enter_wait') {
            const val = frame.stack.length ? frame.stack.pop() : null;
            const target = frame.hofState?.target || null;
            frame.hofState = null;
            if (target) frame.env.set(target, val);
            frame.withPhase = 'enter';
            continue;
          }
          if (frame.withPhase === 'enter') {
            if (frame.withItemIdx < desc.items.length) {
              const item = desc.items[frame.withItemIdx++];
              const context = this._evalInline(item.context, frame.env);
              const enter = getAttr(context, '__enter__', this);
              const exit = getAttr(context, '__exit__', this);
              frame.withEntered.push(exit);
              frame.withPhase = 'enter_wait';
              frame.hofState = { target: item.target || null };
              this._dispatchCall(enter, [], EMPTY_MAP, { callerFrame: frame });
              if (this._suspended) return null;
              continue;
            }
            frame.withPhase = 'body';
            this._pushFrame(this._makeFrame({
              kind: 'block', name: '<with>', chunk: desc.body, env: frame.env,
            }));
            continue;
          }
          if (frame.withPhase === 'body') {
            frame.withPhase = 'exit';
            continue;
          }
          if (frame.withPhase === 'exit') {
            if (frame.hofState && 'exitResult' in frame.hofState) {
              const suppress = frame.hofState.exitResult;
              frame.hofState = null;
              if (frame.withPushedException) {
                this._exceptions.pop();
                frame.withPushedException = false;
              }
              if (frame.withPendingError instanceof KynException && truthy(suppress, this)) {
                frame.withPendingError = NO_ERROR;
              }
            }
            if (frame.withEntered.length > 0) {
              const exit = frame.withEntered.pop();
              const exc = frame.withPendingError instanceof KynException ? frame.withPendingError : null;
              if (exc) {
                this._exceptions.push(exc);
                frame.withPushedException = true;
              }
              const type = exc ? exc.exceptionType || this.builtins.bindings.get(exc.type) || new KynExceptionType(exc.type) : null;
              this._dispatchCall(exit, [type, exc, null], EMPTY_MAP, { callerFrame: frame });
              if (frame.stack.length > 0) {
                frame.hofState = { exitResult: frame.stack.pop() };
              }
              continue;
            }
            const pendingErr = frame.withPendingError;
            const pendingRet = frame.withPendingReturn;
            this.frames.pop();
            if (pendingErr !== NO_ERROR) {
              this._unwindError(pendingErr, stopDepth);
              continue;
            }
            if (pendingRet?.active) {
              const res = this._unwindReturn(pendingRet.value, stopDepth);
              if (res.action === 'done') lastResult = res.value;
              continue;
            }
            continue;
          }
        }

        // 4. Handle HOF frames (reduce, sort, filter)
        if (frame.kind === 'hof_reduce') {
          const st = frame.hofState;
          if (!st.waitingForCallback) {
            const next = st.iter.next();
            if (next.done) {
              this.frames.pop();
              if (this.frames.length > stopDepth) this.frames[this.frames.length - 1].stack.push(st.acc);
              lastResult = st.acc;
              continue;
            }
            st.waitingForCallback = true;
            this._dispatchCall(st.fn, [st.acc, next.value], EMPTY_MAP, { callerFrame: frame });
            continue;
          }
          // Returned synchronously (e.g. native)
          st.acc = frame.stack.pop();
          st.waitingForCallback = false;
          continue;
        }

        if (frame.kind === 'hof_sort') {
          const st = frame.hofState;
          if (!st.waitingForKey) {
            if (st.idx < st.items.length) {
              st.waitingForKey = true;
              this._dispatchCall(st.keyFn, [st.items[st.idx]], EMPTY_MAP, { callerFrame: frame });
              if (this._suspended) return null;
              continue;
            }
            const pairs = st.items.map((value, i) => ({ value, key: st.keys[i] }));
            const sign = st.reverse ? -1 : 1;
            pairs.sort((a, b) => compare('<', a.key, b.key, this) ? -sign : compare('>', a.key, b.key, this) ? sign : 0);
            const result = pairs.map(p => p.value);
            this.frames.pop();
            if (this.frames.length > stopDepth) this.frames[this.frames.length - 1].stack.push(result);
            lastResult = result;
            continue;
          }
          st.keys.push(frame.stack.pop());
          st.idx++;
          st.waitingForKey = false;
          continue;
        }

        if (frame.kind === 'hof_collect') {
          const st = frame.hofState;
          const it = st.iter;
          if (st.hasResult || st.waitingForCallback) {
            if (frame.stack.length > 0) st.lastResult = frame.stack.pop();
            st.hasResult = false;
            st.waitingForCallback = false;
            if (it.state.kind === 'map_hof') {
              st.result.push(st.lastResult);
            } else if (it.state.kind === 'filter_hof') {
              if (truthy(st.lastResult, this)) st.result.push(st.pendingItem);
            }
          }
          if (it.state.kind === 'map_hof' && !it.state.exhausted) {
            const row = [];
            let done = false;
            for (const src of it.state.sources) {
              const n = src.next();
              if (n.done) { it.state.exhausted = true; done = true; break; }
              row.push(n.value);
            }
            if (!done) {
              st.waitingForCallback = true;
              this._dispatchCall(it.state.fn, row, EMPTY_MAP, { callerFrame: frame });
              if (this._suspended) return null;
              if (frame.stack.length > 0) st.lastResult = frame.stack.pop();
              continue;
            }
          } else if (it.state.kind === 'filter_hof' && !it.state.exhausted) {
            const n = it.state.source.next();
            if (!n.done) {
              st.pendingItem = n.value;
              st.waitingForCallback = true;
              if (it.state.fn === null) {
                st.lastResult = n.value;
              } else {
                this._dispatchCall(it.state.fn, [n.value], EMPTY_MAP, { callerFrame: frame });
                if (this._suspended) return null;
                if (frame.stack.length > 0) st.lastResult = frame.stack.pop();
              }
              continue;
            }
            it.state.exhausted = true;
          }
          this.frames.pop();
          if (this.frames.length > stopDepth) this.frames[this.frames.length - 1].stack.push(st.result);
          lastResult = st.result;
          continue;
        }

        if (frame.kind === 'hof_filter') {
          const st = frame.hofState;
          if (st.waitingForPred) {
            if (frame.stack.length > 0) st.lastPredResult = frame.stack.pop();
            st.waitingForPred = false;
            if (truthy(st.lastPredResult, this)) {
              const val = st.pendingItem;
              this.frames.pop();
              if (this.frames.length > stopDepth) this.frames[this.frames.length - 1].stack.push(val);
              lastResult = val;
              continue;
            }
          }
          const next = st.iter.state.source.next();
          if (next.done) {
            st.iter.state.exhausted = true;
            this.frames.pop();
            const caller = this.frames[this.frames.length - 1];
            caller.stack.pop(); // pop iterator
            caller.ip = st.jumpTarget;
            continue;
          }
          st.pendingItem = next.value;
          st.waitingForPred = true;
          this._dispatchCall(st.iter.state.fn, [next.value], EMPTY_MAP, { callerFrame: frame });
          if (this._suspended) return null;
          if (frame.stack.length > 0) {
            st.lastPredResult = frame.stack.pop();
          }
          continue;
        }

        if (frame.kind === 'comprehension_ctrl') {
          const st = frame.compState;
          const desc = frame.compDescriptor;
          const levels = st.levels;
          if (levels.length > this.maxFrames) {
            throw this._frame(this._error('E_RECURSION_LIMIT', t('vm.frame_limit', this.maxFrames), this._span), '<comprehension>', this._span);
          }
          if (this.autoPreempt && this.steps >= this.maxSteps) {
            this._suspended = { reason: 'preempt', value: null, pushResumeValue: false };
            return null;
          }
          this.consumeStep();
          const top = levels[levels.length - 1];
          if (top.clauseIdx === desc.clauses.length) {
            if (top.phase === 'need_key') {
              top.phase = 'wait_key';
              this._prepare(desc.key);
              this._pushFrame(this._makeFrame({ kind: 'eval', name: '<comprehension-key>', chunk: desc.key, env: frame.env, isFunc: true }));
              continue;
            }
            if (top.phase === 'wait_key') {
              st.pendingKey = frame.stack.pop();
              top.phase = 'need_val';
            }
            if (top.phase === 'need_val') {
              top.phase = 'wait_val';
              this._prepare(desc.element);
              this._pushFrame(this._makeFrame({ kind: 'eval', name: '<comprehension-element>', chunk: desc.element, env: frame.env, isFunc: true }));
              continue;
            }
            const val = frame.stack.pop();
            if (desc.kind === 'dict') dictSet(st.result, st.pendingKey, val, this);
            else if (desc.kind === 'set') setAdd(st.result, val, this);
            else st.result.push(val);
            levels.pop();
            continue;
          }
          const clause = desc.clauses[top.clauseIdx];
          if (top.phase === 'need_iter') {
            top.phase = 'wait_iter';
            this._prepare(clause.iter);
            this._pushFrame(this._makeFrame({ kind: 'eval', name: '<comprehension-iter>', chunk: clause.iter, env: frame.env, isFunc: true }));
            continue;
          }
          if (top.phase === 'wait_iter') {
            top.iter = iterate(frame.stack.pop(), this);
            top.phase = 'next';
            continue;
          }
          if (top.phase === 'next') {
            const n = top.iter.next();
            if (n.done) {
              levels.pop();
              if (levels.length === 0) {
                this.frames.pop();
                if (this.frames.length > stopDepth) this.frames[this.frames.length - 1].stack.push(st.result);
                lastResult = st.result;
              }
              continue;
            }
            this._assign(clause.target, n.value, frame.env);
            top.filterIdx = 0;
            top.phase = 'need_filter';
            continue;
          }
          if (top.phase === 'need_filter') {
            if (top.filterIdx >= clause.filters.length) {
              top.phase = 'next';
              if (top.clauseIdx + 1 === desc.clauses.length) {
                levels.push({ clauseIdx: top.clauseIdx + 1, phase: desc.kind === 'dict' ? 'need_key' : 'need_val', iter: null, filterIdx: 0 });
              } else {
                levels.push({ clauseIdx: top.clauseIdx + 1, phase: 'need_iter', iter: null, filterIdx: 0 });
              }
              continue;
            }
            top.phase = 'wait_filter';
            const fchunk = clause.filters[top.filterIdx];
            this._prepare(fchunk);
            this._pushFrame(this._makeFrame({ kind: 'eval', name: '<comprehension-filter>', chunk: fchunk, env: frame.env, isFunc: true }));
            continue;
          }
          if (top.phase === 'wait_filter') {
            const ok = truthy(frame.stack.pop(), this);
            if (!ok) {
              top.phase = 'next';
            } else {
              top.filterIdx++;
              top.phase = 'need_filter';
            }
            continue;
          }
        }

        // 5. Normal bytecode instruction loop for current frame
        const chunk = frame.chunk;
        const env = frame.env;
        const instructions = chunk.instructions;
        const instrLen = instructions.length;
        const stack = frame.stack;

        const pop = () => {
          if (!stack.length) throw this._error('E_BYTECODE_STACK', 'bytecode stack underflow');
          return stack.pop();
        };
        const take = n => {
          if (!Number.isSafeInteger(n) || n < 0 || n > stack.length) throw this._error('E_BYTECODE_STACK', 'invalid bytecode operand count');
          if (n === 0) return [];
          if (n === 1) return [stack.pop()];
          if (n === 2) { const r = stack.pop(), l = stack.pop(); return [l, r]; }
          return stack.splice(stack.length - n, n);
        };
        const jump = target => {
          if (!Number.isSafeInteger(target) || target < 0 || target > instrLen) throw this._error('E_BYTECODE_JUMP', `invalid jump target '${target}'`);
          frame.ip = target;
        };
        const nameArg = arg => {
          if (typeof arg !== 'string') throw this._error('E_BYTECODE_ARGUMENT', 'expected a name operand');
          return arg;
        };

        let yieldedOrSwitched = false;
        const hasWallTime = this.maxWallTimeMs !== null;
        const traceEnabled = this.traceEnabled;
        const autoPreempt = this.autoPreempt;
        while (frame.ip < instrLen) {
          if (this._suspended) return null;
          if (autoPreempt && this.steps >= this.maxSteps) {
            this._suspended = { reason: 'preempt', value: null, pushResumeValue: false };
            return null;
          }
          const instruction = instructions[frame.ip++];
          const op = instruction.op;
          const arg = instruction.arg;
          this._span = instruction.span || null;
          if (hasWallTime && (this.steps & 1023) === 0) this._checkWallTime();
          if (++this.steps > this.maxSteps) {
            this.steps = this.maxSteps + 1;
            throw this._error('E_STEP_LIMIT', t('vm.step_limit', this.maxSteps));
          }
          if (traceEnabled) this._recordTrace({ step: this.steps, line: this._span?.line ?? null, op, memoryBytes: this.memoryBytes });

          switch (op) {
            case 'CONST': {
              const tp = typeof arg;
              if (arg !== null && tp !== 'boolean' && tp !== 'bigint' && tp !== 'number' && tp !== 'string') {
                throw this._error('E_BYTECODE_ARGUMENT', 'CONST accepts only language primitives');
              }
              stack.push(tp === 'number' ? floatValue(arg) : arg);
              break;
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
            case 'BINARY': {
              const right = pop(), left = pop();
              if (arg === '|>') {
                this._dispatchCall(right, [left], EMPTY_MAP, { callerFrame: frame });
                if (this._suspended) return null;
                if (this.frames.at(-1) !== frame) yieldedOrSwitched = true;
                break;
              }
              stack.push(binary(arg, left, right, this));
              break;
            }
            case 'INPLACE': { const right = pop(), left = pop(); stack.push(inplace(arg, left, right, this)); break; }
            case 'UNARY': stack.push(unary(arg, pop(), this)); break;
            case 'COMPARE': {
              const right = pop(), left = pop();
              if ((arg === '==' || arg === '!=') && (left instanceof KynInstance || right instanceof KynInstance)) {
                let method = left instanceof KynInstance ? special(left, '__eq__', this) : null;
                let other = right;
                if (!method && right instanceof KynInstance) {
                  method = special(right, '__eq__', this);
                  other = left;
                }
                if (method instanceof KynFunction || method instanceof KynBoundMethod) {
                  const depthBefore = this.frames.length;
                  frame.pendingPostOp = arg === '==' ? 'bool' : 'not_bool';
                  this._dispatchCall(method, [other], EMPTY_MAP, { callerFrame: frame });
                  if (this._suspended) return null;
                  if (this.frames.length > depthBefore) {
                    yieldedOrSwitched = true;
                  } else if (frame.pendingPostOp) {
                    const raw = pop();
                    stack.push(frame.pendingPostOp === 'bool' ? truthy(raw, this) : !truthy(raw, this));
                    frame.pendingPostOp = null;
                  }
                  break;
                }
              }
              stack.push(compare(arg, left, right, this));
              break;
            }
            case 'JUMP': frame.ip = arg; break;
            case 'JUMP_IF_FALSE': if (!truthy(pop(), this)) frame.ip = arg; break;
            case 'JUMP_IF_TRUE': if (truthy(pop(), this)) frame.ip = arg; break;
            case 'JUMP_IF_NOT_NULL': if (pop() !== null) frame.ip = arg; break;
            case 'UNPACK_STARRED': {
              const items = [...iterate(pop(), this)];
              stack.push({ __kynStarred: items });
              break;
            }
            case 'BUILD_LIST': {
              const raw = take(arg);
              const out = [];
              for (const x of raw) {
                if (x && typeof x === 'object' && x.__kynStarred) out.push(...x.__kynStarred);
                else out.push(x);
              }
              this.allocateMemory(out.length * 8);
              stack.push(out);
              break;
            }
            case 'BUILD_TUPLE': {
              const raw = take(arg);
              const out = [];
              for (const x of raw) {
                if (x && typeof x === 'object' && x.__kynStarred) out.push(...x.__kynStarred);
                else out.push(x);
              }
              this.allocateMemory(out.length * 8);
              stack.push(new KynTuple(out));
              break;
            }
            case 'BUILD_SET': {
              const raw = take(arg);
              const out = [];
              for (const x of raw) {
                if (x && typeof x === 'object' && x.__kynStarred) out.push(...x.__kynStarred);
                else out.push(x);
              }
              this.allocateMemory(out.length * 16);
              const result = new Set();
              for (const item of out) setAdd(result, item, this);
              stack.push(result);
              break;
            }
            case 'BUILD_DICT': {
              if (!Number.isSafeInteger(arg) || arg < 0) throw this._error('E_BYTECODE_ARGUMENT', 'invalid dictionary size');
              this.allocateMemory(arg * 32);
              const items = take(arg * 2), result = new Map();
              for (let i = 0; i < items.length; i += 2) dictSet(result, items[i], items[i + 1], this);
              stack.push(result);
              break;
            }
            case 'GET_ITEM': {
              const index = pop(), target = pop();
              stack.push(arg?.optional && target === null ? null : this._access(!!arg?.optional, () => getItem(target, index, this)));
              break;
            }
            case 'GET_SLICE': { const step = pop(), stop = pop(), start = pop(), target = pop(); stack.push(getSlice(target, start, stop, step, this)); break; }
            case 'GET_ATTR': {
              const target = pop(), name = typeof arg === 'string' ? arg : arg?.name;
              stack.push(arg?.optional && target === null ? null : this._access(!!arg?.optional, () => getAttr(target, name, this)));
              break;
            }
            case 'SET_ATTR': { const value = pop(), target = pop(); setAttr(target, typeof arg === 'string' ? arg : arg?.name, value, this); break; }
            case 'SET_ITEM': { const value = pop(), index = pop(), target = pop(); setItem(target, index, value, this); break; }
            case 'SET_SLICE': {
              const value = pop(), step = pop(), stop = pop(), start = pop(), target = pop();
              setSlice(target, start, stop, step, value, this);
              break;
            }
            case 'DELETE_ATTR': deleteAttr(pop(), nameArg(arg), this); break;
            case 'DELETE_ITEM': { const index = pop(), target = pop(); deleteItem(target, index, this); break; }
            case 'DELETE_SLICE': {
              const step = pop(), stop = pop(), start = pop(), target = pop();
              deleteItem(target, new KynSlice(start, stop, step), this);
              break;
            }
            case 'UNPACK': {
              if (!Number.isSafeInteger(arg) || arg < 0) throw this._error('E_BYTECODE_ARGUMENT', 'invalid unpack size');
              const iterator = iterate(pop(), this), items = [];
              for (let i = 0; i <= arg; i++) { const next = iterator.next(); if (next.done) break; items.push(next.value); }
              if (items.length !== arg) throw new KynException('ValueError', items.length < arg ? 'not enough values to unpack' : 'too many values to unpack');
              for (let i = items.length - 1; i >= 0; i--) stack.push(items[i]);
              break;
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
              let callable, callArgs, kwargs = EMPTY_MAP;
              if (argc === 0) {
                callable = pop();
                callArgs = EMPTY_ARGS;
              } else if (argc === 1 && arg[0].kind === 'positional') {
                const a0 = pop();
                callable = pop();
                callArgs = [a0];
              } else if (argc === 2 && arg[0].kind === 'positional' && arg[1].kind === 'positional') {
                const a1 = pop(), a0 = pop();
                callable = pop();
                callArgs = [a0, a1];
              } else {
                const values = take(argc);
                callable = pop();
                callArgs = [];
                let kw = null;
                const keyword = (name, value) => {
                  if (typeof name !== 'string') throw new KynException('TypeError', 'keywords must be strings');
                  if (!kw) kw = new Map();
                  if (kw.has(name)) throw new KynException('TypeError', `multiple values for keyword '${name}'`);
                  kw.set(name, value);
                };
                for (let i = 0; i < argc; i++) {
                  const descriptor = arg[i], value = values[i];
                  if (descriptor.kind === 'positional') callArgs.push(value);
                  else if (descriptor.kind === 'keyword') keyword(descriptor.name, value);
                  else if (descriptor.kind === 'star') for (const item of iterate(value, this)) callArgs.push(item);
                  else if (descriptor.kind === 'kwstar') {
                    if (!(value instanceof Map)) throw new KynException('TypeError', '** argument must be a dictionary');
                    for (const [name, item] of value) { this.consumeStep(); keyword(name, item); }
                  } else throw this._error('E_BYTECODE_ARGUMENT', 'invalid call argument kind');
                }
                kwargs = kw || EMPTY_MAP;
              }
              const depthBefore = this.frames.length;
              this._dispatchCall(callable, callArgs, kwargs, { callerFrame: frame });
              if (this._suspended) return null;
              if (this.frames.length > depthBefore) {
                yieldedOrSwitched = true;
              }
              break;
            }
            case 'MAKE_FUNCTION': {
              if (!arg || !Array.isArray(arg.params)) throw this._error('E_BYTECODE_ARGUMENT', 'invalid function descriptor');
              const names = new Set();
              for (const param of arg.params) {
                if (typeof param.name !== 'string' || names.has(param.name) || !['posonly', 'positional', 'keyword', 'vararg', 'kwarg'].includes(param.kind)) {
                  throw this._error('E_BYTECODE_ARGUMENT', 'invalid function parameter');
                }
                names.add(param.name);
              }
              const defaults = new Map();
              for (const param of arg.params.filter(param => param.hasDefault).reverse()) defaults.set(param.name, pop());
              const fn = new KynFunction(arg.name, arg.params, arg.code, env.functionClosure || env, defaults, arg.isGenerator, arg.isAsync);
              if (arg.code.definingClass) fn.classNamespace = env;
              stack.push(fn);
              break;
            }
            case 'RETURN': {
              if (!stack.length) throw this._error('E_BYTECODE_STACK', 'bytecode stack underflow');
              const retVal = stack.pop();
              const res = this._unwindReturn(retVal, stopDepth);
              if (res.action === 'done') lastResult = res.value;
              yieldedOrSwitched = true;
              break;
            }
            case 'YIELD': {
              let genIdx = -1;
              for (let fi = this.frames.length - 1; fi >= 0; fi--) {
                if (this.frames[fi].genState) { genIdx = fi; break; }
                if (this.frames[fi].isActivation) break;
              }
              if (genIdx < 0) throw new KynException('SyntaxError', "'yield' outside generator function");
              const genObj = this.frames[genIdx].genState;
              const yielded = pop();
              genObj._pc = this.frames[genIdx].ip;
              genObj._savedFrames = this.frames.slice(genIdx);
              this.frames.length = genIdx;
              return { __kynYielded: true, value: yielded };
            }
            case 'AWAIT': {
              const aw = pop();
              if (aw instanceof KynCoroutine && !aw._done) {
                this._prepare(aw._fn.code);
                this._pushFrame(this._makeFrame({
                  kind: 'function',
                  name: aw._fn.name || '<coroutine>',
                  fn: aw._fn,
                  chunk: aw._fn.code,
                  env: aw._env,
                  isActivation: true,
                  isFunc: true,
                }));
                aw._done = true;
                yieldedOrSwitched = true;
              } else if (aw && typeof aw.runSync === 'function') {
                stack.push(aw.runSync(this));
              } else if (aw && aw.__kynAwaitable) {
                stack.push(aw.resolveSync());
              } else if (aw instanceof KynInstance) {
                const awaitMethod = getAttr(aw, '__await__', this);
                const iter = this._callInline(awaitMethod, [], EMPTY_MAP);
                const vals = [...iterate(iter, this)];
                stack.push(vals.length ? vals[vals.length - 1] : null);
              } else {
                throw new KynException('TypeError', `object ${typeName(aw)} can't be used in 'await' expression`);
              }
              break;
            }
            case 'ITER': stack.push(iterate(pop(), this)); break;
            case 'FOR_NEXT': {
              const it = stack.at(-1);
              if (!(it instanceof KynIterator)) throw this._error('E_BYTECODE_STACK', 'FOR_NEXT requires an iterator');
              if (it.state?.kind === 'map_hof' && !it.state.exhausted) {
                const row = [];
                let done = false;
                for (const src of it.state.sources) {
                  const n = src.next();
                  if (n.done) { it.state.exhausted = true; done = true; break; }
                  row.push(n.value);
                }
                if (done) { pop(); jump(arg); }
                else {
                  this._dispatchCall(it.state.fn, row, EMPTY_MAP, { callerFrame: frame });
                  if (this._suspended) return null;
                  if (this.frames.at(-1) !== frame) yieldedOrSwitched = true;
                }
                break;
              }
              if (it.state?.kind === 'filter_hof' && it.state.fn !== null && !it.state.exhausted) {
                this._pushFrame(this._makeFrame({
                  kind: 'hof_filter',
                  name: 'filter',
                  hofState: { iter: it, jumpTarget: arg, waitingForPred: false, pendingItem: null, lastPredResult: false },
                }));
                yieldedOrSwitched = true;
                break;
              }
              const next = it.next();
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
              this._evalInline(arg.code, namespace);
              if (metaclass !== null) {
                const nsDict = new Map(namespace.entries());
                stack.push(this._callInline(metaclass, [arg.name, new KynTuple(bases), nsDict], EMPTY_MAP));
              } else if (bases.length && bases.every(base => base instanceof KynExceptionType)) {
                if (bases.length !== 1) throw new KynException('TypeError', 'exception classes require one base');
                const exceptionType = new KynExceptionType(arg.name, bases[0]);
                exceptionType.attributes = new Map(namespace.entries());
                stack.push(exceptionType);
              } else {
                const cls = new KynClass(arg.name, namespace, bases);
                namespace.set('__class__', cls);
                stack.push(cls);
              }
              break;
            }
            case 'TRY': {
              this._pushFrame(this._makeFrame({
                kind: 'try_ctrl',
                name: '<try>',
                env,
                tryDescriptor: arg,
                tryPhase: 'enter_body',
              }));
              yieldedOrSwitched = true;
              break;
            }
            case 'RAISE': {
              if (![0, 1, 2].includes(arg)) throw this._error('E_BYTECODE_ARGUMENT', 'invalid RAISE operand');
              let cause = arg === 2 ? pop() : null;
              let exception = arg ? pop() : this._exceptions.at(-1);
              if (!exception) throw new KynException('RuntimeError', 'no active exception to reraise');
              if (exception instanceof KynExceptionType) exception = this._callInline(exception, [], EMPTY_MAP);
              if (!(exception instanceof KynException)) throw new KynException('TypeError', 'exceptions must derive from BaseException');
              if (arg === 2) {
                if (cause instanceof KynExceptionType) cause = this._callInline(cause, [], EMPTY_MAP);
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
            case 'COMPREHENSION': {
              this._pushFrame(this._makeFrame({
                kind: 'comprehension_ctrl',
                name: '<comprehension>',
                env: new Environment(env),
                compDescriptor: arg,
                compState: {
                  result: arg.kind === 'list' ? [] : arg.kind === 'set' ? new Set() : new Map(),
                  levels: [{ clauseIdx: 0, phase: 'need_iter', iter: null, filterIdx: 0 }],
                  pendingKey: null,
                },
              }));
              yieldedOrSwitched = true;
              break;
            }
            case 'FORMAT': stack.push(this._format(arg, env)); break;
            case 'WITH': {
              this._pushFrame(this._makeFrame({
                kind: 'with_ctrl',
                name: '<with>',
                env,
                withDescriptor: arg,
                withPhase: 'enter',
              }));
              yieldedOrSwitched = true;
              break;
            }
            case 'DEFER': {
              let actFrame = null;
              for (let idx = this.frames.length - 1; idx >= 0; idx--) {
                if (this.frames[idx].isActivation) { actFrame = this.frames[idx]; break; }
              }
              if (!actFrame) throw this._error('E_CONTROL_FLOW', 'defer outside an execution scope');
              actFrame.defers.push({ code: arg, env });
              break;
            }
            case 'HALT': {
              const val = stack.length ? stack.at(-1) : null;
              if (frame.isActivation && frame.defers.length > 0 && !frame.deferActive) {
                frame.deferActive = true;
                frame.deferPendingReturn = { active: true, value: val };
                yieldedOrSwitched = true;
                break;
              }
              const res = this._finishFrame(frame, val, stopDepth);
              lastResult = res.value;
              yieldedOrSwitched = true;
              break;
            }
          }
          if (yieldedOrSwitched) break;
        }

        if (!yieldedOrSwitched && frame.ip >= instrLen) {
          const val = frame.isFunc ? null : (stack.length ? stack.at(-1) : null);
          if (frame.isActivation && frame.defers.length > 0 && !frame.deferActive) {
            frame.deferActive = true;
            frame.deferPendingReturn = { active: true, value: val };
            continue;
          }
          const res = this._finishFrame(frame, val, stopDepth);
          lastResult = res.value;
        }
      } catch (rawError) {
        this._unwindError(rawError, stopDepth);
      }
    }
    return lastResult;
  }

  _runFunctionBody(fn, env) {
    this._prepare(fn.code);
    const stopDepth = this.frames.length;
    this._pushFrame(this._makeFrame({
      kind: 'function',
      name: fn.name || '<coroutine>',
      fn,
      chunk: fn.code,
      env,
      isActivation: true,
      isFunc: true,
    }));
    return this._trampoline(stopDepth);
  }

  _evalInline(chunk, env) {
    this._prepare(chunk);
    const stopDepth = this.frames.length;
    this._pushFrame(this._makeFrame({ kind: 'eval', name: chunk?.name || '<eval>', chunk, env, isFunc: true }));
    return this._trampoline(stopDepth);
  }

  _callInline(callable, args, kwargs) {
    const stopDepth = this.frames.length;
    const res = this._dispatchCall(callable, args, kwargs, { inlineAllowed: true });
    if (this._suspended) return null;
    if (this.frames.length > stopDepth) return this._trampoline(stopDepth);
    return res;
  }

  _bind(fn, args, kwargs) {
    const env = new Environment(fn.closure || this.builtins);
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
    for (const param of fn.params) {
      if ((param.kind === 'posonly' || param.kind === 'positional' || param.kind === 'keyword') && !env.bindings.has(param.name)) {
        if (fn.defaults.has(param.name)) env.set(param.name, fn.defaults.get(param.name));
        else throw new KynException('TypeError', `${fn.name}() missing required argument '${param.name}'`);
      }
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
    const locals = new Set(env.bindings.keys());
    for (const name of info.locals) locals.add(name);
    const globals = info.globals;
    const nonlocals = info.nonlocals;
    for (const name of globals) {
      if (nonlocals.has(name)) throw new KynException('SyntaxError', `'${name}' is nonlocal and global`);
      locals.delete(name);
      (env.globalNames || (env.globalNames = new Set())).add(name);
    }
    for (const name of nonlocals) { locals.delete(name); env.setNonlocal(name); }
    env.declaredLocals = locals;
    if (isSimpleCall && globals.size === 0 && nonlocals.size === 0) info.simpleLocals = locals;
  }

  _scopeInfo(code) {
    if (!this._scopeCache) this._scopeCache = new WeakMap();
    let info = this._scopeCache.get(code);
    if (info) return info;
    const locals = new Set(), globals = new Set(), nonlocals = new Set();
    const metadata = code?.scope || code || {};
    for (const name of metadata.locals || []) locals.add(name);
    for (const name of metadata.globals || []) globals.add(name);
    for (const name of metadata.nonlocals || []) nonlocals.add(name);
    const scan = (current, depth = 0) => {
      this.consumeStep();
      if (depth >= this.maxFrames) throw this._frame(this._error('E_RECURSION_LIMIT', t('vm.frame_limit', this.maxFrames), this._span), '<scope>', this._span);
      for (const { op, arg } of current?.instructions || []) {
        this.consumeStep();
        if (op === 'STORE' || op === 'DELETE' || op === 'DECLARE_CONST') locals.add(arg);
        else if (op === 'STORE_GLOBAL' || op === 'DELETE_GLOBAL') globals.add(arg);
        else if (op === 'STORE_NONLOCAL' || op === 'DELETE_NONLOCAL') nonlocals.add(arg);
        else if (op === 'TRY') {
          scan(arg.body, depth + 1);
          for (const handler of arg.handlers || []) { if (handler.name) locals.add(handler.name); scan(handler.body, depth + 1); }
          if (arg.elseCode) scan(arg.elseCode, depth + 1);
          if (arg.finallyCode) scan(arg.finallyCode, depth + 1);
        } else if (op === 'WITH') {
          for (const item of arg.items) if (item.target) locals.add(item.target);
          scan(arg.body, depth + 1);
        } else if (op === 'IMPORT') {
          if (arg.names === null) locals.add(arg.alias || arg.module.split('.')[0]);
          else for (const item of arg.names) if (item.name !== '*') locals.add(item.alias || item.name);
        }
      }
    };
    scan(code, 0);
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

  _import(descriptor, env, filename) {
    if (this.policy) {
      const mod = descriptor?.module;
      if (mod === 'web' && !this.policy.net.allowDomains.length) {
        throw new KynException('PermissionError', `Module '${mod}' is disabled in --sandbox mode (sandbox policy).`);
      }
      if ((mod === 'path' || mod === 'fs') && !this.policy.fs.read.length && !this.policy.fs.write.length) {
        throw new KynException('PermissionError', `Module '${mod}' is disabled in --sandbox mode (sandbox policy).`);
      }
    } else if (this.sandbox && ['path', 'fs', 'web'].includes(descriptor?.module)) {
      throw new KynException('PermissionError', `Module '${descriptor.module}' is disabled in --sandbox mode.`);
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
    const iterator = iterate(value, this), items = [];
    for (let i = 0; i <= target.length; i++) { const next = iterator.next(); if (next.done) break; items.push(next.value); }
    if (items.length !== target.length) throw new KynException('ValueError', 'wrong number of values to unpack');
    for (let i = 0; i < target.length; i++) this._assign(target[i], items[i], env);
  }

  _comprehension(descriptor, parent) {
    const env = new Environment(parent);
    const result = descriptor.kind === 'list' ? [] : descriptor.kind === 'set' ? new Set() : descriptor.kind === 'dict' ? new Map() : null;
    if (!result) throw this._error('E_BYTECODE_ARGUMENT', 'invalid comprehension kind');
    const visit = (index, depth = 0) => {
      this.consumeStep();
      if (depth >= this.maxFrames) throw this._frame(this._error('E_RECURSION_LIMIT', t('vm.frame_limit', this.maxFrames), this._span), '<comprehension>', this._span);
      if (index === descriptor.clauses.length) {
        if (result instanceof Map) {
          const key = this._evalInline(descriptor.key, env), value = this._evalInline(descriptor.element, env);
          dictSet(result, key, value, this);
        } else {
          const value = this._evalInline(descriptor.element, env);
          if (result instanceof Set) setAdd(result, value, this); else result.push(value);
        }
        return;
      }
      const clause = descriptor.clauses[index];
      for (const value of iterate(this._evalInline(clause.iter, env), this)) {
        this._assign(clause.target, value, env);
        if (clause.filters.every(filter => truthy(this._evalInline(filter, env), this))) visit(index + 1, depth + 1);
      }
    };
    visit(0, 0);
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
        let value = this._evalInline(part.code, env);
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
      const result = this._callInline(getAttr(value, '__format__', this), [spec], EMPTY_MAP);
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
