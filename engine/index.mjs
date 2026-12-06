import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { compile } from './compiler.mjs';
import { VirtualMachine } from './vm.mjs';
import { createBuiltins, createStandardModules } from './stdlib.mjs';
import { Environment, KynException, markModule, iterate } from './values.mjs';
import { KynError } from './diagnostics.mjs';
import { t, getLocale, setLocale } from './i18n.mjs';
import { validateChunk } from './artifact.mjs';
import { optimizeBytecode } from './optimizer.mjs';
import { normalizePolicy, createPolicyChecker } from './policy.mjs';

export { lex, Lexer } from './lexer.mjs';
export { parse, Parser } from './parser.mjs';
export { compile, Compiler, disassemble } from './compiler.mjs';
export { VirtualMachine } from './vm.mjs';
export { Snapshot, computeBytecodeHash, KSNAP_FORMAT, KSNAP_VERSION } from './snapshot.mjs';
export { DurableAgentRunner, MemorySnapshotStore, FileSnapshotStore, createAgentBuiltins, toJsPlain, toKynValue } from './agent.mjs';
export { Environment, NativeFunction, KynTuple, KynRange, KynClass, KynInstance, KynHostRef, HostResourceRegistry, KynSealedBox } from './values.mjs';
export { signSnapshot, verifySnapshotCustody, isValidResumeInstructionPointer, sealValue, unsealValue, DEFAULT_DEV_SEAL_KEY } from './migrate.mjs';
export { KynError, formatDiagnostic, suggest, levenshtein } from './diagnostics.mjs';
export { formatSource, checkStyle } from './formatter.mjs';
export { serializeArtifact, deserializeArtifact, validateChunk } from './artifact.mjs';
export { VERSION,
  VERSION_NAME, BYTECODE_VERSION } from './protocol.mjs';
export { optimizeBytecode } from './optimizer.mjs';
export { t, getLocale, setLocale } from './i18n.mjs';
export { emitWasm, emitWasmFromAst, instantiateWasm } from './wasm_emitter.mjs';
export { normalizePolicy, createPolicyChecker, assertFsAllowed, assertNetAllowed, assertPyBridgeAllowed, isPrivateOrLoopbackHost } from './policy.mjs';

const IMPORT_ROOT = '\u0000kyn:import-root';
const MODULE_NAME = /^[\p{ID_Start}_][\p{ID_Continue}_]*(?:\.[\p{ID_Start}_][\p{ID_Continue}_]*)*$/u;
const library = typeof import.meta !== 'undefined' && import.meta.url ? fileURLToPath(new URL('./lib/', import.meta.url)) : path.join(process.cwd(), 'engine', 'lib');

function resolveProjectDirs(startDir) {
  const dirs = [];
  let cur = path.resolve(startDir);
  for (let i = 0; i < 6; i++) {
    const km = path.join(cur, 'kyn_modules');
    if (fs.existsSync(km) && fs.statSync(km).isDirectory()) dirs.push(km);
    const manifest = path.join(cur, 'kyn.toml');
    if (fs.existsSync(manifest) && fs.statSync(manifest).isFile()) {
      try {
        const text = fs.readFileSync(manifest, 'utf8');
        for (const m of text.matchAll(/^\s*[A-Za-z0-9_.-]+\s*=\s*\{\s*path\s*=\s*"([^"]+)"\s*\}/gm)) {
          const depDir = path.resolve(cur, m[1]);
          if (fs.existsSync(depDir)) dirs.push(depDir);
        }
      } catch {}
      break;
    }
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return dirs;
}

function directoryOf(filename) {
  return typeof filename === 'string' && !filename.startsWith('<') ? path.dirname(path.resolve(filename)) : process.cwd();
}

export function createRuntime(options = {}) {
  const nativeModules = createStandardModules();
  const records = new Map();
  const locations = new Map();
  let vm;

  const locate = (name, directories) => {
    // Tên tệp trên đĩa dùng ASCII để ZIP giải nén an toàn trên mọi công cụ;
    // tên module tiếng Việt vẫn được giữ làm bí danh tương thích.
    const candidates = [name];
    for (const directory of directories) {
      for (const candidate of candidates) {
        for (const extension of ['.kyn', '.pvn']) {
          const file = path.join(directory, candidate + extension);
          if (fs.existsSync(file) && fs.statSync(file).isFile()) return { file, directory: null };
        }
        const packageDirectory = path.join(directory, candidate);
        if (!fs.existsSync(packageDirectory) || !fs.statSync(packageDirectory).isDirectory()) continue;
        for (const extension of ['.kyn', '.pvn']) {
          const file = path.join(packageDirectory, '__init__' + extension);
          if (fs.existsSync(file) && fs.statSync(file).isFile()) return { file, directory: packageDirectory };
        }
        return { file: null, directory: packageDirectory };
      }
    }
    throw new KynException('ModuleNotFoundError', t('import.not_found', name));
  };

  const load = (name, root) => {
    if (nativeModules.has(name)) return { exports: nativeModules.get(name), directory: null, name };
    const key = root + '\u0000' + name;
    if (records.has(key)) return records.get(key);
    const dot = name.lastIndexOf('.');
    const parent = dot < 0 ? null : load(name.slice(0, dot), root);
    if (parent && !parent.directory) throw new KynException('ModuleNotFoundError', `'${parent.name}' không phải package.`);
    const shortName = dot < 0 ? name : name.slice(dot + 1);
    let location;
    try { location = locate(shortName, parent ? [parent.directory] : [root, ...resolveProjectDirs(root), library]); }
    catch (error) {
      if (error instanceof KynException && error.type === 'ModuleNotFoundError') error.moduleName = name;
      throw error;
    }
    const locationKey = fs.realpathSync(location.file ?? location.directory);
    if (locations.has(locationKey)) {
      const cached = locations.get(locationKey);
      records.set(key, cached);
      if (parent) parent.exports.set(shortName, cached.exports);
      return cached;
    }
    const globals = new Map([
      ['__name__', name], ['__package__', location.directory ? name : dot < 0 ? '' : name.slice(0, dot)],
      [IMPORT_ROOT, root], ['__file__', location.file],
    ]);
    if (location.directory) globals.set('__path__', [location.directory]);
    const environment = new Environment(vm.builtins, globals);
    const record = { name, directory: location.directory, exports: markModule(environment.bindings, environment), loading: true };
    records.set(key, record);
    locations.set(locationKey, record);
    try {
      if (location.file) {
        let code;
        try { code = validateChunk(compile(fs.readFileSync(location.file, 'utf8'), location.file)); }
        catch (error) {
          if (!(error instanceof KynError) || !['SyntaxError', 'E_LEX', 'E_INDENT'].includes(error.code)) throw error;
          const syntax = new KynException('SyntaxError', error.message);
          syntax.span = error.span;
          throw syntax;
        }
        vm.run(options.optimize ? optimizeBytecode(code).code : code, environment);
      }
      record.loading = false;
      if (parent) parent.exports.set(shortName, record.exports);
      return record;
    } catch (error) {
      for (const [alias, cached] of records) if (cached === record) records.delete(alias);
      locations.delete(locationKey);
      if (parent?.exports.get(shortName) === record.exports) parent.exports.delete(shortName);
      throw error;
    }
  };

  const loader = (name, _machine, filename, descriptor = {}, environment = null) => {
    const root = environment?.bindings.get(IMPORT_ROOT) ?? directoryOf(filename);
    const level = descriptor.level ?? 0;
    if (!Number.isSafeInteger(level) || level < 0 || (name && !MODULE_NAME.test(name)) || (!name && !level)) {
      throw new KynException('ImportError', `Tên module không hợp lệ: ${name}.`);
    }
    let absolute = name;
    if (level) {
      const packageName = environment?.bindings.get('__package__');
      if (typeof packageName !== 'string' || !packageName) throw new KynException('ImportError', 'Import tương đối cần một package đang thực thi.');
      const parts = packageName.split('.');
      if (level > parts.length) throw new KynException('ImportError', 'Import tương đối vượt ra ngoài package gốc.');
      absolute = [...parts.slice(0, parts.length - level + 1), ...(name ? name.split('.') : [])].join('.');
    }
    const record = load(absolute, root);
    if (descriptor.names && record.directory) {
      let requested = descriptor.names.map(item => item.name);
      if (requested.includes('*')) requested = record.exports.has('__all__') ? Array.from(iterate(record.exports.get('__all__'), vm)) : [];
      for (const child of requested) {
        if (typeof child !== 'string' || !MODULE_NAME.test(child) || record.exports.has(child)) continue;
        try { load(absolute + '.' + child, root); }
        catch (error) {
          if (!(error instanceof KynException) || error.type !== 'ModuleNotFoundError' || error.moduleName !== absolute + '.' + child) throw error;
        }
      }
    }
    return descriptor.names === null && !descriptor.alias ? load(absolute.split('.')[0], root).exports : record.exports;
  };

  const normalizedPolicy = options.policy ? normalizePolicy(options.policy, Boolean(options.sandbox ?? true)) : (options.sandbox ? normalizePolicy(null, true) : null);
  const policyChecker = normalizedPolicy ? createPolicyChecker(normalizedPolicy) : null;
  const userStdout = options.stdout || (text => process.stdout.write(String(text)));
  const tracedStdout = (msg) => {
    userStdout(msg);
    if (vm && vm.traceEnabled) {
      vm._recordTrace({ step: vm.steps, line: vm._span?.line ?? null, stdout: String(msg), memoryBytes: vm.memoryBytes });
    }
  };

  vm = new VirtualMachine({
    ...options,
    stdout: tracedStdout,
    policy: normalizedPolicy,
    policyChecker,
    maxSteps: options.maxSteps ?? normalizedPolicy?.limits?.maxSteps ?? 1e7,
    maxFrames: options.maxFrames ?? normalizedPolicy?.limits?.maxFrames ?? 256,
    maxMemoryBytes: options.maxMemoryBytes ?? normalizedPolicy?.limits?.maxMemoryBytes ?? (128 * 1024 * 1024),
    maxWallTimeMs: options.maxWallTimeMs ?? normalizedPolicy?.limits?.maxWallTimeMs ?? null,
    builtins: { ...createBuiltins({ ...options, stdout: tracedStdout }), ...(options.builtins ?? {}) },
    moduleLoader: loader,
  });

  const globalsFor = (globals, filename) => {
    const actual = globals instanceof Environment ? globals.bindings.get('__file__')
      : globals instanceof Map ? globals.get('__file__') : globals.__file__;
    const root = directoryOf(typeof actual === 'string' ? actual : filename);
    if (globals instanceof Environment) {
      if (!globals.bindings.has(IMPORT_ROOT)) globals.bindings.set(IMPORT_ROOT, root);
      return globals;
    }
    const initial = new Map(globals instanceof Map ? globals : Object.entries(globals));
    initial.set(IMPORT_ROOT, root);
    if (!initial.has('__file__')) initial.set('__file__', filename);
    if (!initial.has('__package__')) initial.set('__package__', '');
    return initial;
  };

  vm.registerNativeModules(nativeModules);
  return {
    vm,
    run(source, { filename = '<string>', globals = {} } = {}) {
      const code = validateChunk(compile(source, filename));
      return vm.run(options.optimize ? optimizeBytecode(code).code : code, globalsFor(globals, filename));
    },
    runBytecode(code, globals = {}) { return vm.run(validateChunk(code), globalsFor(globals, code.filename)); },
  };
}

export function createSandbox(policy = {}, extraOptions = {}) {
  const normalized = normalizePolicy(policy, true);
  const runtime = createRuntime({
    ...extraOptions,
    sandbox: true,
    policy: normalized,
    maxSteps: extraOptions.maxSteps ?? normalized.limits.maxSteps ?? 10_000_000,
    maxFrames: extraOptions.maxFrames ?? normalized.limits.maxFrames ?? 256,
    maxMemoryBytes: extraOptions.maxMemoryBytes ?? normalized.limits.maxMemoryBytes ?? (128 * 1024 * 1024),
    maxWallTimeMs: extraOptions.maxWallTimeMs ?? normalized.limits.maxWallTimeMs ?? null,
    wasmOffload: extraOptions.wasmOffload ?? normalized.wasmOffload,
    trace: extraOptions.trace ?? normalized.trace,
    traceLimit: extraOptions.traceLimit ?? normalized.traceLimit ?? 1000,
  });
  let lastEnv = null;
  return {
    policy: normalized,
    vm: runtime.vm,
    run(source, runOpts = {}) {
      lastEnv = runtime.run(source, runOpts);
      return lastEnv;
    },
    call(fnOrName, args = [], kwargs = new Map()) {
      const callable = typeof fnOrName === 'string'
        ? (lastEnv ? lastEnv.get(fnOrName) : (() => { throw new KynException('NameError', `name '${fnOrName}' is not defined`); })())
        : fnOrName;
      return runtime.vm.call(callable, args, kwargs);
    },
    getTrace() { return runtime.vm.getTrace(); },
    getStats() { return runtime.vm.getStats(); },
    reset() {
      lastEnv = null;
      runtime.vm.resetStats();
    },
  };
}

export function run(source, options = {}) {
  const { filename = '<string>', globals = {}, ...runtimeOptions } = options;
  if (typeof source !== 'string') throw new KynError('E_SOURCE', 'Mã nguồn phải là chuỗi UTF-8.');
  return createRuntime(runtimeOptions).run(source, { filename, globals });
}
