// Language values are deliberately separate from JavaScript's property model.
// Synchronous native callbacks inherit their VM even when using the optional helper API.
let currentVM = null;
export function withValueContext(vm, action) {
  const previous = currentVM;
  currentVM = vm;
  try { return action(); } finally { currentVM = previous; }
}
export class KynException extends Error {
  constructor(type = 'Exception', message = '') {
    super(String(message));
    this.name = 'KynException';
    this.type = typeof type === 'string' ? type : type.name;
    this.exceptionType = type instanceof KynExceptionType ? type : null;
    this.args = new KynTuple(message === '' ? [] : [message]);
    this.cause = null;
    this.frames = [];
  }
}

const exceptionBases = new Map([
  ['BaseException', null], ['Exception', 'BaseException'],
  ['ArithmeticError', 'Exception'], ['ZeroDivisionError', 'ArithmeticError'],
  ['OverflowError', 'ArithmeticError'], ['LookupError', 'Exception'],
  ['IndexError', 'LookupError'], ['KeyError', 'LookupError'],
  ['UnboundLocalError', 'NameError'], ['NameError', 'Exception'],
  ['ModuleNotFoundError', 'ImportError'], ['ImportError', 'Exception'],
  ['StopIteration', 'Exception'], ['RecursionError', 'RuntimeError'],
  ['NotImplementedError', 'RuntimeError'], ['FileNotFoundError', 'OSError'],
]);
export class KynExceptionType {
  constructor(name, baseName = exceptionBases.has(name) ? exceptionBases.get(name) : 'Exception') {
    this.name = name;
    this.baseName = baseName;
    this.attributes = new Map();
  }
  matches(error) {
    let current = error.exceptionType || new KynExceptionType(error.type);
    const visited = new Set();
    while (current && !visited.has(current.name)) {
      if (current.name === this.name) return true;
      visited.add(current.name);
      current = current.baseName instanceof KynExceptionType ? current.baseName
        : current.baseName === null ? null : new KynExceptionType(current.baseName);
    }
    return false;
  }
}

export class Environment {
  constructor(parent = null, initial = {}) {
    this.parent = parent;
    this.bindings = new Map(initial instanceof Map ? initial : Object.entries(initial));
    this.constants = null;
    this.globalNames = null;
    this.nonlocalNames = null;
    this.declaredLocals = null;
    this._globalScope = null;
    this.isBuiltins = false;
  }
  globalScope() {
    if (this._globalScope) return this._globalScope;
    let scope = this;
    while (scope.parent && !scope.parent.isBuiltins) scope = scope.parent;
    this._globalScope = scope;
    return scope;
  }
  nonlocalScope(name) {
    let scope = this.parent;
    const global = this.globalScope();
    while (scope && scope !== global && !scope.isBuiltins) {
      if (scope.bindings.has(name) || scope.declaredLocals?.has(name)) return scope;
      scope = scope.parent;
    }
    throw new KynException('NameError', `no binding for nonlocal '${name}' found`);
  }
  owner(name) {
    if (this.globalNames?.has(name) && this.globalScope() !== this) return this.globalScope().owner(name);
    if (this.nonlocalNames?.has(name)) return this.nonlocalScope(name);
    if (this.bindings.has(name) || this.declaredLocals?.has(name)) return this;
    return this.parent ? this.parent.owner(name) : null;
  }
  get(name) {
    if (!this.globalNames?.has(name) && !this.nonlocalNames?.has(name)) {
      const val = this.bindings.get(name);
      if (val !== undefined || this.bindings.has(name)) return val;
    }
    const scope = this.owner(name);
    if (!scope) throw new KynException('NameError', `name '${name}' is not defined`);
    const val = scope.bindings.get(name);
    if (val === undefined && !scope.bindings.has(name)) {
      throw new KynException(scope === this ? 'UnboundLocalError' : 'NameError', `name '${name}' is not bound`);
    }
    return val;
  }
  has(name) { const scope = this.owner(name); return scope !== null && scope.bindings.has(name); }
  set(name, value) {
    if (!this.globalNames && !this.nonlocalNames && !this.constants) {
      this.bindings.set(name, value);
      return value;
    }
    const scope = this.globalNames?.has(name) ? this.globalScope()
      : this.nonlocalNames?.has(name) ? this.nonlocalScope(name) : this;
    if (scope.constants?.has(name)) throw new KynException('TypeError', `cannot assign to constant '${name}'`);
    scope.bindings.set(name, value);
    return value;
  }
  delete(name) {
    const scope = this.globalNames?.has(name) ? this.globalScope()
      : this.nonlocalNames?.has(name) ? this.nonlocalScope(name) : this;
    if (scope.constants?.has(name)) throw new KynException('TypeError', `cannot delete constant '${name}'`);
    if (!scope.bindings.delete(name)) throw new KynException('NameError', `name '${name}' is not defined`);
    return null;
  }
  entries() { return this.bindings.entries(); }
  setConst(name, value) {
    if (this.bindings.has(name)) throw new KynException('TypeError', `name '${name}' is already declared`);
    this.bindings.set(name, value);
    (this.constants || (this.constants = new Set())).add(name);
    return value;
  }
  setGlobal(name, value) {
    if (this.nonlocalNames?.has(name)) throw new KynException('SyntaxError', `'${name}' is nonlocal and global`);
    (this.globalNames || (this.globalNames = new Set())).add(name);
    if (arguments.length > 1) return this.globalScope().set(name, value);
    return null;
  }
  setNonlocal(name, value) {
    if (this.globalNames?.has(name)) throw new KynException('SyntaxError', `'${name}' is nonlocal and global`);
    const scope = this.nonlocalScope(name);
    (this.nonlocalNames || (this.nonlocalNames = new Set())).add(name);
    if (arguments.length > 1) return scope.set(name, value);
    return null;
  }
}

export class NativeFunction {
  constructor(name, callback) { this.name = name; this.callback = callback; }
}
export class KynFunction {
  constructor(name, params = [], code = null, closure = null, defaults = new Map(), isGenerator = false, isAsync = false) {
    if (typeof name === 'object' && name !== null) {
      const options = name;
      ({ name, params = [], code, closure = null, defaults = new Map(), isGenerator = false, isAsync = false } = options);
    }
    this.name = name;
    this.isGenerator = Boolean(isGenerator);
    this.isAsync = Boolean(isAsync);
    this.params = params;
    this.code = code;
    this.closure = closure;
    this.defaults = defaults instanceof Map ? defaults : new Map(Object.entries(defaults));
  }
}
export class KynBoundMethod {
  constructor(callable, self) { this.callable = callable; this.self = self; this.name = callable.name; }
}
// JavaScript's primitive NaN cannot carry the identity needed by Python keys.
export class KynNaN {
  constructor() { Object.freeze(this); }
  valueOf() { return NaN; }
}
export function floatValue(number) {
  if (typeof number !== 'number') throw new KynException('TypeError', 'floatValue() requires a native number');
  return Number.isNaN(number) ? new KynNaN() : number;
}
const isFloat = value => typeof value === 'number' || value instanceof KynNaN;
const isNaNValue = value => value instanceof KynNaN || typeof value === 'number' && Number.isNaN(value);
const boxFloatResult = value => typeof value === 'number' ? floatValue(value) : value;

export class KynTuple {
  constructor(items = []) { this.items = Object.freeze(Array.from(items)); }
  get length() { return this.items.length; }
  [Symbol.iterator]() { return this.items[Symbol.iterator](); }
}
export class KynSlice {
  constructor(start = null, stop = null, step = null) { this.start = start; this.stop = stop; this.step = step; }
}
export class KynRange {
  constructor(start, stop, step = 1n) {
    if (stop === undefined) { stop = start; start = 0n; }
    this.start = integer(start);
    this.stop = integer(stop);
    this.step = integer(step);
    if (this.step === 0n) throw new KynException('ValueError', 'range() step must not be zero');
  }
  get length() {
    const distance = this.step > 0n ? this.stop - this.start : this.start - this.stop;
    const stride = this.step > 0n ? this.step : -this.step;
    return distance <= 0n ? 0n : (distance + stride - 1n) / stride;
  }
  *[Symbol.iterator]() {
    for (let x = this.start; this.step > 0n ? x < this.stop : x > this.stop; x += this.step) yield x;
  }
}
export class KynClass {
  constructor(name, namespace = new Map(), bases = []) {
    this.name = name;
    this.attributes = new Map(namespace instanceof Environment ? namespace.entries()
      : namespace instanceof Map ? namespace : Object.entries(namespace));
    this.bases = bases.slice();
    if (bases.some(base => !(base instanceof KynClass))) throw new KynException('TypeError', 'bases must be classes');
    if (new Set(bases).size !== bases.length) throw new KynException('TypeError', 'duplicate base class');
    const lists = [...bases.map(base => base.mro.slice()), bases.slice()];
    this.mro = [this];
    while (lists.some(list => list.length)) {
      const active = lists.filter(list => list.length);
      const head = active.map(list => list[0]).find(candidate => active.every(list => !list.slice(1).includes(candidate)));
      if (!head) throw new KynException('TypeError', 'inconsistent method resolution order');
      this.mro.push(head);
      for (const list of active) if (list[0] === head) list.shift();
    }
  }
  lookup(name) {
    for (const cls of this.mro) if (cls.attributes.has(name)) return cls.attributes.get(name);
    throw new KynException('AttributeError', `class '${this.name}' has no attribute '${name}'`);
  }
}
export class KynInstance {
  constructor(cls) { this.cls = cls; this.attributes = new Map(); }
}
export class KynSuper {
  constructor(startClass, instanceOrClass) {
    if (!(startClass instanceof KynClass)) throw new KynException('TypeError', 'super() argument 1 must be a class');
    const owner = instanceOrClass instanceof KynInstance ? instanceOrClass.cls : instanceOrClass;
    if (!(owner instanceof KynClass) || !owner.mro.includes(startClass)) {
      throw new KynException('TypeError', 'super(type, obj): obj must be an instance or subtype of type');
    }
    this.startClass = startClass;
    this.instanceOrClass = instanceOrClass;
    this.owner = owner;
  }
}

export class KynHostRef {
  constructor(hostId, handleId, expiresAtMs = 0, typeTag = null) {
    this.hostId = String(hostId);
    this.handleId = String(handleId);
    this.expiresAtMs = Number(expiresAtMs) || 0;
    this.typeTag = typeTag == null ? null : String(typeTag);
  }
}

export class KynSealedBox {
  constructor(ciphertext, keyId = 'default', iv = '', tag = '') {
    this.ciphertext = String(ciphertext);
    this.keyId = String(keyId);
    this.iv = String(iv);
    this.tag = String(tag);
  }
}

export class HostResourceRegistry {
  constructor() {
    this._seq = 0;
    this._items = new Map();
  }
  register(hostId, value, ttlMs = 60_000, typeTag = null) {
    this.pruneExpired();
    const handleId = `href_${++this._seq}_${Math.random().toString(36).slice(2, 8)}`;
    const expiresAtMs = ttlMs > 0 ? Date.now() + Number(ttlMs) : 0;
    this._items.set(handleId, { hostId: String(hostId), value, expiresAtMs });
    return new KynHostRef(hostId, handleId, expiresAtMs, typeTag);
  }
  resolve(ref, currentHostId) {
    if (!(ref instanceof KynHostRef)) {
      throw new KynException('TypeError', 'resolve_ref() expects a HostRef.');
    }
    if (ref.hostId !== String(currentHostId)) {
      throw new KynException('PermissionError', `E_HOST_CAPABILITY: HostRef belongs to '${ref.hostId}', cannot access from '${currentHostId}'.`);
    }
    const entry = this._items.get(ref.handleId);
    const effectiveExpiry = entry ? entry.expiresAtMs : ref.expiresAtMs;
    if (effectiveExpiry > 0 && Date.now() > effectiveExpiry) {
      this._items.delete(ref.handleId);
      throw new KynException('RuntimeError', `E_LEASE_EXPIRED: HostRef '${ref.handleId}' lease expired.`);
    }
    if (!entry) {
      throw new KynException('RuntimeError', `E_LEASE_EXPIRED: HostRef '${ref.handleId}' is not active on '${currentHostId}'.`);
    }
    return entry.value;
  }
  pruneExpired(now = Date.now()) {
    let removed = 0;
    for (const [id, entry] of this._items.entries()) {
      if (entry.expiresAtMs > 0 && now > entry.expiresAtMs) {
        this._items.delete(id);
        removed++;
      }
    }
    return removed;
  }
  get size() { return this._items.size; }
}

const modules = new WeakMap();
export function markModule(module, environment = null) {
  if (!(module instanceof Map)) throw new KynException('TypeError', 'module exports must be a Map');
  if (!modules.has(module) || environment !== null) modules.set(module, environment);
  return module;
}
export function typeName(value) {
  if (value === null) return 'NoneType';
  if (typeof value === 'boolean') return 'bool';
  if (typeof value === 'bigint') return 'int';
  if (isFloat(value)) return 'float';
  if (typeof value === 'string') return 'str';
  if (Array.isArray(value)) return 'list';
  if (value instanceof KynTuple) return 'tuple';
  if (value instanceof Map) return modules.has(value) ? 'module' : 'dict';
  if (value instanceof Set) return 'set';
  if (value instanceof KynRange) return 'range';
  if (value instanceof KynSlice) return 'slice';
  if (value instanceof KynGenerator) return 'generator';
  if (value instanceof KynCoroutine) return 'coroutine';
  if (value instanceof KynIterator) return 'iterator';
  if (value instanceof KynSuper) return 'super';
  if (value instanceof KynHostRef) return 'host_ref';
  if (value instanceof KynSealedBox) return 'sealed_box';
  if (value instanceof KynInstance) return value.cls.name;
  if (value instanceof KynException) return value.type;
  if (value instanceof KynClass || value instanceof KynExceptionType) return 'type';
  if (value instanceof NativeFunction || value instanceof KynFunction || value instanceof KynBoundMethod) return 'function';
  return 'unsupported host value';
}
export function integer(value) {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'boolean') return value ? 1n : 0n;
  throw new KynException('TypeError', `'${typeName(value)}' cannot be interpreted as an integer`);
}
const numeric = value => integral(value) || isFloat(value);
const integral = value => typeof value === 'bigint' || typeof value === 'boolean';
function asFloat(value) {
  const result = Number(value);
  if (integral(value) && !Number.isFinite(result)) throw new KynException('OverflowError', 'integer too large to convert to float');
  return result;
}
function charge(vm, amount = 1) { if (vm) vm.consumeStep(amount); }
function boundedSize(size, vm, bytesPerUnit = 8) {
  if (size < 0n) return 0;
  const numericSize = size > BigInt(Number.MAX_SAFE_INTEGER) ? Infinity : Number(size);
  if (vm?.allocateMemory) vm.allocateMemory(numericSize * bytesPerUnit);
  charge(vm, numericSize);
  if (size > 10000000n) throw new KynException('MemoryError', 'requested value is too large');
  return numericSize;
}
function lookupAttribute(cls, name, start = 0) {
  for (let i = start; i < cls.mro.length; i++) {
    const attributes = cls.mro[i].attributes;
    if (attributes.has(name)) return { found: true, value: attributes.get(name) };
  }
  return { found: false };
}
export function special(value, name, vm = currentVM) {
  if (!(value instanceof KynInstance)) return null;
  const found = lookupAttribute(value.cls, name);
  return found.found ? descriptorGet(found.value, value, value.cls, vm) : null;
}
function isDataDescriptor(value) {
  return value instanceof KynInstance
    && (lookupAttribute(value.cls, '__set__').found || lookupAttribute(value.cls, '__delete__').found);
}
function descriptorCall(callable, args, vm) {
  if (!vm) throw new KynException('TypeError', 'user attribute hooks require a VM');
  return vm.call(callable, args);
}
function descriptorGet(value, instance, owner, vm) {
  if (value instanceof KynFunction || value instanceof NativeFunction) {
    return instance === null ? value : new KynBoundMethod(value, instance);
  }
  const getter = special(value, '__get__', vm);
  return getter === null ? value : descriptorCall(getter, [instance, owner], vm);
}
export function lengthValue(value, vm = currentVM) {
  if (typeof value === 'string') return BigInt(Array.from(value).length);
  if (Array.isArray(value) || value instanceof KynTuple) return BigInt(value.length);
  if (value instanceof Map || value instanceof Set) return BigInt(value.size);
  if (value instanceof KynRange) return value.length;
  const method = special(value, '__len__', vm);
  if (method && vm) {
    const size = integer(vm.call(method, []));
    if (size < 0n) throw new KynException('ValueError', '__len__() must return a nonnegative integer');
    return size;
  }
  throw new KynException('TypeError', `object of type '${typeName(value)}' has no len()`);
}
export function truthy(value, vm = currentVM) {
  if (value === null || value === false) return false;
  if (typeof value === 'bigint' || isFloat(value)) return value !== 0 && value !== 0n;
  if (typeof value === 'string' || Array.isArray(value) || value instanceof KynTuple) return value.length !== 0;
  if (value instanceof Map || value instanceof Set) return value.size !== 0;
  if (value instanceof KynRange) return value.length !== 0n;
  if (value instanceof KynInstance && vm) {
    const method = special(value, '__bool__', vm);
    if (method) {
      const result = vm.call(method, []);
      if (typeof result !== 'boolean') throw new KynException('TypeError', '__bool__ must return bool');
      return result;
    }
    if (special(value, '__len__', vm)) return lengthValue(value, vm) !== 0n;
  }
  return true;
}
function quote(text) {
  const delimiter = text.includes("'") && !text.includes('"') ? '"' : "'";
  let result = delimiter;
  for (const char of text) {
    const cp = char.codePointAt(0);
    if (char === delimiter || char === '\\') result += '\\' + char;
    else if (char === '\n') result += '\\n';
    else if (char === '\r') result += '\\r';
    else if (char === '\t') result += '\\t';
    else if (cp < 32 || cp === 127) result += '\\x' + cp.toString(16).padStart(2, '0');
    else result += char;
  }
  return result + delimiter;
}
export function repr(value, vm = currentVM, seen = new Set()) {
  charge(vm);
  if (value === null) return 'None';
  if (value === true) return 'True';
  if (value === false) return 'False';
  if (typeof value === 'bigint') return String(value);
  if (isFloat(value)) {
    if (isNaNValue(value)) return 'nan';
    if (!Number.isFinite(value)) return value < 0 ? '-inf' : 'inf';
    if (Object.is(value, -0)) return '-0.0';
    const rendered = String(value);
    return Number.isInteger(value) && !rendered.includes('e') ? `${rendered}.0` : rendered;
  }
  if (typeof value === 'string') return quote(value);
  if (value instanceof KynRange) return `range(${value.start}, ${value.stop}${value.step === 1n ? '' : ', ' + value.step})`;
  if (value instanceof KynSlice) return `slice(${value.start ?? 'None'}, ${value.stop ?? 'None'}, ${value.step ?? 'None'})`;
  if (value instanceof KynIterator) return '<iterator>';
  if (value instanceof KynException) return `${value.type}(${value.args.items.map(x => repr(x, vm, seen)).join(', ')})`;
  if (value instanceof KynExceptionType || value instanceof KynClass) return `<class '${value.name}'>`;
  if (value instanceof KynSuper) return `<super: <class '${value.startClass.name}'>, ${repr(value.instanceOrClass, vm, seen)}>`;
  if (value instanceof KynHostRef) return `<host_ref ${value.hostId}:${value.handleId}>`;
  if (value instanceof KynSealedBox) return `<sealed_box key=${value.keyId}>`;
  if (value instanceof NativeFunction || value instanceof KynFunction || value instanceof KynBoundMethod) return `<function ${value.name}>`;
  if (value instanceof KynInstance) {
    const method = special(value, '__repr__', vm);
    if (method && vm) {
      const result = vm.call(method, []);
      if (typeof result !== 'string') throw new KynException('TypeError', '__repr__ returned non-string');
      return result;
    }
    return `<${value.cls.name} object>`;
  }
  if (seen.has(value)) return Array.isArray(value) ? '[...]' : value instanceof Map ? '{...}' : '(...)';
  seen.add(value);
  try {
    if (Array.isArray(value)) return '[' + value.map(x => repr(x, vm, seen)).join(', ') + ']';
    if (value instanceof KynTuple) return '(' + value.items.map(x => repr(x, vm, seen)).join(', ') + (value.length === 1 ? ',' : '') + ')';
    if (value instanceof Map) return '{' + [...value].map(([k, v]) => repr(k, vm, seen) + ': ' + repr(v, vm, seen)).join(', ') + '}';
    if (value instanceof Set) return value.size ? '{' + [...value].map(x => repr(x, vm, seen)).join(', ') + '}' : 'set()';
    throw new KynException('TypeError', 'unsupported host value');
  } finally { seen.delete(value); }
}
export function strValue(value, vm = currentVM) {
  if (typeof value === 'string') return value;
  if (value instanceof KynException) return value.message;
  const method = special(value, '__str__', vm);
  if (method && vm) {
    const result = vm.call(method, []);
    if (vm._suspended) return '';
    if (typeof result !== 'string') throw new KynException('TypeError', '__str__ returned non-string');
    return result;
  }
  return repr(value, vm);
}

export function equals(a, b, vm = currentVM, seen = null) {
  charge(vm);
  if (a === b && (typeof a === 'string' || typeof a === 'bigint' || typeof a === 'boolean' || a === null)) return true;
  if (numeric(a) && numeric(b)) {
    if (isNaNValue(a) || isNaNValue(b)) return false;
    if (integral(a) && integral(b)) return integer(a) === integer(b);
    if (isFloat(a) && isFloat(b)) return a === b;
    const number = isFloat(a) ? a : b;
    const int = integral(a) ? integer(a) : integer(b);
    return Number.isFinite(number) && Number.isInteger(number) && BigInt(number) === int;
  }
  if (a instanceof KynInstance && vm) {
    const method = special(a, '__eq__', vm);
    if (method) return truthy(vm.call(method, [b]), vm);
  }
  if (b instanceof KynInstance && vm) {
    const method = special(b, '__eq__', vm);
    if (method) return truthy(vm.call(method, [a]), vm);
  }
  if (a === b) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object') return false;
  if (!seen) seen = new Map();
  if (seen.get(a)?.has(b)) return true;
  if (!seen.has(a)) seen.set(a, new Set());
  seen.get(a).add(b);
  if (Array.isArray(a) && Array.isArray(b) || a instanceof KynTuple && b instanceof KynTuple) {
    const left = a instanceof KynTuple ? a.items : a;
    const right = b instanceof KynTuple ? b.items : b;
    return left.length === right.length && left.every((v, i) => containerEquals(v, right[i], vm, seen));
  }
  if (a instanceof Map && b instanceof Map) {
    if (a.size !== b.size) return false;
    for (const [key, value] of a) {
      const found = findKey(b, key, vm);
      if (!found.found || !containerEquals(value, b.get(found.key), vm, seen)) return false;
    }
    return true;
  }
  if (a instanceof Set && b instanceof Set) return a.size === b.size && [...a].every(x => findKey(b, x, vm).found);
  if (a instanceof KynRange && b instanceof KynRange) {
    return a.length === b.length && (a.length === 0n || a.start === b.start && (a.length === 1n || a.step === b.step));
  }
  return false;
}
function containerEquals(a, b, vm, seen) { return a === b || equals(a, b, vm, seen); }
function hashable(key, vm) {
  if (Array.isArray(key) || key instanceof Map || key instanceof Set || key instanceof KynSlice) {
    throw new KynException('TypeError', `unhashable type: '${typeName(key)}'`);
  }
  if (key instanceof KynTuple) for (const item of key.items) hashable(item, vm);
  if (key instanceof KynInstance && special(key, '__eq__', vm) && !special(key, '__hash__', vm)) {
    throw new KynException('TypeError', `unhashable type: '${key.cls.name}'`);
  }
  charge(vm);
}
export function findKey(container, key, vm) {
  hashable(key, vm);
  if (container.has(key)) return { found: true, key };
  const tk = typeof key;
  if (tk === 'string' || key === null || tk === 'symbol') return { found: false, key };
  const isNumKey = tk === 'bigint' || tk === 'number' || tk === 'boolean';
  for (const existing of container.keys()) {
    if (isNumKey && typeof existing === 'string') continue;
    if (equals(existing, key, vm)) return { found: true, key: existing };
  }
  return { found: false, key };
}
const keyVersions = new WeakMap();
function keyVersion(container) { return keyVersions.get(container) || 0; }
function keysChanged(container) { keyVersions.set(container, keyVersion(container) + 1); }
function deleteKey(container, key) {
  if (!container.delete(key)) return false;
  keysChanged(container);
  return true;
}
function clearKeys(container) {
  if (container.size) { container.clear(); keysChanged(container); }
}
export function dictSet(dict, key, value, vm = currentVM) {
  const found = findKey(dict, key, vm);
  dict.set(found.key, value);
  if (!found.found) keysChanged(dict);
  return null;
}
export function setAdd(set, value, vm = currentVM) {
  const found = findKey(set, value, vm);
  if (!found.found) { set.add(value); keysChanged(set); }
  return null;
}
function floorInt(a, b) {
  if (b === 0n) throw new KynException('ZeroDivisionError', 'integer division or modulo by zero');
  const quotient = a / b;
  const remainder = a % b;
  return remainder !== 0n && (remainder < 0n) !== (b < 0n) ? quotient - 1n : quotient;
}
function bigRatio(a, b) {
  if (b === 0n) throw new KynException('ZeroDivisionError', 'division by zero');
  if (a === 0n) return b < 0n ? -0 : 0;
  const negative = (a < 0n) !== (b < 0n);
  a = a < 0n ? -a : a; b = b < 0n ? -b : b;
  let exponent = a.toString(2).length - b.toString(2).length;
  if (exponent >= 0 ? a < (b << BigInt(exponent)) : (a << BigInt(-exponent)) < b) exponent--;
  if (exponent > 1023) throw new KynException('OverflowError', 'integer division result too large for a float');
  if (exponent < -1075) return negative ? -0 : 0;
  // Round once to significand/subnormal units without an intermediate 2**1024.
  const scale = Math.max(exponent - 52, -1074);
  const numerator = scale < 0 ? a << BigInt(-scale) : a;
  const denominator = scale > 0 ? b << BigInt(scale) : b;
  let significand = numerator / denominator;
  const twiceRemainder = 2n * (numerator % denominator);
  if (twiceRemainder > denominator || twiceRemainder === denominator && significand % 2n !== 0n) significand++;
  const result = Number(significand) * 2 ** scale;
  if (!Number.isFinite(result)) throw new KynException('OverflowError', 'integer division result too large for a float');
  return negative ? -result : result;
}
const binaryMethods = new Map([
  ['+', 'add'], ['-', 'sub'], ['*', 'mul'], ['/', 'truediv'], ['//', 'floordiv'],
  ['%', 'mod'], ['**', 'pow'], ['<<', 'lshift'], ['>>', 'rshift'], ['&', 'and'], ['|', 'or'], ['^', 'xor'], ['@', 'matmul'],
]);
export function binary(op, a, b, vm = currentVM) {
  charge(vm);
  if (typeof a === 'bigint' && typeof b === 'bigint') {
    if (op === '+') return a + b;
    if (op === '-') return a - b;
    if (op === '*') return a * b;
  }
  if (op === 'and') return truthy(a, vm) ? b : a;
  if (op === 'or') return truthy(a, vm) ? a : b;
  if (op === '|>') {
    if (!vm) throw new KynException('TypeError', 'pipeline requires a VM');
    return vm.call(b, [a]);
  }
  if (op === '..' || op === '..=') {
    const start = integer(a), end = integer(b), step = start <= end ? 1n : -1n;
    return new KynRange(start, op === '..=' ? end + step : end, step);
  }
  if (binaryMethods.has(op) && vm) {
    const method = special(a, `__${binaryMethods.get(op)}__`, vm);
    if (method !== null) return boxFloatResult(vm.call(method, [b]));
    const reflected = special(b, `__r${binaryMethods.get(op)}__`, vm);
    if (reflected !== null) return boxFloatResult(vm.call(reflected, [a]));
  }
  if (op === '+' && typeof a === 'string' && typeof b === 'string') { boundedSize(BigInt(a.length + b.length), vm); return a + b; }
  if (op === '+' && Array.isArray(a) && Array.isArray(b)) { boundedSize(BigInt(a.length + b.length), vm); return a.concat(b); }
  if (op === '+' && a instanceof KynTuple && b instanceof KynTuple) {
    boundedSize(BigInt(a.length + b.length), vm); return new KynTuple(a.items.concat(b.items));
  }
  if (op === '*' && (typeof a === 'string' || Array.isArray(a) || a instanceof KynTuple) && integral(b)
    || op === '*' && integral(a) && (typeof b === 'string' || Array.isArray(b) || b instanceof KynTuple)) {
    const sequence = integral(a) ? b : a;
    const count = integer(integral(a) ? a : b);
    const items = sequence instanceof KynTuple ? sequence.items : sequence;
    const total = boundedSize(BigInt(items.length) * (count > 0n ? count : 0n), vm);
    if (typeof sequence === 'string') { if (total > 0 && vm?.allocateMemory) vm.allocateMemory(total * 2); return total ? sequence.repeat(Number(count)) : ''; }
    const result = new Array(total);
    for (let i = 0; i < total; i++) result[i] = items[i % items.length];
    return sequence instanceof KynTuple ? new KynTuple(result) : result;
  }
  if (a instanceof Set && b instanceof Set && ['|', '&', '-', '^'].includes(op)) {
    const result = new Set();
    for (const item of a) if (op === '|' || op === '&' && findKey(b, item, vm).found
      || (op === '-' || op === '^') && !findKey(b, item, vm).found) setAdd(result, item, vm);
    if (op === '|' || op === '^') for (const item of b) if (op === '|' || !findKey(a, item, vm).found) setAdd(result, item, vm);
    return result;
  }
  if (a instanceof Map && b instanceof Map && op === '|') {
    const result = new Map(a);
    for (const [key, value] of b) dictSet(result, key, value, vm);
    return result;
  }
  if (!numeric(a) || !numeric(b)) throw new KynException('TypeError', `unsupported operands for ${op}: '${typeName(a)}' and '${typeName(b)}'`);
  if (['&', '|', '^', '<<', '>>'].includes(op)) {
    const left = integer(a), right = integer(b);
    if ((op === '<<' || op === '>>') && right < 0n) throw new KynException('ValueError', 'negative shift count');
    if (op === '<<') {
      if (left === 0n) return 0n;
      boundedSize(BigInt(left.toString(2).length) + right, vm);
      return left << right;
    }
    if (op === '>>') return right > BigInt(left.toString(2).length + 1) ? left < 0n ? -1n : 0n : left >> right;
    const value = op === '&' ? left & right : op === '|' ? left | right : left ^ right;
    return typeof a === 'boolean' && typeof b === 'boolean' ? value !== 0n : value;
  }
  if (integral(a) && integral(b)) {
    const left = integer(a), right = integer(b);
    if (op === '+') return left + right;
    if (op === '-') return left - right;
    if (op === '*') { charge(vm, Math.max(1, Math.ceil((left.toString(2).length + right.toString(2).length) / 64))); return left * right; }
    if (op === '//') return floorInt(left, right);
    if (op === '%') return left - floorInt(left, right) * right;
    if (op === '/') return bigRatio(left, right);
    if (op === '**' && right >= 0n) {
      if (left === 0n) return right === 0n ? 1n : 0n;
      if (left === 1n) return 1n;
      if (left === -1n) return right % 2n === 0n ? 1n : -1n;
      boundedSize(BigInt(left.toString(2).length) * right, vm);
      return left ** right;
    }
  }
  const left = asFloat(a), right = asFloat(b);
  if (['/', '//', '%'].includes(op) && right === 0) throw new KynException('ZeroDivisionError', 'float division or modulo by zero');
  if (op === '+') return floatValue(left + right);
  if (op === '-') return floatValue(left - right);
  if (op === '*') return floatValue(left * right);
  if (op === '/') return floatValue(left / right);
  if (op === '//') {
    let remainder = left % right;
    let division = (left - remainder) / right;
    if (remainder !== 0 && (remainder < 0) !== (right < 0)) division -= 1;
    let result = Math.floor(division);
    if (division - result > 0.5) result += 1;
    return floatValue(result === 0 ? (left / right < 0 || Object.is(left / right, -0) ? -0 : 0) : result);
  }
  if (op === '%') {
    let remainder = left % right;
    if (remainder !== 0 && (remainder < 0) !== (right < 0)) remainder += right;
    return floatValue(remainder === 0 ? (right < 0 ? -0 : 0) : remainder);
  }
  if (op === '**') {
    if (right === 0 || left === 1) return 1;
    if (left === 0 && right < 0) throw new KynException('ZeroDivisionError', '0.0 cannot be raised to a negative power');
    if (left < 0 && Number.isFinite(right) && !Number.isInteger(right)) throw new KynException('ValueError', 'complex results are not supported');
    const result = left ** right;
    if (!Number.isFinite(result) && Number.isFinite(left) && Number.isFinite(right)) throw new KynException('OverflowError', 'numerical result out of range');
    return floatValue(result);
  }
  throw new KynException('TypeError', `unsupported binary operator '${op}'`);
}
export function inplace(op, a, b, vm = currentVM) {
  charge(vm);
  const name = binaryMethods.get(op);
  const method = name ? special(a, `__i${name}__`, vm) : null;
  if (method !== null && vm) return boxFloatResult(vm.call(method, [b]));
  if (Array.isArray(a) && op === '+') {
    const source = b === a ? a.slice() : b;
    for (const item of iterate(source, vm)) {
      if (a.length >= 10000000) throw new KynException('MemoryError', 'requested value is too large');
      a.push(item);
    }
    return a;
  }
  if (Array.isArray(a) && op === '*' && integral(b)) {
    replaceList(a, binary(op, a, b, vm));
    return a;
  }
  if (a instanceof Set && b instanceof Set && ['|', '&', '-', '^'].includes(op)) {
    const result = binary(op, a, b, vm);
    for (const item of a) if (!result.has(item)) deleteKey(a, item);
    for (const item of result) setAdd(a, item, vm);
    return a;
  }
  if (a instanceof Map && op === '|') {
    updateDict(a, b, vm);
    return a;
  }
  return binary(op, a, b, vm);
}
export function unary(op, value, vm = currentVM) {
  charge(vm);
  if (op === 'not') return !truthy(value, vm);
  if (!['+', '-', '~'].includes(op)) throw new KynException('TypeError', `unsupported unary operator '${op}'`);
  const method = special(value, op === '+' ? '__pos__' : op === '-' ? '__neg__' : '__invert__', vm);
  if (method !== null && vm) return boxFloatResult(vm.call(method, []));
  if (op === '~') return ~integer(value);
  if (!numeric(value)) throw new KynException('TypeError', `bad operand type for unary ${op}: '${typeName(value)}'`);
  if (op === '+') return integral(value) ? integer(value) : boxFloatResult(value);
  if (op === '-') return integral(value) ? -integer(value) : floatValue(-asFloat(value));
  throw new KynException('TypeError', `unsupported unary operator '${op}'`);
}
function ordering(a, b, vm) {
  if (numeric(a) && numeric(b)) {
    if (isNaNValue(a) || isNaNValue(b)) return NaN; // Unordered, including inside sequences.
    a = typeof a === 'boolean' ? integer(a) : a;
    b = typeof b === 'boolean' ? integer(b) : b;
    return a < b ? -1 : a > b ? 1 : 0;
  }
  if (typeof a === 'string' && typeof b === 'string') {
    const left = Array.from(a), right = Array.from(b);
    for (let i = 0; i < Math.min(left.length, right.length); i++) {
      charge(vm);
      if (left[i] !== right[i]) return left[i].codePointAt(0) < right[i].codePointAt(0) ? -1 : 1;
    }
    return Math.sign(left.length - right.length);
  }
  throw new KynException('TypeError', `ordering not supported between '${typeName(a)}' and '${typeName(b)}'`);
}
const COMPARE_NAMES = new Map([['<', '__lt__'], ['<=', '__le__'], ['>', '__gt__'], ['>=', '__ge__']]);
export function compare(op, a, b, vm = currentVM) {
  if (typeof a === 'bigint' && typeof b === 'bigint') {
    charge(vm);
    if (op === '<=') return a <= b;
    if (op === '<') return a < b;
    if (op === '>=') return a >= b;
    if (op === '>') return a > b;
    if (op === '==') return a === b;
    if (op === '!=') return a !== b;
  }
  charge(vm);
  if (op === 'is') return a === b;
  if (op === 'is not') return a !== b;
  if (op === '==') return equals(a, b, vm);
  if (op === '!=') return !equals(a, b, vm);
  if (op === 'in' || op === 'not in') {
    let found = false;
    const method = special(b, '__contains__', vm);
    if (method && vm) found = truthy(vm.call(method, [a]), vm);
    else if (typeof b === 'string') {
      if (typeof a !== 'string') throw new KynException('TypeError', 'string membership requires a string');
      found = b.includes(a);
    } else if (b instanceof Map || b instanceof Set) found = findKey(b, a, vm).found;
    else if (b instanceof KynRange && integral(a)) {
      const number = integer(a);
      found = (b.step > 0n ? number >= b.start && number < b.stop : number <= b.start && number > b.stop)
        && (number - b.start) % b.step === 0n;
    } else for (const item of iterate(b, vm)) if (containerEquals(item, a, vm)) { found = true; break; }
    return op === 'in' ? found : !found;
  }
  if (!COMPARE_NAMES.has(op)) throw new KynException('TypeError', `unknown comparison '${op}'`);
  const method = special(a, COMPARE_NAMES.get(op), vm);
  if (method && vm) return vm.call(method, [b]);
  if (a instanceof Set && b instanceof Set) {
    const subset = [...a].every(x => findKey(b, x, vm).found);
    const superset = [...b].every(x => findKey(a, x, vm).found);
    return op === '<' ? subset && a.size < b.size : op === '<=' ? subset : op === '>' ? superset && a.size > b.size : superset;
  }
  if (Array.isArray(a) && Array.isArray(b) || a instanceof KynTuple && b instanceof KynTuple) {
    const left = a instanceof KynTuple ? a.items : a, right = b instanceof KynTuple ? b.items : b;
    for (let i = 0; i < Math.min(left.length, right.length); i++) {
      if (!containerEquals(left[i], right[i], vm)) return compare(op, left[i], right[i], vm);
    }
    a = BigInt(left.length); b = BigInt(right.length);
  }
  const order = ordering(a, b, vm);
  return op === '<' ? order < 0 : op === '<=' ? order <= 0 : op === '>' ? order > 0 : order >= 0;
}

export class KynIterator {
  constructor(next, vm = null, state = null) { this.advance = next; this.vm = vm; this.state = state; }
  next() { charge(this.vm); return this.advance(); }
  [Symbol.iterator]() { return this; }
  static fromState(state, vm = null) {
    if (!state || typeof state !== 'object') throw new KynException('RuntimeError', 'invalid iterator state');
    if (state.kind === 'range') {
      return new KynIterator(() => {
        const r = state.range;
        if (r.step > 0n ? state.current < r.stop : state.current > r.stop) {
          const val = state.current;
          state.current += r.step;
          return { done: false, value: val };
        }
        return { done: true };
      }, vm, state);
    }
    if (state.kind === 'seq') {
      return new KynIterator(() => {
        if (state.isString) {
          if (state.offset >= state.target.length) return { done: true };
          const cp = state.target.codePointAt(state.offset);
          const ch = String.fromCodePoint(cp);
          state.offset += ch.length;
          return { done: false, value: ch };
        }
        const items = state.target instanceof KynTuple ? state.target.items : state.target;
        if (state.index >= items.length) return { done: true };
        return { done: false, value: items[state.index++] };
      }, vm, state);
    }
    if (state.kind === 'container') {
      return new KynIterator(() => {
        if (state.exhausted) return { done: true };
        if (state.invalid || state.container.size !== state.size || keyVersion(state.container) !== state.version) {
          state.invalid = true;
          throw new KynException('RuntimeError', `${state.container instanceof Map ? 'dictionary' : 'set'} changed size or keys during iteration`);
        }
        if (state.index >= state.keys.length) { state.exhausted = true; return { done: true }; }
        return { done: false, value: state.keys[state.index++] };
      }, vm, state);
    }
    if (state.kind === 'enumerate') {
      return new KynIterator(() => {
        if (state.exhausted) return { done: true };
        const item = state.source.next();
        if (item.done) { state.exhausted = true; return { done: true }; }
        const idx = state.index;
        state.index += 1n;
        return { done: false, value: new KynTuple([idx, item.value]) };
      }, vm, state);
    }
    if (state.kind === 'zip') {
      return new KynIterator(() => {
        if (state.exhausted || !state.sources.length) { state.exhausted = true; return { done: true }; }
        const row = [];
        for (let i = 0; i < state.sources.length; i++) {
          const item = state.sources[i].next();
          if (!item.done) { row.push(item.value); continue; }
          state.exhausted = true;
          if (!state.strict) return { done: true };
          if (i > 0) throw new KynException('ValueError', `zip: argument ${i + 1} is shorter than argument 1`);
          for (let j = 1; j < state.sources.length; j++) {
            if (!state.sources[j].next().done) throw new KynException('ValueError', `zip: argument ${j + 1} is longer than argument 1`);
          }
          return { done: true };
        }
        return { done: false, value: new KynTuple(row) };
      }, vm, state);
    }
    if (state.kind === 'reversed') {
      return new KynIterator(() => {
        if (state.exhausted) return { done: true };
        if (typeof state.target === 'string') {
          if (!state.cursor) { state.exhausted = true; return { done: true }; }
          const end = state.cursor--;
          const low = state.target.charCodeAt(state.cursor);
          if (low >= 0xdc00 && low <= 0xdfff && state.cursor > 0) {
            const high = state.target.charCodeAt(state.cursor - 1);
            if (high >= 0xd800 && high <= 0xdbff) state.cursor--;
          }
          return { done: false, value: state.target.slice(state.cursor, end) };
        }
        if (state.index < 0n) { state.exhausted = true; return { done: true }; }
        let item;
        try { item = getItem(state.target, state.index, vm); } catch (err) {
          if (err instanceof KynException && (err.type === 'StopIteration' || err.type === 'IndexError')) {
            state.exhausted = true; return { done: true };
          }
          throw err;
        }
        state.index--;
        return { done: false, value: item };
      }, vm, state);
    }
    if (state.kind === 'map_hof') {
      return new KynIterator(() => {
        if (state.exhausted) return { done: true };
        const row = [];
        for (const src of state.sources) {
          const next = src.next();
          if (next.done) { state.exhausted = true; return { done: true }; }
          row.push(next.value);
        }
        const val = (vm || currentVM).call(state.fn, row);
        return { done: false, value: val };
      }, vm, state);
    }
    if (state.kind === 'filter_hof') {
      return new KynIterator(() => {
        if (state.exhausted) return { done: true };
        while (true) {
          const next = state.source.next();
          if (next.done) { state.exhausted = true; return { done: true }; }
          const keep = state.fn === null ? truthy(next.value, vm || currentVM) : truthy((vm || currentVM).call(state.fn, [next.value]), vm || currentVM);
          if (keep) return { done: false, value: next.value };
        }
      }, vm, state);
    }
    throw new KynException('RuntimeError', `unsupported iterator state kind: ${state.kind}`);
  }
}
export function iterate(value, vm = currentVM) {
  if (value instanceof KynIterator) {
    if (value.vm === vm || !vm) return value;
    return new KynIterator(() => value.next(), vm, value.state);
  }
  if (typeof value === 'string') return KynIterator.fromState({ kind: 'seq', target: value, offset: 0, isString: true }, vm);
  if (Array.isArray(value) || value instanceof KynTuple) return KynIterator.fromState({ kind: 'seq', target: value, index: 0, isString: false }, vm);
  if (value instanceof KynRange) return KynIterator.fromState({ kind: 'range', range: value, current: value.start }, vm);
  if (value instanceof Map || value instanceof Set) {
    return KynIterator.fromState({
      kind: 'container',
      container: value,
      keys: Array.from(value.keys()),
      index: 0,
      size: value.size,
      version: keyVersion(value),
      exhausted: false,
      invalid: false,
    }, vm);
  }
  let source;
  if (value instanceof KynInstance && vm) {
    const iterMethod = special(value, '__iter__', vm);
    if (iterMethod) {
      const result = vm.call(iterMethod, []);
      if (result instanceof KynIterator) return iterate(result, vm);
      const nextMethod = special(result, '__next__', vm);
      if (!nextMethod) throw new KynException('TypeError', '__iter__ returned a non-iterator');
      source = { next() {
        try { return { done: false, value: vm.call(nextMethod, []) }; }
        catch (error) {
          if (error instanceof KynException && new KynExceptionType('StopIteration').matches(error)) return { done: true };
          throw error;
        }
      } };
    } else {
      const itemMethod = special(value, '__getitem__', vm);
      if (itemMethod) {
        let index = 0n, exhausted = false;
        source = { next() {
          if (exhausted) return { done: true };
          try {
            const item = vm.call(itemMethod, [index]);
            index++;
            return { done: false, value: item };
          }
          catch (error) {
            if (error instanceof KynException && (new KynExceptionType('IndexError').matches(error)
              || new KynExceptionType('StopIteration').matches(error))) {
              exhausted = true;
              return { done: true };
            }
            throw error;
          }
        } };
      }
    }
  }
  if (!source) throw new KynException('TypeError', `'${typeName(value)}' object is not iterable`);
  return new KynIterator(() => source.next(), vm);
}
function sequenceIndex(index, length) {
  let result = integer(index);
  const size = typeof length === 'bigint' ? length : BigInt(length);
  if (result < 0n) result += size;
  if (result < 0n || result >= size) throw new KynException('IndexError', 'sequence index out of range');
  return result;
}
export function getItem(target, index, vm = currentVM) {
  charge(vm);
  if (target instanceof Map) {
    const found = findKey(target, index, vm);
    if (!found.found) throw new KynException('KeyError', repr(index, vm));
    return target.get(found.key);
  }
  if (index instanceof KynSlice) return getSlice(target, index.start, index.stop, index.step, vm);
  if (typeof target === 'string') { const chars = Array.from(target); return chars[Number(sequenceIndex(index, chars.length))]; }
  if (Array.isArray(target) || target instanceof KynTuple) return (target instanceof KynTuple ? target.items : target)[Number(sequenceIndex(index, target.length))];
  if (target instanceof KynRange) return target.start + sequenceIndex(index, target.length) * target.step;
  const method = special(target, '__getitem__', vm);
  if (method && vm) return vm.call(method, [index]);
  throw new KynException('TypeError', `'${typeName(target)}' object is not subscriptable`);
}
export function setItem(target, index, value, vm = currentVM) {
  charge(vm);
  if (target instanceof Map) return dictSet(target, index, value, vm);
  if (index instanceof KynSlice) return setSlice(target, index.start, index.stop, index.step, value, vm);
  if (Array.isArray(target)) { target[Number(sequenceIndex(index, target.length))] = value; return null; }
  const method = special(target, '__setitem__', vm);
  if (method && vm) { vm.call(method, [index, value]); return null; }
  throw new KynException('TypeError', `'${typeName(target)}' does not support item assignment`);
}
export function deleteItem(target, index, vm = currentVM) {
  charge(vm);
  if (target instanceof Map) {
    const found = findKey(target, index, vm);
    if (!found.found) throw new KynException('KeyError', repr(index, vm));
    deleteKey(target, found.key);
    return null;
  }
  if (Array.isArray(target)) {
    if (index instanceof KynSlice) {
      const [first, last, stride] = sliceBounds(BigInt(target.length), index.start, index.stop, index.step);
      if (stride === 1n) target.splice(Number(first), Number(last > first ? last - first : 0n));
      else {
        const removed = new Set();
        for (let i = first; stride > 0n ? i < last : i > last; i += stride) { charge(vm); removed.add(Number(i)); }
        charge(vm, target.length);
        replaceList(target, target.filter((_item, i) => !removed.has(i)));
      }
    } else target.splice(Number(sequenceIndex(index, target.length)), 1);
    return null;
  }
  const method = special(target, '__delitem__', vm);
  if (method !== null) { descriptorCall(method, [index], vm); return null; }
  throw new KynException('TypeError', `'${typeName(target)}' does not support item deletion`);
}
function sliceBounds(size, start, stop, step) {
  const stride = step === null ? 1n : integer(step);
  if (stride === 0n) throw new KynException('ValueError', 'slice step cannot be zero');
  const reverse = stride < 0n;
  const lower = reverse ? -1n : 0n, upper = reverse ? size - 1n : size;
  function clip(value, fallback) {
    if (value === null) return fallback;
    let index = integer(value);
    if (index < 0n) index += size;
    return index < lower ? lower : index > upper ? upper : index;
  }
  return [clip(start, reverse ? size - 1n : 0n), clip(stop, reverse ? -1n : size), stride];
}
export function getSlice(target, start = null, stop = null, step = null, vm = currentVM) {
  charge(vm);
  const method = special(target, '__getitem__', vm);
  if (method && vm) return vm.call(method, [new KynSlice(start, stop, step)]);
  if (!(typeof target === 'string' || Array.isArray(target) || target instanceof KynTuple || target instanceof KynRange)) {
    throw new KynException('TypeError', `'${typeName(target)}' is not sliceable`);
  }
  const items = typeof target === 'string' ? Array.from(target) : target instanceof KynTuple ? target.items : target;
  const size = target instanceof KynRange ? target.length : BigInt(items.length);
  const [first, last, stride] = sliceBounds(size, start, stop, step);
  if (target instanceof KynRange) return new KynRange(target.start + first * target.step, target.start + last * target.step, target.step * stride);
  const result = [];
  for (let i = first; stride > 0n ? i < last : i > last; i += stride) { charge(vm); result.push(items[Number(i)]); }
  return typeof target === 'string' ? result.join('') : target instanceof KynTuple ? new KynTuple(result) : result;
}

function replaceList(target, items) {
  target.length = items.length;
  for (let i = 0; i < items.length; i++) target[i] = items[i];
}
export function setSlice(target, start = null, stop = null, step = null, value, vm = currentVM) {
  charge(vm);
  const method = special(target, '__setitem__', vm);
  if (method !== null) { descriptorCall(method, [new KynSlice(start, stop, step), value], vm); return null; }
  if (!Array.isArray(target)) throw new KynException('TypeError', `'${typeName(target)}' does not support slice assignment`);
  const [first, last, stride] = sliceBounds(BigInt(target.length), start, stop, step);
  // Snapshot before mutation so aliasing, iterator errors and mismatches are safe.
  const replacement = [];
  for (const item of iterate(value, vm)) {
    if (replacement.length >= 10000000) throw new KynException('MemoryError', 'requested value is too large');
    replacement.push(item);
  }
  if (stride === 1n) {
    const end = last > first ? last : first;
    boundedSize(BigInt(target.length) - (end - first) + BigInt(replacement.length), vm);
    replaceList(target, target.slice(0, Number(first)).concat(replacement, target.slice(Number(end))));
  } else {
    const distance = stride > 0n ? last - first : first - last, stepSize = stride > 0n ? stride : -stride;
    const count = distance <= 0n ? 0n : (distance + stepSize - 1n) / stepSize;
    if (BigInt(replacement.length) !== count) {
      throw new KynException('ValueError', `attempt to assign sequence of size ${replacement.length} to extended slice of size ${count}`);
    }
    charge(vm, replacement.length);
    let offset = 0;
    for (let i = first; stride > 0n ? i < last : i > last; i += stride) target[Number(i)] = replacement[offset++];
  }
  return null;
}

function method(name, min, max, callback, keywordNames = []) {
  return new NativeFunction(name, (args, kwargs, vm) => {
    if (args.length < min || args.length > max) throw new KynException('TypeError', `${name}() takes ${min === max ? min : `${min} to ${max}`} arguments (${args.length} given)`);
    for (const key of kwargs.keys()) if (keywordNames !== null && !keywordNames.includes(key)) throw new KynException('TypeError', `${name}() got unexpected keyword '${key}'`);
    return callback(args, kwargs, vm);
  });
}
const aliases = new Map();
function stringArg(value) {
  if (typeof value !== 'string') throw new KynException('TypeError', 'expected a string');
  return value;
}
function listMethod(target, name) {
  if (name === 'append') return method(name, 1, 1, ([value]) => { target.push(value); return null; });
  if (name === 'extend') return method(name, 1, 1, ([value], _k, vm) => {
    const source = value === target ? target.slice() : value;
    for (const item of iterate(source, vm)) target.push(item);
    return null;
  });
  if (name === 'pop') return method(name, 0, 1, (args) => {
    const index = sequenceIndex(args.length ? args[0] : -1n, target.length);
    return target.splice(Number(index), 1)[0];
  });
  if (name === 'insert') return method(name, 2, 2, ([index, value]) => {
    let i = integer(index), size = BigInt(target.length);
    if (i < 0n) i += size;
    target.splice(Number(i < 0n ? 0n : i > size ? size : i), 0, value); return null;
  });
  if (name === 'remove') return method(name, 1, 1, ([value], _k, vm) => {
    const index = target.findIndex(item => containerEquals(item, value, vm));
    if (index < 0) throw new KynException('ValueError', 'list.remove(x): x not in list');
    target.splice(index, 1); return null;
  });
  if (name === 'clear') return method(name, 0, 0, () => { target.length = 0; return null; });
  if (name === 'copy') return method(name, 0, 0, (_a, _k, vm) => { charge(vm, target.length); return target.slice(); });
  if (name === 'reverse') return method(name, 0, 0, (_a, _k, vm) => { charge(vm, target.length); target.reverse(); return null; });
  if (name === 'count') return method(name, 1, 1, ([value], _k, vm) => BigInt(target.filter(x => containerEquals(x, value, vm)).length));
  if (name === 'index') return method(name, 1, 3, ([value, start = 0n, stop = BigInt(target.length)], _k, vm) => {
    const [first, last] = sliceBounds(BigInt(target.length), start, stop, 1n);
    for (let i = Number(first); i < Number(last); i++) if (containerEquals(target[i], value, vm)) return BigInt(i);
    throw new KynException('ValueError', 'value is not in sequence');
  });
  if (name === 'sort') return method(name, 0, 0, (_a, kwargs, vm) => {
    const key = kwargs.get('key') ?? null, reverse = truthy(kwargs.get('reverse') ?? false, vm);
    const sorted = target.map(value => ({ value, key: key === null ? value : vm.call(key, [value]) }));
    sorted.sort((a, b) => {
      charge(vm);
      if (compare('<', a.key, b.key, vm)) return reverse ? 1 : -1;
      if (compare('>', a.key, b.key, vm)) return reverse ? -1 : 1;
      return 0;
    });
    for (let i = 0; i < sorted.length; i++) target[i] = sorted[i].value;
    return null;
  }, ['key', 'reverse']);
  return null;
}
function stringMethod(target, name) {
  if (name === 'lower' || name === 'upper') return method(name, 0, 0, () => name === 'lower' ? target.toLowerCase() : target.toUpperCase());
  if (['strip', 'lstrip', 'rstrip'].includes(name)) return method(name, 0, 1, ([chars = null]) => {
    const points = Array.from(target), allowed = chars === null ? null : new Set(Array.from(stringArg(chars)));
    const matches = c => allowed ? allowed.has(c) : /\s/u.test(c);
    let start = 0, stop = points.length;
    if (name !== 'rstrip') while (start < stop && matches(points[start])) start++;
    if (name !== 'lstrip') while (stop > start && matches(points[stop - 1])) stop--;
    return points.slice(start, stop).join('');
  });
  if (name === 'split') return method(name, 0, 2, ([separator = null, maximum = -1n], _k, vm) => {
    const max = integer(maximum);
    if (separator === null) {
      const trimmed = target.trimStart();
      if (!trimmed) return [];
      if (max === 0n) return [trimmed];
      const result = [], matcher = /\S+/gu;
      let match;
      while ((match = matcher.exec(trimmed))) {
        charge(vm);
        if (max >= 0n && BigInt(result.length) === max) { result.push(trimmed.slice(match.index)); break; }
        result.push(match[0]);
      }
      return result;
    }
    stringArg(separator);
    if (!separator) throw new KynException('ValueError', 'empty separator');
    const result = []; let offset = 0, position;
    while ((max < 0n || BigInt(result.length) < max) && (position = target.indexOf(separator, offset)) !== -1) {
      charge(vm); result.push(target.slice(offset, position)); offset = position + separator.length;
    }
    result.push(target.slice(offset)); return result;
  });
  if (name === 'join') return method(name, 1, 1, ([sequence], _k, vm) => {
    const parts = []; for (const item of iterate(sequence, vm)) parts.push(stringArg(item));
    boundedSize(BigInt(parts.reduce((n, x) => n + x.length, 0) + Math.max(0, parts.length - 1) * target.length), vm);
    return parts.join(target);
  });
  if (name === 'replace') return method(name, 2, 3, ([old, replacement, maximum = -1n], _k, vm) => {
    stringArg(old); stringArg(replacement);
    const max = integer(maximum); let count = 0n;
    if (old === '') {
      let result = '';
      for (const char of Array.from(target)) { charge(vm); if (max < 0n || count < max) { result += replacement; count++; } result += char; }
      if (max < 0n || count < max) result += replacement;
      return result;
    }
    let offset = 0, position, result = '';
    while ((max < 0n || count < max) && (position = target.indexOf(old, offset)) !== -1) {
      charge(vm); result += target.slice(offset, position) + replacement; offset = position + old.length; count++;
    }
    return result + target.slice(offset);
  });
  if (['startswith', 'endswith', 'find', 'rfind', 'index', 'rindex', 'count'].includes(name)) return method(name, 1, 3,
    ([needle, start = 0n, stop = null], _k, vm) => {
      const size = BigInt(Array.from(target).length), rawStart = integer(start);
      const [first] = sliceBounds(size, start, stop, 1n);
      const text = getSlice(target, start, stop, 1n, vm);
      const candidates = needle instanceof KynTuple ? needle.items : [needle];
      if (name === 'startswith' || name === 'endswith') return rawStart <= size && candidates.some(item => name === 'startswith' ? text.startsWith(stringArg(item)) : text.endsWith(stringArg(item)));
      stringArg(needle);
      if (name === 'count') {
        if (!needle) return rawStart > size ? 0n : BigInt(Array.from(text).length + 1);
        let offset = 0, count = 0n, position;
        while ((position = text.indexOf(needle, offset)) >= 0) { charge(vm); count++; offset = position + needle.length; }
        return count;
      }
      const position = rawStart > size ? -1 : name.startsWith('r') ? text.lastIndexOf(needle) : text.indexOf(needle);
      if (position < 0) {
        if (name.endsWith('index')) throw new KynException('ValueError', 'substring not found');
        return -1n;
      }
      return first + BigInt(Array.from(text.slice(0, position)).length);
    });
  if (['isalpha', 'isdigit', 'isalnum', 'isspace'].includes(name)) return method(name, 0, 0, () => {
    const patterns = { isalpha: /^\p{L}+$/u, isdigit: /^\p{Nd}+$/u, isalnum: /^[\p{L}\p{N}]+$/u, isspace: /^\s+$/u };
    return patterns[name].test(target);
  });
  if (name === 'capitalize') return method(name, 0, 0, () => { const chars = Array.from(target.toLowerCase()); return chars.length ? chars[0].toUpperCase() + chars.slice(1).join('') : ''; });
  return null;
}
function updateDict(target, source, vm) {
  if (source instanceof Map) for (const [key, value] of source) dictSet(target, key, value, vm);
  else for (const pair of iterate(source, vm)) {
    const items = [...iterate(pair, vm)];
    if (items.length !== 2) throw new KynException('ValueError', 'dictionary update requires pairs');
    dictSet(target, items[0], items[1], vm);
  }
}
function dictMethod(target, name) {
  if (name === 'get' || name === 'setdefault') return method(name, 1, 2, ([key, fallback = null], _k, vm) => {
    const found = findKey(target, key, vm);
    if (found.found) return target.get(found.key);
    if (name === 'setdefault') dictSet(target, key, fallback, vm);
    return fallback;
  });
  if (name === 'keys' || name === 'values' || name === 'items') return method(name, 0, 0, (_a, _k, vm) => {
    charge(vm, target.size);
    return name === 'keys' ? [...target.keys()] : name === 'values' ? [...target.values()] : [...target].map(pair => new KynTuple(pair));
  });
  if (name === 'pop') return method(name, 1, 2, (args, _k, vm) => {
    const found = findKey(target, args[0], vm);
    if (!found.found) { if (args.length === 2) return args[1]; throw new KynException('KeyError', repr(args[0], vm)); }
    const result = target.get(found.key); deleteKey(target, found.key); return result;
  });
  if (name === 'popitem') return method(name, 0, 0, (_a, _k, vm) => {
    if (!target.size) throw new KynException('KeyError', 'popitem(): dictionary is empty');
    charge(vm, target.size); const pair = [...target].at(-1); deleteKey(target, pair[0]); return new KynTuple(pair);
  });
  if (name === 'update') return method(name, 0, 1, ([source = new Map()], kwargs, vm) => {
    updateDict(target, source, vm);
    for (const [key, value] of kwargs) dictSet(target, key, value, vm);
    return null;
  }, null);
  if (name === 'clear') return method(name, 0, 0, () => { clearKeys(target); return null; });
  if (name === 'copy') return method(name, 0, 0, (_a, _k, vm) => { charge(vm, target.size); return new Map(target); });
  return null;
}
function setMethod(target, name) {
  if (name === 'append') name = 'add';
  if (name === 'extend') name = 'update';
  if (name === 'add') return method(name, 1, 1, ([value], _k, vm) => setAdd(target, value, vm));
  if (name === 'update') return method(name, 1, Infinity, (args, _k, vm) => { for (const value of args) for (const item of iterate(value, vm)) setAdd(target, item, vm); return null; });
  if (name === 'discard' || name === 'remove') return method(name, 1, 1, ([value], _k, vm) => {
    const found = findKey(target, value, vm);
    if (found.found) deleteKey(target, found.key);
    else if (name === 'remove') throw new KynException('KeyError', repr(value, vm));
    return null;
  });
  if (name === 'pop') return method(name, 0, 0, () => {
    if (!target.size) throw new KynException('KeyError', 'pop from an empty set');
    const value = target.values().next().value; deleteKey(target, value); return value;
  });
  if (name === 'clear') return method(name, 0, 0, () => { clearKeys(target); return null; });
  if (name === 'copy') return method(name, 0, 0, (_a, _k, vm) => { charge(vm, target.size); return new Set(target); });
  if (['union', 'intersection', 'difference', 'symmetric_difference', 'issubset', 'issuperset', 'isdisjoint'].includes(name)) return method(name, 1, 1, ([value], _k, vm) => {
    const other = new Set(); for (const item of iterate(value, vm)) setAdd(other, item, vm);
    if (name === 'issubset') return compare('<=', target, other, vm);
    if (name === 'issuperset') return compare('>=', target, other, vm);
    if (name === 'isdisjoint') return ![...target].some(item => findKey(other, item, vm).found);
    return binary(({ union: '|', intersection: '&', difference: '-', symmetric_difference: '^' })[name], target, other, vm);
  });
  return null;
}
export function getAttr(target, name, vm = currentVM) {
  charge(vm);
  if (typeof name !== 'string') throw new KynException('TypeError', 'attribute name must be a string');
  if (target instanceof KynGenerator && target.attributes.has(name)) return target.attributes.get(name);
  if (target instanceof KynHostRef) {
    if (vm && vm.hostId && target.hostId !== vm.hostId) {
      throw new KynException('PermissionError', `E_HOST_CAPABILITY: HostRef belongs to '${target.hostId}', cannot inspect from '${vm.hostId}'.`);
    }
    if (name === 'host_id') return target.hostId;
    if (name === 'handle_id') return target.handleId;
    if (name === 'type_tag') return target.typeTag;
    if (name === 'expires_at') return BigInt(target.expiresAtMs);
  } else if (target instanceof KynSealedBox) {
    if (name === 'key_id') return target.keyId;
    if (name === 'ciphertext') return target.ciphertext;
  } else if (target instanceof KynSuper) {
    if (name === '__thisclass__') return target.startClass;
    if (name === '__self__') return target.instanceOrClass;
    if (name === '__self_class__') return target.owner;
    const found = lookupAttribute(target.owner, name, target.owner.mro.indexOf(target.startClass) + 1);
    if (found.found) return descriptorGet(found.value,
      target.instanceOrClass instanceof KynClass ? null : target.instanceOrClass, target.owner, vm);
  } else if (target instanceof KynInstance) {
    if (name === '__class__') return target.cls;
    const found = lookupAttribute(target.cls, name);
    try {
      if (found.found && isDataDescriptor(found.value) && lookupAttribute(found.value.cls, '__get__').found) {
        return descriptorGet(found.value, target, target.cls, vm);
      }
      if (target.attributes.has(name)) return target.attributes.get(name);
      if (found.found) return descriptorGet(found.value, target, target.cls, vm);
    } catch (error) {
      if (!(error instanceof KynException) || !new KynExceptionType('AttributeError').matches(error)) throw error;
      const fallback = special(target, '__getattr__', vm);
      if (fallback !== null) return descriptorCall(fallback, [name], vm);
      throw error;
    }
    const fallback = special(target, '__getattr__', vm);
    if (fallback !== null) return descriptorCall(fallback, [name], vm);
  } else if (target instanceof KynClass) {
    if (name === '__name__') return target.name;
    if (name === '__bases__') return new KynTuple(target.bases);
    if (name === '__mro__') return new KynTuple(target.mro);
    const found = lookupAttribute(target, name);
    if (found.found) return descriptorGet(found.value, null, target, vm);
  } else if (target instanceof KynExceptionType) {
    if (name === '__name__') return target.name;
    if (target.attributes.has(name)) return target.attributes.get(name);
  } else if (target instanceof KynException) {
    if (name === 'type') return target.type;
    if (name === 'message') return target.message;
    if (name === 'args') return target.args;
    if (name === '__cause__') return target.cause;
  } else if (target instanceof NativeFunction || target instanceof KynFunction || target instanceof KynBoundMethod) {
    if (name === '__name__') return target.name;
  } else if (target instanceof KynRange || target instanceof KynSlice) {
    if (['start', 'stop', 'step'].includes(name)) return target[name];
  } else if (target instanceof Map && modules.has(target)) {
    if (target.has(name)) return target.get(name);
  } else {
    const canonical = aliases.get(name) || name;
    const result = Array.isArray(target) ? listMethod(target, canonical)
      : target instanceof KynTuple && ['count', 'index'].includes(canonical) ? listMethod(target.items, canonical)
      : typeof target === 'string' ? stringMethod(target, canonical)
      : target instanceof Map ? dictMethod(target, canonical)
      : target instanceof Set ? setMethod(target, canonical) : null;
    if (result) {
      if (result instanceof NativeFunction) {
        result._boundReceiver = target;
        result._boundMethodName = canonical;
      }
      return result;
    }
  }
  throw new KynException('AttributeError', `'${typeName(target)}' object has no attribute '${name}'`);
}
export function setAttr(target, name, value, vm = currentVM) {
  charge(vm);
  if (typeof name !== 'string') throw new KynException('TypeError', 'attribute name must be a string');
  if (target instanceof KynInstance) {
    const override = special(target, '__setattr__', vm);
    if (override !== null) { descriptorCall(override, [name, value], vm); return null; }
    const found = lookupAttribute(target.cls, name);
    if (found.found && isDataDescriptor(found.value)) {
      const setter = special(found.value, '__set__', vm);
      if (setter === null) throw new KynException('AttributeError', `attribute '${name}' has no __set__`);
      descriptorCall(setter, [target, value], vm);
      return null;
    }
    target.attributes.set(name, value);
    return null;
  }
  // Without metaclasses, class assignment replaces rather than invokes descriptors.
  if (target instanceof KynClass || target instanceof KynExceptionType) {
    target.attributes.set(name, value); return null;
  }
  if (target instanceof Map && modules.has(target)) {
    const environment = modules.get(target);
    if (environment) environment.set(name, value);
    else target.set(name, value);
    return null;
  }
  throw new KynException('AttributeError', `cannot set attribute '${name}' on '${typeName(target)}'`);
}
export function deleteAttr(target, name, vm = currentVM) {
  charge(vm);
  if (typeof name !== 'string') throw new KynException('TypeError', 'attribute name must be a string');
  if (target instanceof KynInstance) {
    const override = special(target, '__delattr__', vm);
    if (override !== null) { descriptorCall(override, [name], vm); return null; }
    const found = lookupAttribute(target.cls, name);
    if (found.found && isDataDescriptor(found.value)) {
      const deleter = special(found.value, '__delete__', vm);
      if (deleter === null) throw new KynException('AttributeError', `attribute '${name}' has no __delete__`);
      descriptorCall(deleter, [target], vm);
      return null;
    }
    if (target.attributes.delete(name)) return null;
  } else if (target instanceof KynClass || target instanceof KynExceptionType) {
    if (target.attributes.delete(name)) return null;
  } else if (target instanceof Map && modules.has(target) && target.has(name)) {
    const environment = modules.get(target);
    if (environment) return environment.delete(name);
    target.delete(name);
    return null;
  }
  throw new KynException('AttributeError', `cannot delete attribute '${name}' on '${typeName(target)}'`);
}


export class KynGenerator extends KynIterator {
  constructor(vm, fn, env) {
    super(null, vm);
    this._vm = vm;
    this._fn = fn;
    this._chunk = fn.code;
    this._env = env;
    this._pc = 0;
    this._stack = [];
    this._done = false;
    this._started = false;
    this._sentValue = null;
    this._savedFrames = null;
    this._initBindings();
  }
  _initBindings() {
    const vm = this._vm;
    this.vm = vm;
    this.advance = () => vm._stepGenerator(this, null);
    this.attributes = new Map([
      ['send', new NativeFunction('generator.send', (args) => {
        const res = this.send(args.length ? args[0] : null);
        if (res.done) throw new KynException('StopIteration', res.value === undefined ? 'generator exhausted' : String(res.value));
        return res.value;
      })],
      ['close', new NativeFunction('generator.close', () => {
        this.close();
        return null;
      })],
      ['throw', new NativeFunction('generator.throw', (args) => {
        if (!args.length) throw new KynException('TypeError', 'generator.throw() takes at least 1 argument');
        const res = this.throw(args[0]);
        if (res.done) throw new KynException('StopIteration', 'generator exhausted');
        return res.value;
      })],
    ]);
  }
  send(value = null) {
    return this._vm._stepGenerator(this, value);
  }
  close() {
    this._done = true;
    this._stack.length = 0;
  }
  throw(exc) {
    const err = exc instanceof KynException ? exc
      : exc instanceof KynExceptionType ? this._vm.call(exc, [])
      : new KynException('RuntimeError', strValue(exc, this._vm));
    return this._vm._stepGenerator(this, null, err);
  }
}

export class KynCoroutine {
  constructor(vm, fn, env) {
    this._vm = vm;
    this._fn = fn;
    this._env = env;
    this._done = false;
    this._result = null;
  }
  runSync(vm = this._vm) {
    if (this._done) return this._result;
    this._done = true;
    this._result = vm._runFunctionBody(this._fn, this._env);
    return this._result;
  }
}
