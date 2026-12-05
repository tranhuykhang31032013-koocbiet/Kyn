import test from 'node:test';
import assert from 'node:assert/strict';
import { serializeArtifact, deserializeArtifact, validateChunk } from '../artifact.mjs';
import { KynError } from '../diagnostics.mjs';
import { BYTECODE_VERSION, OPCODES } from '../protocol.mjs';
import { compile } from '../compiler.mjs';
import { optimizeBytecode } from '../optimizer.mjs';
import { createRuntime } from '../index.mjs';
import { VirtualMachine } from '../vm.mjs';
import { NativeFunction } from '../values.mjs';

const instruction = (op, arg = null) => ({ op, arg });
const chunk = (...instructions) => ({ version: BYTECODE_VERSION, name: '<module>', filename: 'demo.kyn', instructions });
const body = (...instructions) => chunk(...instructions, instruction('HALT'));
const expression = (...instructions) => chunk(...instructions, instruction('RETURN'));
const constant = (value = 1n) => expression(instruction('CONST', value));
const parameter = (name, kind = 'positional', hasDefault = false) => ({ name, kind, hasDefault });
const code = () => body(instruction('CONST', 2n ** 100n), instruction('STORE', 'x'));
const seeded = item => body(...Array.from({ length: 20 }, () => instruction('CONST', null)), item);
const invalid = callback => assert.throws(callback, error => error instanceof KynError && error.code === 'E_BYTECODE');
const roundtrip = value => deserializeArtifact(serializeArtifact(value));
const wireJSON = value => JSON.stringify(value, (_key, item) => typeof item === 'bigint' ? { $kynInteger: item.toString() } : item);

function descriptors() {
  return [
    instruction('GET_ATTR', { name: 'giá_trị', optional: true }),
    instruction('SET_ATTR', { name: '__proto__' }),
    instruction('GET_ITEM', { optional: false }),
    instruction('CALL', [{ kind: 'positional' }, { kind: 'star' }, { kind: 'keyword', name: 'x' }, { kind: 'kwstar' }]),
    instruction('MAKE_FUNCTION', { name: 'f', params: [parameter('a', 'posonly'), parameter('b', 'positional', true), parameter('rest', 'vararg'), parameter('k', 'keyword'), parameter('extras', 'kwarg')], code: constant() }),
    instruction('BUILD_CLASS', { name: 'Lớp', code: body(), baseCount: 1 }),
    instruction('TRY', { body: body(), handlers: [{ type: constant(), name: 'error', body: body() }, { type: null, name: null, body: body() }], elseCode: body(), finallyCode: body() }),
    instruction('WITH', { items: [{ context: constant(), target: ['x', ['y', 'z']] }, { context: constant(), target: null }], body: body() }),
    instruction('IMPORT', { module: 'gói.mô_đun', names: null, alias: 'm' }),
    instruction('IMPORT', { module: '', level: 2, names: [{ name: 'giá_trị', alias: 'v' }], alias: null }),
    instruction('COMPREHENSION', { kind: 'dict', element: constant(), key: constant(), clauses: [{ target: ['x', ['y']], iter: constant(), filters: [constant()] }] }),
    instruction('FORMAT', [{ text: 'giá trị=' }, { code: constant(), conversion: 'r', spec: '04d' }]),
    instruction('DEFER', constant()),
    instruction('ASSERT', { hasMessage: true }),
  ];
}

test('portable bytecode preserves scalar values, arbitrary precision integers and source digest', () => {
  const serialized = serializeArtifact(code(), 'x = 2 ** 100');
  const metadata = JSON.parse(serialized);
  assert.match(metadata.sourceHash, /^[a-f0-9]{64}$/u);
  assert.equal(metadata.version, BYTECODE_VERSION);
  assert.equal(deserializeArtifact(serialized).instructions[0].arg, 2n ** 100n);
  for (const value of [null, true, false, '', '😀\u0000', 0n, -9n, 2n ** 4096n, 0, 1.25, Number.MIN_VALUE, Number.MAX_VALUE, NaN, Infinity, -Infinity, -0]) {
    const result = roundtrip(constant(value)).instructions[0].arg;
    assert.ok(Object.is(result, value), `lost scalar ${String(value)}`);
    if (typeof value === 'number' && (!Number.isFinite(value) || Object.is(value, -0))) {
      assert.deepEqual(Object.keys(JSON.parse(serializeArtifact(constant(value))).chunk.instructions[0].arg), ['$kynFloat']);
    }
  }
});

test('artifact rejects forged numeric tags, incompatible headers, raw special floats and invalid JSON', () => {
  const original = JSON.parse(serializeArtifact(code()));
  const badTags = [
    { $kynInteger: '1;process.exit()' }, { $kynInteger: 1 }, { $kynInteger: '' },
    { $kynInteger: '01' }, { $kynInteger: '+1' }, { $kynInteger: '-0' }, { $kynInteger: '1.0' },
    { $kynInteger: '1e3' }, { $kynInteger: ' 1' }, { $kynInteger: '1', extra: true },
    { $kynInteger: '1'.repeat(1_000_001) },
    { $kynFloat: 'nan' }, { $kynFloat: 'inf' }, { $kynFloat: '0' }, { $kynFloat: '1.2' },
    { $kynFloat: '-0.0' }, { $kynFloat: 0 }, { $kynFloat: null }, { $kynFloat: ' NaN' },
    { $kynFloat: 'NaN', extra: true }, { $kynFloat: 'NaN', $kynInteger: '0' },
  ];
  for (const tag of badTags) {
    const data = structuredClone(original);
    data.chunk.instructions[0].arg = tag;
    invalid(() => deserializeArtifact(JSON.stringify(data)));
    invalid(() => validateChunk(constant(tag)));
  }
  const numericWire = serializeArtifact(constant(123.5));
  for (const raw of ['1e999', '-1e999', '-0']) invalid(() => deserializeArtifact(numericWire.replace('123.5', raw)));
  for (const [field, value] of [['magic', 'OTHER'], ['version', BYTECODE_VERSION + 1], ['engine', '0.0.0'], ['sourceHash', 'x']]) {
    invalid(() => deserializeArtifact(JSON.stringify({ ...original, [field]: value })));
  }
  for (const input of ['{', 'null', '[]', '{}', 42, undefined, ' '.repeat(64 * 1024 * 1024 + 1)]) invalid(() => deserializeArtifact(input));
  invalid(() => serializeArtifact(code(), {}));
});

test('all compiler and handcrafted VM descriptor variants validate without mutation', () => {
  for (const item of descriptors()) {
    const input = seeded(item), before = structuredClone(input);
    assert.equal(validateChunk(input), input);
    assert.deepEqual(roundtrip(input), before);
    assert.deepEqual(input, before);
  }
  // vm.test.mjs deliberately places *rest after a keyword-only parameter.
  const legacy = instruction('MAKE_FUNCTION', { name: 'f', params: [parameter('a'), parameter('b', 'keyword', true), parameter('rest', 'vararg'), parameter('extras', 'kwarg')], code: constant() });
  validateChunk(seeded(legacy));
  for (const item of [
    instruction('GET_ATTR', 'x'), instruction('GET_ATTR', { name: 'x' }), instruction('SET_ATTR', 'x'),
    instruction('GET_ITEM'), instruction('ASSERT', false), instruction('ASSERT', true),
    instruction('TRY', { body: body(), handlers: [], finallyCode: body() }),
    instruction('TRY', { body: body() }),
    instruction('COMPREHENSION', { kind: 'list', element: constant(), clauses: [{ target: 'x', iter: constant() }] }),
    instruction('FORMAT', [{ code: constant() }]),
    instruction('MAKE_FUNCTION', { name: '<lambda>', params: [{ name: 'x', kind: 'positional' }], code: body() }),
  ]) validateChunk(seeded(item));
  const metadata = code();
  metadata.scope = { locals: ['x', 'biến'], globals: ['g'], nonlocals: ['n'], definingClass: false };
  metadata.locals = ['x']; metadata.globals = []; metadata.nonlocals = []; metadata.definingClass = true;
  assert.deepEqual(roundtrip(metadata), metadata);
  const nullPrototype = Object.assign(Object.create(null), code());
  assert.equal(validateChunk(nullPrototype), nullPrototype);
});

test('verifier rejects malformed scalar, name, operator, count and basic operands even when unreachable', () => {
  const bad = [
    instruction('EXEC'), instruction('CONST', {}), instruction('CONST', []), { op: 'CONST', arg: undefined },
    instruction('LOAD', ''), instruction('STORE', 1), instruction('DELETE', 'a.b'),
    instruction('DECLARE_CONST', '\u0000forged'), instruction('STORE_GLOBAL', null), instruction('STORE_NONLOCAL', '1x'),
    instruction('GET_ATTR', {}), instruction('GET_ATTR', { name: 'x', optional: 1 }),
    instruction('GET_ATTR', { name: 'x', unknown: true }), instruction('SET_ATTR', { name: 2 }),
    instruction('GET_ITEM', true), instruction('GET_ITEM', { optional: 'yes' }),
    instruction('BINARY', '??'), instruction('BINARY', 'exec'), instruction('UNARY', '*'), instruction('COMPARE', '==='),
    instruction('ASSERT', {}), instruction('ASSERT', { hasMessage: 1 }), instruction('RAISE', -1), instruction('RAISE', 3),
    instruction('POP', 1), instruction('HALT', {}), instruction('RETURN', 'x'),
  ];
  for (const op of ['BUILD_LIST', 'BUILD_TUPLE', 'BUILD_SET', 'BUILD_DICT', 'UNPACK']) {
    for (const arg of [-1, -0, 1.5, NaN, Infinity, 1_000_001, '1', 1n]) bad.push(instruction(op, arg));
  }
  for (const op of ['JUMP', 'JUMP_IF_FALSE', 'JUMP_IF_TRUE', 'JUMP_IF_NOT_NULL', 'FOR_NEXT']) {
    for (const arg of [-1, -0, 900, 1.5, NaN, '1']) bad.push(instruction(op, arg));
  }
  for (const item of bad) invalid(() => validateChunk(body(instruction('HALT'), item)));
  invalid(() => validateChunk({ ...code(), version: BYTECODE_VERSION + 1 }));
  for (const value of [null, [], {}, { ...code(), filename: 4 }, { ...code(), instructions: {} }]) invalid(() => validateChunk(value));
  for (const item of [null, 'HALT', {}, { op: 'HALT', extra: true }, { op: 'HALT', span: { line: '1' } }]) invalid(() => validateChunk(chunk(item)));
});

test('CALL and MAKE_FUNCTION reject corrupt argument shapes, default flags and parameter order', () => {
  for (const args of [null, {}, [null], [{}], [{ kind: 'unknown' }], [{ kind: 'keyword' }],
    [{ kind: 'keyword', name: 1 }], [{ kind: 'positional', name: 'x' }],
    [{ kind: 'keyword', name: 'x' }, { kind: 'keyword', name: 'x' }],
    [{ kind: 'keyword', name: 'x' }, { kind: 'positional' }],
    [{ kind: 'kwstar' }, { kind: 'star' }], [{ kind: 'kwstar' }, { kind: 'positional' }]]) {
    invalid(() => validateChunk(seeded(instruction('CALL', args))));
  }
  const malformed = [
    null, {}, [null], [{}], [parameter('a'), parameter('a')], [parameter('a', 'unknown')],
    [{ ...parameter('a'), hasDefault: 1 }], [{ ...parameter('a'), defaultValue: constant() }],
    [parameter('a', 'positional', true), parameter('b')],
    [parameter('a', 'posonly', true), parameter('b')],
    [parameter('a'), parameter('b', 'posonly')],
    [parameter('a', 'keyword'), parameter('b')],
    [parameter('rest', 'vararg'), parameter('a', 'posonly')],
    [parameter('rest', 'vararg', true)], [parameter('kw', 'kwarg', true)],
    [parameter('r1', 'vararg'), parameter('r2', 'vararg')],
    [parameter('kw', 'kwarg'), parameter('k', 'keyword')],
  ];
  for (const params of malformed) invalid(() => validateChunk(seeded(instruction('MAKE_FUNCTION', { name: 'f', params, code: constant() }))));
  for (const arg of [null, {}, { name: 1, params: [], code: constant() }, { name: '', params: [], code: constant() }, { name: 'f', params: [] }]) {
    invalid(() => validateChunk(seeded(instruction('MAKE_FUNCTION', arg))));
  }
  invalid(() => validateChunk(body(instruction('MAKE_FUNCTION', { name: 'f', params: [parameter('x', 'positional', true)], code: constant() }))));
});

test('structured descriptors reject corrupt classes, handlers, contexts, imports, comprehensions, formats and defers', () => {
  const bad = [
    instruction('BUILD_CLASS', { name: 'C', code: body(), baseCount: -1 }),
    instruction('BUILD_CLASS', { name: 1, code: body(), baseCount: 0 }),
    instruction('BUILD_CLASS', { name: 'C', baseCount: 0 }),
    instruction('TRY', {}), instruction('TRY', { body: body(), handlers: {} }),
    instruction('TRY', { body: body(), handlers: [null] }),
    instruction('TRY', { body: body(), handlers: [{ body: body() }] }),
    instruction('TRY', { body: body(), handlers: [{ type: false, body: body() }] }),
    instruction('TRY', { body: body(), handlers: [{ type: null, name: 1, body: body() }] }),
    instruction('TRY', { body: body(), handlers: [{ type: null, body: body() }, { type: constant(), body: body() }] }),
    instruction('TRY', { body: body(), elseCode: false }), instruction('TRY', { body: body(), finallyCode: [] }),
    instruction('WITH', { items: [], body: body() }), instruction('WITH', { items: [null], body: body() }),
    instruction('WITH', { items: [{ context: constant(), target: ['x', [1]] }], body: body() }),
    instruction('WITH', { items: [{ context: {}, target: 'x' }], body: body() }),
    instruction('WITH', { items: [{ context: constant() }] }),
    instruction('COMPREHENSION', { kind: 'generator', element: constant(), clauses: [] }),
    instruction('COMPREHENSION', { kind: 'dict', element: constant(), clauses: [{ target: 'x', iter: constant() }] }),
    instruction('COMPREHENSION', { kind: 'list', element: constant(), key: constant(), clauses: [{ target: 'x', iter: constant() }] }),
    instruction('COMPREHENSION', { kind: 'list', element: constant(), clauses: [] }),
    instruction('COMPREHENSION', { kind: 'list', element: constant(), clauses: [{ target: {}, iter: constant() }] }),
    instruction('COMPREHENSION', { kind: 'list', element: constant(), clauses: [{ target: 'x', iter: constant(), filters: {} }] }),
    instruction('FORMAT', {}), instruction('FORMAT', [null]), instruction('FORMAT', [{ text: 1 }]),
    instruction('FORMAT', [{ text: 'x', code: constant() }]), instruction('FORMAT', [{ code: constant(), conversion: 'a' }]),
    instruction('FORMAT', [{ code: constant(), spec: 1 }]), instruction('FORMAT', [{ spec: '' }]),
    instruction('DEFER', {}), instruction('DEFER', { code: constant() }),
  ];
  for (const item of bad) invalid(() => validateChunk(seeded(item)));
  const importCases = [
    null, {}, { module: 'm' }, { module: 1, names: null },
    ...['', '../x', 'a..b', '.a', 'a.', 'a/b', 'a\\b', 'x\u0000y', '1x', 'a-b'].map(module => ({ module, names: null })),
    { module: 'm', level: -1, names: [] }, { module: 'm', level: null, names: null },
    { module: 'm', level: 1, names: null }, { module: 'm', names: {} }, { module: 'm', names: [] },
    { module: 'm', names: [null] }, { module: 'm', names: [{ name: 'x', alias: 1 }] },
    { module: 'm', names: [{ name: '*' }, { name: 'x' }] }, { module: 'm', names: [{ name: '*', alias: 'x' }] },
    { module: 'm', names: [{ name: 'x' }], alias: 'm' },
  ];
  for (const arg of importCases) invalid(() => validateChunk(seeded(instruction('IMPORT', arg))));
  for (const patch of [{ scope: [] }, { scope: { locals: 'x' } }, { scope: { globals: [1] } }, { nonlocals: [null] }, { definingClass: 1 }, { scope: { definingClass: null } }]) {
    invalid(() => validateChunk({ ...code(), ...patch }));
  }
});

test('every nested chunk is checked independently, including dead descriptors and nested stack failures', () => {
  function corruptNested(value, replace) {
    const result = [];
    const visit = (current, path = []) => {
      if (!current || typeof current !== 'object') return;
      if (Object.hasOwn(current, 'instructions')) {
        const copy = structuredClone(value);
        let parent = copy;
        for (const key of path.slice(0, -1)) parent = parent[key];
        parent[path.at(-1)] = replace();
        result.push(copy);
        return;
      }
      for (const key of Object.keys(current)) visit(current[key], [...path, key]);
    };
    visit(value);
    return result;
  }
  for (const item of descriptors()) {
    for (const replacement of [() => body(instruction('EXEC')), () => body(instruction('POP')), () => ({ ...body(), version: BYTECODE_VERSION + 1 })]) {
      for (const bad of corruptNested(item, replacement)) {
        invalid(() => validateChunk(body(instruction('HALT'), bad)));
        const wire = JSON.parse(serializeArtifact(code()));
        wire.chunk = body(instruction('HALT'), bad);
        invalid(() => deserializeArtifact(wireJSON(wire)));
      }
    }
  }
  // An outer value cannot satisfy a nested chunk's initial stack requirement.
  invalid(() => validateChunk(body(instruction('CONST', 1n), instruction('DEFER', expression(instruction('RETURN'))))));
});

test('worklist rejects reachable underflow, inconsistent joins and stack-growing loops', () => {
  const operators = ['POP', 'DUP', 'ROT2', 'RETURN', 'ITER', 'GET_ITEM', 'GET_SLICE', 'SET_ITEM'];
  const required = [
    ...operators.map(op => instruction(op)), instruction('BINARY', '+'), instruction('UNARY', '-'),
    instruction('COMPARE', '=='), instruction('STORE', 'x'), instruction('DECLARE_CONST', 'x'),
    instruction('STORE_GLOBAL', 'x'), instruction('STORE_NONLOCAL', 'x'), instruction('GET_ATTR', 'x'),
    instruction('SET_ATTR', 'x'), instruction('BUILD_LIST', 1), instruction('BUILD_TUPLE', 1),
    instruction('BUILD_SET', 1), instruction('BUILD_DICT', 1), instruction('UNPACK', 0),
    instruction('CALL', []), instruction('BUILD_CLASS', { name: 'C', code: body(), baseCount: 1 }),
    instruction('ASSERT', false), instruction('ASSERT', { hasMessage: true }), instruction('RAISE', 1), instruction('RAISE', 2),
  ];
  for (const item of required) invalid(() => validateChunk(body(item)));
  for (const op of ['JUMP_IF_FALSE', 'JUMP_IF_TRUE', 'JUMP_IF_NOT_NULL', 'FOR_NEXT']) invalid(() => validateChunk(body(instruction(op, 1))));
  const badPaths = [
    body(instruction('CONST', true), instruction('JUMP_IF_FALSE', 4), instruction('CONST', 1n), instruction('JUMP', 5), instruction('JUMP', 5), instruction('POP')),
    chunk(instruction('CONST', true), instruction('JUMP_IF_FALSE', 4), instruction('CONST', 1n), instruction('JUMP', 4)),
    body(instruction('CONST', 1n), instruction('JUMP', 0)),
    body(instruction('CONST', 1n), instruction('DUP'), instruction('JUMP', 1)),
    body(instruction('CONST', 1n), instruction('UNPACK', 2), instruction('JUMP', 1)),
    body(...Array.from({ length: 3 }, () => [instruction('CONST', null), instruction('UNPACK', 1_000_000)]).flat()),
    body(instruction('CONST', 1n), instruction('JUMP_IF_FALSE', 3), instruction('POP')),
    body(instruction('CONST', 1n), instruction('ITER'), instruction('FOR_NEXT', 4), instruction('POP'), instruction('POP')),
  ];
  for (const input of badPaths) invalid(() => validateChunk(input));
  // Balanced loops, residual HALT stacks, terminal RAISE/RETURN, and end PC are allowed.
  for (const input of [
    chunk(), chunk(instruction('JUMP', 1)), body(instruction('JUMP', 0)),
    body(instruction('CONST', 1n), instruction('CONST', 2n)),
    body(instruction('CONST', 1n), instruction('RETURN'), instruction('POP')),
    body(instruction('RAISE', 0), instruction('POP')),
    body(instruction('HALT'), instruction('POP')),
    chunk(instruction('CONST', true), instruction('JUMP_IF_FALSE', 4), instruction('CONST', 1n), instruction('POP')),
    body(instruction('BUILD_LIST', 0), instruction('ITER'), instruction('FOR_NEXT', 5), instruction('STORE', 'x'), instruction('JUMP', 2)),
  ]) validateChunk(input);
  for (const op of ['JUMP_IF_FALSE', 'JUMP_IF_TRUE', 'JUMP_IF_NOT_NULL']) {
    validateChunk(body(instruction('CONST', null), instruction(op, 4), instruction('CONST', 1n), instruction('JUMP', 5), instruction('CONST', 2n), instruction('POP')));
  }
});

test('integrated mutation opcodes have exact stack effects and restrict inplace operators', () => {
  const extensions = [
    ['INPLACE', '+', 2, 1], ['SET_SLICE', null, 5, 0], ['DELETE_ATTR', 'x', 1, 0],
    ['DELETE_ITEM', null, 2, 0], ['DELETE_SLICE', null, 4, 0],
    ['DELETE_GLOBAL', 'x', 0, 0], ['DELETE_NONLOCAL', 'x', 0, 0],
  ];
  for (const [op, arg, consumed, produced] of extensions) {
    const input = body(...Array.from({ length: consumed }, () => instruction('CONST', null)), instruction(op, arg), ...Array.from({ length: produced }, () => instruction('POP')));
    if (!OPCODES.includes(op)) { invalid(() => validateChunk(input)); continue; }
    validateChunk(input);
    if (consumed) invalid(() => validateChunk(body(...Array.from({ length: consumed - 1 }, () => instruction('CONST', null)), instruction(op, arg))));
    invalid(() => validateChunk(body(...input.instructions.slice(0, -1), instruction('POP'))));
  }
  for (const arg of ['+', '-', '*', '/', '//', '%', '**', '@', '&', '|', '^', '<<', '>>']) {
    validateChunk(seeded(instruction('BINARY', arg)));
    if (OPCODES.includes('INPLACE')) validateChunk(seeded(instruction('INPLACE', arg)));
  }
  for (const arg of ['and', 'or', '|>', '..', '..=']) validateChunk(seeded(instruction('BINARY', arg)));
  for (const arg of ['+', '-', '~', 'not']) validateChunk(seeded(instruction('UNARY', arg)));
  for (const arg of ['==', '!=', '<', '<=', '>', '>=', 'in', 'not in', 'is', 'is not']) validateChunk(seeded(instruction('COMPARE', arg)));
  for (const arg of ['and', 'or', '??', '|>', '..', '..=']) invalid(() => validateChunk(seeded(instruction('INPLACE', arg))));
  for (const op of ['DELETE_ATTR', 'DELETE_GLOBAL', 'DELETE_NONLOCAL']) {
    for (const arg of [null, '', 1, { name: 'x' }]) invalid(() => validateChunk(seeded(instruction(op, arg))));
  }
  for (const op of ['SET_SLICE', 'DELETE_ITEM', 'DELETE_SLICE']) invalid(() => validateChunk(seeded(instruction(op, { optional: true }))));
});

test('validation remains bounded and rejects hostile trusted API objects predictably', () => {
  const cycle = code(); cycle.instructions[0].arg = cycle;
  invalid(() => validateChunk(cycle));
  const arrayCycle = []; arrayCycle.push(arrayCycle);
  invalid(() => validateChunk(seeded(instruction('WITH', { items: [{ context: constant(), target: arrayCycle }], body: body() }))));
  let deep = 'x';
  for (let i = 0; i < 140; i++) deep = [deep];
  invalid(() => validateChunk(seeded(instruction('WITH', { items: [{ context: constant(), target: deep }], body: body() }))));
  const wire = JSON.parse(serializeArtifact(code()));
  wire.chunk = seeded(instruction('WITH', { items: [{ context: constant(), target: deep }], body: body() }));
  invalid(() => deserializeArtifact(wireJSON(wire)));
  const shared = body(instruction('HALT'));
  const wide = { ...chunk(), instructions: Array.from({ length: 250_000 }, () => instruction('DEFER', shared)) };
  invalid(() => validateChunk(wide));
  const sparse = code(); sparse.instructions = new Array(1_000_000);
  invalid(() => validateChunk(sparse));
  const sharedValid = body(instruction('DEFER', shared), instruction('DEFER', shared));
  validateChunk(sharedValid);
  let effects = 0;
  const accessor = code();
  Object.defineProperty(accessor.instructions[0], 'arg', { enumerable: true, get() { effects++; throw new Error('getter'); } });
  const inherited = Object.assign(Object.create({ instructions: [] }), { version: BYTECODE_VERSION, name: 'x', filename: 'x' });
  const toJSON = code(); toJSON.toJSON = () => { effects++; return {}; };
  const proxy = new Proxy(code(), { get() { effects++; throw new Error('proxy'); } });
  const symbol = code(); symbol[Symbol('hidden')] = true;
  const hidden = code(); Object.defineProperty(hidden, 'hidden', { value: true });
  const malformed = [accessor, inherited, toJSON, proxy, symbol, hidden, constant(() => 1), constant(Symbol('x')), constant(new Map())];
  for (const input of malformed) { invalid(() => validateChunk(input)); invalid(() => serializeArtifact(input)); }
  assert.equal(effects, 0);
});

test('preexecution verification prevents earlier native calls, imports and defers on later corruption', () => {
  const events = [];
  const vm = new VirtualMachine({
    builtins: { effect: new NativeFunction('effect', () => { events.push('call'); return null; }) },
    moduleLoader: () => { events.push('import'); return new Map(); },
  });
  for (const bad of [instruction('POP'), instruction('IMPORT', { module: '../bad', names: null }), instruction('DEFER', body(instruction('POP')))]) {
    const input = body(instruction('LOAD', 'effect'), instruction('CALL', []), instruction('POP'), instruction('IMPORT', { module: 'safe', names: null }), bad);
    invalid(() => vm.run(validateChunk(input)));
  }
  const runtime = createRuntime({ builtins: { effect: new NativeFunction('effect', () => { events.push('runtime'); return null; }) } });
  invalid(() => runtime.runBytecode(body(instruction('LOAD', 'effect'), instruction('CALL', []), instruction('POP'), instruction('POP'))));
  assert.deepEqual(events, []);
});

test('compiler and optimizer golden paths survive strict nested validation and artifact roundtrips', () => {
  const source = `from math import sqrt as root
import math as maths
events = []
def identity(f):
    return f
class Context:
    def __enter__(self):
        return 7
    def __exit__(self, kind, error, trace):
        return False
@identity
def calc(a, /, b=2, *rest, flag=True, **extras):
    defer events.append("deferred")
    total = a + b
    try:
        for i in range(4):
            if i == 1:
                continue
            total += i
        with Context() as value:
            total += value
        assert flag, "flag"
    except ValueError as error:
        total = 0
    else:
        total += 1
    finally:
        events.append("finally")
    return total
v = calc(3, 4, 9, flag=True, extra=2)
rows = [(1, 2), (3, 4)]
items = [x + y for (x, y) in rows if x > 0]
mapping = {x: y for (x, y) in rows}
unique = {x for (x, y) in rows}
print(f"result={v:04d}", items, mapping, unique, events, root(9))
`;
  const execute = input => {
    let output = '';
    const env = createRuntime({ stdout: text => { output += text; } }).runBytecode(input);
    return { output, value: env.get('v'), items: env.get('items'), events: env.get('events') };
  };
  const original = compile(source, 'golden.kyn');
  const serialized = serializeArtifact(original, source);
  const optimized = optimizeBytecode(original).code;
  const expected = execute(original);
  assert.equal(expected.value, 20n);
  assert.deepEqual(expected.items, [3n, 7n]);
  assert.deepEqual(expected.events, ['finally', 'deferred']);
  assert.match(expected.output, /^result=0020 /u);
  for (const input of [roundtrip(original), optimized, roundtrip(optimized)]) assert.deepEqual(execute(input), expected);
  assert.equal(serializeArtifact(original, source), serialized);
  for (const example of [
    'x = (2 + 3) * 4\nprint(x)',
    'x = 1 if True else 2\ny = None ?? 3\nz = x and y or 9\nprint(z)',
    'x = 0\nfor i in range(4):\n    if i == 2:\n        break\n    x += i\nelse:\n    x = 99\nprint(x)',
    'def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        x += 2\n        return x\n    return inner()\nprint(outer())',
    'x = 1\ndef f():\n    global x\n    x += 2\n    return x\nprint(f())',
    'f = lambda x=2 + 3: x * 4\nprint(f())',
    'class Box:\n    def __matmul__(self, x): return x + 2\nb = Box()\nprint(b @ 3)',
    'class Box: pass\na = [0, 1, 2, 3]\nalias = a\na += [4]\na[1:3] = [8, 9]\ndel a[::2]\nb = Box()\nb.x = 3\ndel b.x\nd = {"x": 1}\ndel d["x"]\nprint(alias, d)',
    'x = 1\ndef f():\n    global x\n    del x\nf()\nprint("deleted")',
    'def outer():\n    x = 1\n    def inner():\n        nonlocal x\n        del x\n    inner()\n    return 2\nprint(outer())',
    'assert True, "ok"\nif False:\n    raise ValueError("bad") from None',
  ]) {
    const compiled = compile(example);
    let before = '', after = '';
    createRuntime({ stdout: text => { before += text; } }).runBytecode(roundtrip(compiled));
    createRuntime({ stdout: text => { after += text; } }).runBytecode(roundtrip(optimizeBytecode(compiled).code));
    assert.equal(after, before);
  }
});
