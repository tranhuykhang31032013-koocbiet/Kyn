import test from 'node:test';
import assert from 'node:assert/strict';
import { VirtualMachine } from '../vm.mjs';
import { compile } from '../compiler.mjs';
import { createBuiltins } from '../stdlib.mjs';
import { KynError } from '../diagnostics.mjs';
import { BYTECODE_VERSION } from '../protocol.mjs';
import {
  Environment, NativeFunction, KynFunction, KynClass, KynInstance,
  KynTuple, KynRange, KynException, KynExceptionType, truthy, repr,
  strValue, binary, unary, compare, iterate, getItem, setItem, getSlice,
  getAttr, setAttr, dictSet, setAdd, markModule,
} from '../values.mjs';

const instruction = (op, arg = null) => ({ op, arg, span: { filename: 'vm-test.kyn', line: 1, column: 1 } });
const chunk = (instructions, name = '<test>') => ({ version: BYTECODE_VERSION, name, filename: 'vm-test.kyn', instructions });
const expr = (...instructions) => chunk([...instructions, instruction('RETURN')], '<expression>');
const constant = value => expr(instruction('CONST', value));
const body = (...instructions) => chunk([...instructions, instruction('HALT')], '<body>');
const parameter = (name, kind = 'positional', hasDefault = false) => ({ name, kind, hasDefault });
const langError = (type, callback) => assert.throws(callback, error => error instanceof KynException && error.type === type);

function logExpression(name, value) {
  return expr(instruction('LOAD', name), instruction('CONST', value), instruction('CALL', [{ kind: 'positional' }]));
}

test('unbounded integers, exact numeric equality, signed division/modulo and shifts', () => {
  const vm = new VirtualMachine();
  const huge = 9007199254740993123456789n;
  assert.equal(vm.execute(expr(instruction('CONST', huge), instruction('CONST', 5n), instruction('BINARY', '+'))), huge + 5n);
  assert.equal(binary('**', 2n, 100n), 1267650600228229401496703205376n);
  assert.equal(binary('<<', 1n, 80n), 1208925819614629174706176n);
  assert.equal(binary('>>', -1n, 100000000000000n), -1n);
  for (const [a, b, quotient, remainder] of [[-7n, 3n, -3n, 2n], [7n, -3n, -3n, -2n], [-7n, -3n, 2n, -1n]]) {
    assert.equal(binary('//', a, b), quotient);
    assert.equal(binary('%', a, b), remainder);
    assert.equal(a, quotient * b + remainder);
  }
  assert.equal(binary('//', 1, 0.1), 9);
  assert.equal(binary('%', -7, 3), 2);
  assert.equal(binary('//', -7, 3), -3);
  assert.ok(Object.is(binary('%', -7, 0.5), 0), 'negative dividend with positive divisor yields +0.0');
  assert.ok(Object.is(binary('%', -7, -0.5), -0), 'negative dividend with negative divisor yields -0.0');
  assert.equal(binary('<<', 0n, 100000000000000n), 0n, 'shifting zero must not reserve a huge buffer');
  assert.equal(binary('/', 10n ** 400n, 10n ** 400n), 1);
  assert.equal(compare('==', 1n, 1), true);
  assert.equal(compare('==', true, 1n), true);
  assert.equal(compare('==', 9007199254740993n, 9007199254740992), false);
  assert.equal(compare('>', 9007199254740993n, 9007199254740992), true);
  assert.equal(compare('<=', NaN, 1n), false);
  assert.equal(unary('~', 0n), -1n);
  langError('ValueError', () => binary('<<', 1n, -1n));
  langError('ZeroDivisionError', () => binary('//', 1n, 0n));
});

test('Python truthiness, sequence equality, representation, and shallow aliases', () => {
  for (const value of [null, false, 0n, 0, -0, '', [], new KynTuple(), new Map(), new Set(), new KynRange(0n)]) assert.equal(truthy(value), false);
  for (const value of [NaN, 1n, '0', [false], new KynTuple([null]), new Map([['x', null]])]) assert.equal(truthy(value), true);
  assert.equal(binary('and', [], 9n).length, 0);
  assert.equal(binary('or', [], 9n), 9n);
  assert.equal(compare('==', [1n, [2n]], [1, [2]]), true);
  assert.equal(compare('==', [1n], new KynTuple([1n])), false);
  const mutable = [];
  const repeated = binary('*', [mutable], 3n);
  repeated[0].push(7n);
  assert.equal(repeated[2], mutable);
  assert.equal(repr(new KynTuple([1n])), '(1,)');
  assert.equal(strValue(null), 'None');
  assert.equal(repr(1), '1.0');
  mutable.push(mutable);
  assert.equal(repr(mutable), '[7, [...]]');
});

test('Environment isolates prototypes, protects constants, and resolves globals/nonlocals', () => {
  const root = new Environment(null, new Map([['__proto__', 2n], ['x', 1n]]));
  assert.equal(root.get('__proto__'), 2n);
  assert.equal(root.has('constructor'), false);
  const outer = new Environment(root, { x: 3n });
  const inner = new Environment(outer);
  inner.setNonlocal('x', 5n);
  assert.equal(outer.get('x'), 5n);
  inner.setGlobal('g', 7n);
  assert.equal(root.get('g'), 7n);
  root.setConst('pi', 3);
  langError('TypeError', () => inner.setGlobal('pi', 4));
  langError('TypeError', () => root.delete('pi'));
  langError('NameError', () => inner.setNonlocal('missing', 1n));
  assert.deepEqual([...root.entries()].map(([name]) => name), ['__proto__', 'x', 'g', 'pi']);
});

test('Unicode indexing, clipped slices, reverse steps, range slicing, and errors', () => {
  const text = 'a😀b𐐀';
  assert.equal(getItem(text, 1n), '😀');
  assert.equal(getItem(text, -1n), '𐐀');
  assert.equal(getSlice(text, null, null, -1n), '𐐀b😀a');
  assert.equal(getSlice(text, -100n, 100n, 2n), 'ab');
  assert.equal(getSlice(text, null, -1n, -1n), '');
  assert.deepEqual(getSlice([0n, 1n, 2n, 3n], 100n, -100n, -2n), [3n, 1n]);
  const range = new KynRange(0n, 100000000000000000000n, 2n);
  assert.equal(getItem(range, -1n), 99999999999999999998n);
  const sliced = getSlice(range, 1n, 4n, 2n);
  assert.deepEqual([...iterate(sliced)], [2n, 6n]);
  assert.deepEqual([...iterate(binary('..=', 3n, 1n))], [3n, 2n, 1n]);
  langError('IndexError', () => getItem(text, 4n));
  langError('TypeError', () => getItem(text, 1));
  langError('ValueError', () => getSlice(text, null, null, 0n));
  langError('ValueError', () => new KynRange(0n, 1n, 0n));
});

test('dict/set structural keys and explicit attribute allowlists deny host prototypes', () => {
  const dict = new Map();
  dictSet(dict, new KynTuple([1n, 'a']), 3n);
  assert.equal(getItem(dict, new KynTuple([1, 'a'])), 3n);
  setItem(dict, true, 'first');
  setItem(dict, 1n, 'second');
  assert.equal(dict.size, 2);
  assert.equal(getItem(dict, 1), 'second');
  setItem(dict, '__proto__', 'safe');
  assert.equal(getItem(dict, '__proto__'), 'safe');
  for (const name of ['__proto__', 'constructor', 'prototype', 'get', 'size']) {
    if (name === 'get') assert.ok(getAttr(dict, name) instanceof NativeFunction);
    else langError('AttributeError', () => getAttr(dict, name));
  }
  langError('AttributeError', () => getAttr([], 'constructor'));
  langError('AttributeError', () => getAttr('text', 'toString'));
  langError('AttributeError', () => getAttr({}, 'constructor'));
  langError('TypeError', () => getItem([], '__proto__'));
  langError('TypeError', () => dictSet(dict, [], 1n));
  const set = new Set();
  setAdd(set, new KynTuple([1n]));
  setAdd(set, new KynTuple([1]));
  assert.equal(set.size, 1);
  const module = markModule(new Map([['exported', 5n]]));
  assert.equal(getAttr(module, 'exported'), 5n);
  langError('AttributeError', () => getAttr(module, 'constructor'));
});

test('essential bilingual list, string, dictionary and set methods', () => {
  const vm = new VirtualMachine();
  const list = [1n];
  assert.equal(vm.call(getAttr(list, 'thêm'), [2n]), null);
  vm.call(getAttr(list, 'mở_rộng'), [new KynTuple([3n, 4n])]);
  assert.equal(vm.call(getAttr(list, 'lấy_ra')), 4n);
  assert.deepEqual(list, [1n, 2n, 3n]);
  assert.equal(vm.call(getAttr('a😀bc', 'find'), ['b']), 2n);
  assert.deepEqual(vm.call(getAttr(' a  b c ', 'tách'), [null, 1n]), ['a', 'b c ']);
  assert.equal(vm.call(getAttr('-', 'nối'), [['a', '😀']]), 'a-😀');
  assert.equal(vm.call(getAttr('abc', 'replace'), ['', '_', 2n]), '_a_bc');
  const dict = new Map();
  vm.call(getAttr(dict, 'update'), [], new Map([['__proto__', 4n]]));
  assert.equal(vm.call(getAttr(dict, 'lấy'), ['__proto__']), 4n);
  const set = new Set();
  vm.call(getAttr(set, 'thêm'), [1n]);
  vm.call(getAttr(set, 'mở_rộng'), [[1, 2n]]);
  assert.equal(set.size, 2);
});

test('stack instructions, indexed assignment, unpack, slices, and optional access', () => {
  const vm = new VirtualMachine();
  const env = vm.run(body(
    instruction('CONST', 10n), instruction('CONST', 20n), instruction('BUILD_LIST', 2), instruction('STORE', 'list'),
    instruction('LOAD', 'list'), instruction('CONST', 0n), instruction('CONST', 99n), instruction('SET_ITEM'),
    instruction('LOAD', 'list'), instruction('UNPACK', 2), instruction('STORE', 'a'), instruction('STORE', 'b'),
    instruction('CONST', 5n), instruction('DUP'), instruction('CONST', 6n), instruction('ROT2'), instruction('BUILD_TUPLE', 3), instruction('STORE', 'tuple'),
    instruction('CONST', 'a😀b'), instruction('CONST', null), instruction('CONST', null), instruction('CONST', -1n), instruction('GET_SLICE'), instruction('STORE', 'reversed'),
    instruction('CONST', null), instruction('GET_ATTR', { name: 'missing', optional: true }), instruction('STORE', 'optional'),
    instruction('CONST', null), instruction('CONST', 0n), instruction('GET_ITEM', { optional: true }), instruction('POP'),
    instruction('LOAD', 'list'), instruction('CONST', 99n), instruction('GET_ITEM', { optional: true }), instruction('STORE', 'missing'),
    instruction('CONST', 'discard'), instruction('STORE', 'discard'), instruction('DELETE', 'discard'),
  ));
  assert.equal(env.get('a'), 99n);
  assert.equal(env.get('b'), 20n);
  assert.deepEqual(env.get('tuple').items, [5n, 6n, 5n]);
  assert.equal(env.get('reversed'), 'b😀a');
  assert.equal(env.get('optional'), null);
  assert.equal(env.get('missing'), null);
  assert.equal(env.has('discard'), false);
});

test('MAKE_FUNCTION defaults, keyword-only/variadic binding, calls and mutable defaults', () => {
  const vm = new VirtualMachine();
  const functionCode = expr(instruction('LOAD', 'a'), instruction('LOAD', 'b'), instruction('LOAD', 'rest'), instruction('LOAD', 'extras'), instruction('BUILD_TUPLE', 4));
  const env = vm.run(body(
    instruction('CONST', 2n),
    instruction('MAKE_FUNCTION', { name: 'f', params: [parameter('a'), parameter('b', 'keyword', true), parameter('rest', 'vararg'), parameter('extras', 'kwarg')], code: functionCode }),
    instruction('STORE', 'f'), instruction('LOAD', 'f'), instruction('CONST', 5n), instruction('CONST', 6n), instruction('CONST', 7n),
    instruction('CALL', [{ kind: 'positional' }, { kind: 'positional' }, { kind: 'keyword', name: 'x' }]), instruction('STORE', 'result'),
  ));
  const result = env.get('result').items;
  assert.equal(result[0], 5n);
  assert.equal(result[1], 2n);
  assert.deepEqual(result[2].items, [6n]);
  assert.equal(result[3].get('x'), 7n);
  langError('TypeError', () => vm.call(env.get('f'), [], new Map()));
  langError('TypeError', () => vm.call(env.get('f'), [1n], new Map([['a', 2n]])));
  const mutable = [];
  const fn = new KynFunction('default', [parameter('x', 'positional', true)], expr(instruction('LOAD', 'x')), env, new Map([['x', mutable]]));
  vm.call(fn, []).push(1n);
  assert.equal(vm.call(fn, []), mutable);
  const expanded = vm.execute(expr(instruction('LOAD', 'f'), instruction('CONST', 3n), instruction('CONST', 4n), instruction('BUILD_TUPLE', 2), instruction('CONST', 'b'), instruction('CONST', 9n), instruction('BUILD_DICT', 1), instruction('CALL', [{ kind: 'star' }, { kind: 'kwstar' }])), env);
  assert.deepEqual(expanded.items.slice(0, 2), [3n, 9n]);
});

test('object construction, explicit fields, bound functions, and callable instances', () => {
  const vm = new VirtualMachine();
  const closure = new Environment(vm.builtins);
  const init = new KynFunction('__init__', [parameter('self'), parameter('x')], body(instruction('LOAD', 'self'), instruction('LOAD', 'x'), instruction('SET_ATTR', 'x')), closure);
  const invoke = new KynFunction('__call__', [parameter('self'), parameter('y')], expr(instruction('LOAD', 'self'), instruction('GET_ATTR', { name: 'x' }), instruction('LOAD', 'y'), instruction('BINARY', '+')), closure);
  const cls = new KynClass('Adder', new Map([['__init__', init], ['__call__', invoke]]));
  const instance = vm.call(cls, [4n]);
  assert.ok(instance instanceof KynInstance);
  assert.equal(vm.call(instance, [5n]), 9n);
  setAttr(instance, '__proto__', 8n);
  assert.equal(getAttr(instance, '__proto__'), 8n);
  langError('AttributeError', () => getAttr(instance, 'constructor'));
  langError('TypeError', () => vm.call(() => 2n));
  const built = vm.execute(expr(instruction('BUILD_CLASS', { name: 'Empty', code: body(), baseCount: 0 })));
  assert.ok(vm.call(built) instanceof KynInstance);
});

test('return crosses structured try/finally, defer runs LIFO with final bindings', () => {
  const events = [];
  const vm = new VirtualMachine({ builtins: { log: new NativeFunction('log', ([value]) => { events.push(value); return null; }) } });
  const deferredVariable = expr(instruction('LOAD', 'log'), instruction('LOAD', 'x'), instruction('CALL', [{ kind: 'positional' }]));
  const fn = new KynFunction('f', [], body(
    instruction('CONST', 'early'), instruction('STORE', 'x'), instruction('DEFER', logExpression('log', 'last')),
    instruction('DEFER', deferredVariable), instruction('CONST', 'late'), instruction('STORE', 'x'),
    instruction('TRY', { body: body(instruction('CONST', 42n), instruction('RETURN')), handlers: [], elseCode: logExpression('log', 'wrong'), finallyCode: body(instruction('LOAD', 'log'), instruction('CONST', 'finally'), instruction('CALL', [{ kind: 'positional' }]), instruction('POP')) }),
  ), new Environment(vm.builtins));
  assert.equal(vm.call(fn), 42n);
  assert.deepEqual(events, ['finally', 'late', 'last']);
  const override = new KynFunction('override', [], body(instruction('TRY', { body: body(instruction('CONST', 1n), instruction('RETURN')), handlers: [], finallyCode: body(instruction('CONST', 2n), instruction('RETURN')) })), new Environment(vm.builtins));
  assert.equal(vm.call(override), 2n);
});

test('typed exceptions, bare raise, exception cleanup, else/finally and defer on failure', () => {
  const events = [];
  const vm = new VirtualMachine({ builtins: { log: new NativeFunction('log', ([value]) => { events.push(value); return null; }) } });
  const failing = body(instruction('CONST', 1n), instruction('CONST', 0n), instruction('BINARY', '/'));
  const env = vm.run(body(instruction('TRY', {
    body: failing, handlers: [{ type: expr(instruction('LOAD', 'ArithmeticError')), name: 'error', body: body(instruction('LOAD', 'error'), instruction('GET_ATTR', { name: 'type' }), instruction('STORE', 'caught')) }],
    elseCode: body(instruction('CONST', 'wrong'), instruction('STORE', 'caught')), finallyCode: body(instruction('CONST', true), instruction('STORE', 'finalized')),
  })));
  assert.equal(env.get('caught'), 'ZeroDivisionError');
  assert.equal(env.get('finalized'), true);
  assert.equal(env.has('error'), false);
  const fn = new KynFunction('failure', [], body(instruction('DEFER', logExpression('log', 'deferred')), instruction('TRY', { body: failing, handlers: [{ type: null, name: null, body: body(instruction('RAISE', 0)) }], finallyCode: null })), new Environment(vm.builtins));
  langError('ZeroDivisionError', () => vm.call(fn));
  assert.deepEqual(events, ['deferred']);
  const custom = new KynExceptionType('CustomError', new KynExceptionType('ValueError'));
  assert.equal(new KynExceptionType('Exception').matches(vm.call(custom, ['bad'])), true);
  assert.throws(() => vm.run(failing), error => error instanceof KynError && error.code === 'ZeroDivisionError' && error.frames.length > 0 && error.span.filename === 'vm-test.kyn');
});

test('WITH enters/exits LIFO, preserves return, and suppresses language exceptions', () => {
  const events = [];
  const vm = new VirtualMachine();
  const makeContext = label => {
    const cls = new KynClass('Context', new Map([
      ['__enter__', new NativeFunction('__enter__', () => { events.push('enter ' + label); return label; })],
      ['__exit__', new NativeFunction('__exit__', (args) => { events.push('exit ' + label + ':' + (args[2]?.type || 'None')); return true; })],
    ]));
    return vm.call(cls);
  };
  const env = new Environment(vm.builtins, { a: makeContext('a'), b: makeContext('b') });
  const withCode = body(instruction('WITH', { items: [{ context: expr(instruction('LOAD', 'a')), target: 'entered' }, { context: expr(instruction('LOAD', 'b')), target: null }], body: body(instruction('CONST', false), instruction('ASSERT', { hasMessage: false })) }));
  vm.run(withCode, env);
  assert.equal(env.get('entered'), 'a');
  assert.deepEqual(events, ['enter a', 'enter b', 'exit b:AssertionError', 'exit a:None']);
  const fn = new KynFunction('withReturn', [], body(instruction('WITH', { items: [{ context: expr(instruction('LOAD', 'a')), target: null }], body: body(instruction('CONST', 8n), instruction('RETURN')) })), env);
  assert.equal(vm.call(fn), 8n);
});

test('iteration, isolated comprehensions, imports and formatted code chunks', () => {
  const loaded = [];
  const vm = new VirtualMachine({ moduleLoader: (name, machine, filename) => { loaded.push([name, machine === vm, filename]); return new Map([['answer', 42n]]); } });
  const env = vm.run(body(instruction('IMPORT', { module: 'safe', names: null, alias: 'm' }), instruction('LOAD', 'm'), instruction('GET_ATTR', { name: 'answer' }), instruction('STORE', 'answer')));
  assert.equal(env.get('answer'), 42n);
  assert.deepEqual(loaded, [['safe', true, 'vm-test.kyn']]);
  env.set('source', new KynRange(5n));
  const result = vm.execute(expr(instruction('COMPREHENSION', { kind: 'list', element: expr(instruction('LOAD', 'x'), instruction('CONST', 2n), instruction('BINARY', '*')), key: null,
    clauses: [{ target: 'x', iter: expr(instruction('LOAD', 'source')), filters: [expr(instruction('LOAD', 'x'), instruction('CONST', 2n), instruction('COMPARE', '>'))] }] })), env);
  assert.deepEqual(result, [6n, 8n]);
  assert.equal(env.has('x'), false);
  assert.equal(vm.execute(expr(instruction('FORMAT', [{ text: 'value=' }, { code: constant(42n), conversion: null, spec: '04d' }, { text: ', ' }, { code: constant('😀'), conversion: 'r', spec: '' }]))), "value=0042, '😀'");
  const loop = body(instruction('CONST', 1n), instruction('CONST', 2n), instruction('BUILD_LIST', 2), instruction('ITER'), instruction('FOR_NEXT', 8), instruction('STORE', 'n'), instruction('JUMP', 4), instruction('HALT'));
  assert.equal(vm.run(loop).get('n'), 2n);
});

test('version/opcode/stack validation, step budgets, recursion and host stack translation', () => {
  assert.throws(() => new VirtualMachine().execute({ ...body(), version: BYTECODE_VERSION + 1 }), error => error instanceof KynError && error.code === 'E_BYTECODE_VERSION');
  assert.throws(() => new VirtualMachine().execute(body(instruction('HALT'), instruction('EVIL'))), error => error instanceof KynError && error.code === 'E_BYTECODE_OPCODE');
  assert.throws(() => new VirtualMachine().execute(body(instruction('POP'))), error => error instanceof KynError && error.code === 'E_BYTECODE_STACK');
  assert.throws(() => new VirtualMachine({ maxSteps: 10 }).run(body(instruction('JUMP', 0))), error => error instanceof KynError && error.code === 'E_STEP_LIMIT');
  const vm = new VirtualMachine({ maxFrames: 20 });
  const env = new Environment(vm.builtins);
  const recursive = new KynFunction('recursive', [], expr(instruction('LOAD', 'recursive'), instruction('CALL', [])), env);
  env.set('recursive', recursive);
  assert.throws(() => vm.call(recursive), error => error instanceof KynError && error.code === 'E_RECURSION_LIMIT' && error.frames.some(frame => frame.name === 'recursive'));
  const nativeRecursive = new NativeFunction('nativeRecursive', (_a, _k, machine) => machine.call(nativeRecursive));
  assert.throws(() => vm.call(nativeRecursive), error => error instanceof KynError && error.code === 'E_RECURSION_LIMIT');
  const iterativeVM = new VirtualMachine({ maxSteps: 12 });
  const collect = new NativeFunction('collect', ([value]) => [...iterate(value)]);
  assert.throws(() => iterativeVM.call(collect, [new KynRange(1000n)]), error => error instanceof KynError && error.code === 'E_STEP_LIMIT');
  assert.equal(vm.call(new NativeFunction('recover', () => 7n)), 7n);
});

test('local unbound names, early global/nonlocal loads, and explicit read-only scope metadata', () => {
  const vm = new VirtualMachine();
  const global = new Environment(vm.builtins, { x: 1n });
  const outer = new Environment(global, { x: 2n });
  const code = expr(instruction('LOAD', 'x'), instruction('STORE', 'before'), instruction('CONST', 3n), instruction('STORE_GLOBAL', 'x'), instruction('LOAD', 'before'));
  assert.equal(vm.call(new KynFunction('global', [], code, outer)), 1n);
  assert.equal(global.get('x'), 3n);
  const nonlocal = expr(instruction('LOAD', 'x'), instruction('STORE', 'before'), instruction('CONST', 4n), instruction('STORE_NONLOCAL', 'x'), instruction('LOAD', 'before'));
  assert.equal(vm.call(new KynFunction('nonlocal', [], nonlocal, outer)), 2n);
  assert.equal(outer.get('x'), 4n);
  const unbound = body(instruction('LOAD', 'x'), instruction('POP'), instruction('CONST', 5n), instruction('STORE', 'x'));
  langError('UnboundLocalError', () => vm.call(new KynFunction('unbound', [], unbound, outer)));
  const readOnly = expr(instruction('LOAD', 'x'));
  readOnly.scope = { globals: ['x'] };
  assert.equal(vm.call(new KynFunction('readOnly', [], readOnly, outer)), 3n);
});

test('native helper context supports user __str__/__bool__ without explicit VM arguments', () => {
  const vm = new VirtualMachine();
  const cls = new KynClass('Value', new Map([
    ['__str__', new NativeFunction('__str__', () => 'custom')],
    ['__bool__', new NativeFunction('__bool__', () => false)],
  ]));
  const instance = vm.call(cls);
  assert.equal(vm.call(new NativeFunction('text', ([value]) => strValue(value)), [instance]), 'custom');
  assert.equal(vm.call(new NativeFunction('bool', ([value]) => truthy(value)), [instance]), false);
  const bad = new KynClass('BadBool', new Map([['__bool__', new NativeFunction('__bool__', () => 1n)]]));
  langError('TypeError', () => vm.call(new NativeFunction('bool', ([value]) => truthy(value)), [vm.call(bad)]));
});

test('loop signal variables cross TRY/HALT while finally always executes', () => {
  const vm = new VirtualMachine();
  const loop = body(
    instruction('CONST', 0n), instruction('STORE', 'signal'),
    instruction('CONST', 1n), instruction('CONST', 2n), instruction('BUILD_LIST', 2), instruction('ITER'),
    instruction('FOR_NEXT', 19), instruction('STORE', 'item'),
    instruction('TRY', {
      body: body(instruction('CONST', 1n), instruction('STORE', 'signal')),
      handlers: [], elseCode: body(instruction('LOAD', 'signal'), instruction('JUMP_IF_FALSE', 3), instruction('HALT'), instruction('CONST', 'wrong'), instruction('STORE', 'elseRan')),
      finallyCode: body(instruction('LOAD', 'item'), instruction('STORE', 'finalizedItem')),
    }),
    instruction('LOAD', 'signal'), instruction('CONST', 1n), instruction('COMPARE', '=='), instruction('JUMP_IF_FALSE', 15),
    instruction('POP'), instruction('JUMP', 19), instruction('JUMP', 6),
    instruction('CONST', true), instruction('STORE', 'elseRan'), instruction('HALT'), instruction('DELETE', 'signal'),
  );
  const env = vm.run(loop);
  assert.equal(env.get('item'), 1n);
  assert.equal(env.get('finalizedItem'), 1n);
  assert.equal(env.has('elseRan'), false);
  assert.equal(env.has('signal'), false);
});

test('RAISE chaining, assertion messages, typed handler validation and failing defers', () => {
  const vm = new VirtualMachine();
  const code = body(instruction('LOAD', 'ValueError'), instruction('CONST', 'bad'), instruction('CALL', [{ kind: 'positional' }]),
    instruction('LOAD', 'TypeError'), instruction('RAISE', 2));
  assert.throws(() => vm.run(code), error => error instanceof KynError && error.exception.cause.type === 'TypeError');
  assert.throws(() => vm.run(body(instruction('CONST', false), instruction('CONST', 'message'), instruction('ASSERT', { hasMessage: true }))), error => error instanceof KynError && error.message === 'message');
  const events = [];
  const env = new Environment(vm.builtins, { log: new NativeFunction('log', ([value]) => { events.push(value); return null; }) });
  const badDefer = expr(instruction('CONST', 1n), instruction('CONST', 0n), instruction('BINARY', '/'));
  const fn = new KynFunction('deferFailure', [], body(instruction('DEFER', logExpression('log', 'still runs')), instruction('DEFER', badDefer)), env);
  langError('ZeroDivisionError', () => vm.call(fn));
  assert.deepEqual(events, ['still runs']);
  const handler = body(instruction('TRY', { body: body(instruction('CONST', false), instruction('ASSERT', false)), handlers: [{ type: constant(5n), name: null, body: body() }] }));
  assert.throws(() => vm.run(handler), error => error instanceof KynError && error.code === 'TypeError');
});

test('locals(), dir(), vars(), globals() accurately reflect current scope across fast-path functions, closures, methods, and module', () => {
  const vm = new VirtualMachine({ builtins: createBuiltins({ stdout: () => {} }) });
  const src = [
    'mod_var = 999',
    'def regular(p):',
    '    local_x = p + 1',
    '    return [sorted(list(locals().keys())), sorted(list(vars().keys())), "local_x" in dir(), "mod_var" in dir(), "mod_var" in globals(), "local_x" in globals()]',
    'def outer(a):',
    '    b = a * 2',
    '    def inner(c):',
    '        d = b + c',
    '        return [sorted(list(locals().keys())), sorted(list(vars().keys())), "d" in dir(), "a" in locals()]',
    '    return inner(5)',
    'class Box:',
    '    def method(self, m):',
    '        k = m + 10',
    '        return [sorted(list(locals().keys())), "k" in dir(), "m" in vars()]',
    'res_reg = regular(41)',
    'res_nested = outer(3)',
    'res_method = Box().method(7)',
    'res_mod_has = "mod_var" in locals() and "mod_var" in vars() and "mod_var" in dir()',
  ].join('\n') + '\n';
  const env = vm.run(compile(src, 'scope_builtins.kyn'));
  assert.deepEqual(env.get('res_reg'), [['local_x', 'p'], ['local_x', 'p'], true, false, true, false]);
  assert.deepEqual(env.get('res_nested'), [['c', 'd'], ['c', 'd'], true, false]);
  assert.deepEqual(env.get('res_method'), [['__class__', 'k', 'm', 'self'], true, true]);
  assert.equal(env.get('res_mod_has'), true);
});
