import test from 'node:test';
import assert from 'node:assert/strict';
import { VirtualMachine } from '../vm.mjs';
import { run } from '../index.mjs';
import {
  Environment, NativeFunction, KynClass, KynInstance, KynBoundMethod,
  KynNaN, KynSuper, KynTuple, KynSlice, KynRange, KynIterator,
  KynException, KynExceptionType, floatValue, typeName, integer, truthy,
  repr, strValue, equals, binary, unary, compare, inplace, iterate,
  getItem, setItem, deleteItem, setSlice, getAttr, setAttr,
  deleteAttr, dictSet, setAdd, markModule,
} from '../values.mjs';

const langError = (type, callback) => assert.throws(callback,
  error => error instanceof KynException && error.type === type);
const native = (name, callback) => new NativeFunction(name, callback);
const operations = ['<', '<=', '>', '>='];

function readDescriptor(extra = {}, bases = []) {
  return new KynInstance(new KynClass('Descriptor', {
    __get__: native('__get__', ([self, instance, owner]) => new KynTuple([self, instance, owner])),
    ...extra,
  }, bases));
}

function assertBinding(value, descriptor, instance, owner) {
  assert.ok(value instanceof KynTuple);
  assert.equal(value.items[0], descriptor);
  assert.equal(value.items[1], instance);
  assert.equal(value.items[2], owner);
}

test('big integer division avoids intermediate overflow and rounds exact ties', () => {
  assert.equal(binary('/', 2n ** 1077n, 2n ** 54n - 1n), 8.98846567431158e307);
  assert.equal(binary('/', -(2n ** 1077n), 2n ** 54n - 1n), -8.98846567431158e307);
  assert.equal(binary('/', 10n ** 1000n, 10n ** 1000n), 1);
  assert.equal(binary('/', 2n ** 53n + 1n, 2n ** 53n), 1);
  assert.equal(binary('/', 2n ** 53n + 3n, 2n ** 53n), 1 + 2 * Number.EPSILON);
  const largest = (2n ** 53n - 1n) << 971n;
  const overflowTie = (2n ** 54n - 1n) << 970n;
  assert.equal(binary('/', largest, 1n), Number.MAX_VALUE);
  assert.equal(binary('/', overflowTie - 1n, 1n), Number.MAX_VALUE);
  langError('OverflowError', () => binary('/', overflowTie, 1n));
  langError('OverflowError', () => binary('/', 2n ** 1024n, 1n));
  langError('ZeroDivisionError', () => binary('/', 1n, 0n));
});

test('big integer division handles subnormal rounding and signed zero', () => {
  assert.equal(binary('/', 1n, 2n ** 1074n), Number.MIN_VALUE);
  assert.equal(binary('/', 1n, 2n ** 1075n), 0);
  assert.equal(binary('/', 3n, 2n ** 1075n), 2 * Number.MIN_VALUE);
  assert.equal(binary('/', 5n, 2n ** 1075n), 2 * Number.MIN_VALUE);
  assert.equal(binary('/', 7n, 2n ** 1075n), 4 * Number.MIN_VALUE);
  assert.ok(Object.is(binary('/', -1n, 2n ** 1076n), -0));
  assert.ok(Object.is(binary('/', 0n, -1n), -0));
  for (let a = 1n; a < 80n; a++) for (let b = 1n; b < 40n; b++) {
    assert.equal(binary('/', a, b), Number(a) / Number(b));
  }
});

test('floatValue boxes only NaN and exposes Python float value semantics', () => {
  const n = floatValue(NaN), other = floatValue(NaN);
  assert.ok(n instanceof KynNaN);
  assert.notEqual(n, other);
  assert.ok(Number.isNaN(Number(n)));
  for (const value of [0, -0, 1, 0.5, Infinity, -Infinity]) assert.ok(Object.is(floatValue(value), value));
  assert.equal(typeName(n), 'float');
  assert.equal(truthy(n), true);
  assert.equal(repr(n), 'nan');
  assert.equal(strValue(n), 'nan');
  assert.equal(repr([n]), '[nan]');
  assert.equal(equals(n, n), false);
  assert.equal(compare('!=', n, n), true);
  assert.equal(compare('is', n, n), true);
  assert.equal(compare('is', n, other), false);
  for (const op of operations) {
    assert.equal(compare(op, n, n), false);
    assert.equal(compare(op, 1n, n), false);
    assert.equal(compare(op, n, Infinity), false);
  }
  langError('TypeError', () => integer(n));
  langError('TypeError', () => floatValue(1n));
  langError('TypeError', () => compare('<', n, 'text'));
});

test('binary and unary floating results box NaN, including native special methods', () => {
  const n = floatValue(NaN);
  for (const op of ['+', '-', '*', '/', '//', '%', '**']) {
    assert.ok(binary(op, n, 2n) instanceof KynNaN, op);
    assert.ok(binary(op, 2, n) instanceof KynNaN, op);
  }
  for (const [op, a, b] of [['+', Infinity, -Infinity], ['-', Infinity, Infinity],
    ['*', 0, Infinity], ['/', Infinity, Infinity], ['//', Infinity, 1], ['%', Infinity, 1]]) {
    assert.ok(binary(op, a, b) instanceof KynNaN, op);
  }
  assert.ok(binary('**', -2, n) instanceof KynNaN);
  assert.equal(binary('**', n, 0n), 1);
  assert.equal(binary('**', 1, n), 1);
  assert.equal(unary('+', n), n);
  assert.ok(unary('-', n) instanceof KynNaN);
  assert.ok(unary('+', NaN) instanceof KynNaN);
  assert.ok(unary('-', NaN) instanceof KynNaN);
  assert.equal(unary('not', n), false);
  langError('TypeError', () => binary('&', n, 1n));
  langError('TypeError', () => unary('~', n));
  const vm = new VirtualMachine();
  const value = new KynInstance(new KynClass('NativeNan', {
    __add__: native('__add__', () => NaN),
    __neg__: native('__neg__', () => NaN),
    __iadd__: native('__iadd__', () => NaN),
  }));
  assert.ok(binary('+', value, 1n, vm) instanceof KynNaN);
  assert.ok(unary('-', value, vm) instanceof KynNaN);
  assert.ok(inplace('+', value, 1n, vm) instanceof KynNaN);
});

test('distinct NaN keys remain distinct while key identity and tuple keys work', () => {
  const n = floatValue(NaN), other = floatValue(NaN), missing = floatValue(NaN);
  const dict = new Map(), set = new Set();
  dictSet(dict, n, 'first');
  dictSet(dict, other, 'second');
  dictSet(dict, n, 'updated');
  assert.equal(dict.size, 2);
  assert.equal(getItem(dict, n), 'updated');
  assert.equal(getItem(dict, other), 'second');
  langError('KeyError', () => getItem(dict, missing));
  setAdd(set, n); setAdd(set, other); setAdd(set, n);
  assert.equal(set.size, 2);
  assert.equal(compare('in', n, set), true);
  assert.equal(compare('in', missing, set), false);
  dictSet(dict, new KynTuple([n]), 10n);
  assert.equal(getItem(dict, new KynTuple([n])), 10n);
  langError('KeyError', () => getItem(dict, new KynTuple([other])));
  deleteItem(dict, n);
  assert.equal(compare('in', n, dict), false);
  assert.equal(getItem(dict, other), 'second');
});

test('container equality and ordering use identity without making distinct NaNs equal', () => {
  const n = floatValue(NaN), other = floatValue(NaN);
  for (const wrap of [items => items, items => new KynTuple(items)]) {
    assert.equal(equals(wrap([n]), wrap([n])), true);
    assert.equal(equals(wrap([n]), wrap([other])), false);
    for (const op of operations) assert.equal(compare(op, wrap([n]), wrap([other])), false);
    assert.equal(compare('<=', wrap([n]), wrap([n])), true);
    assert.equal(compare('<', wrap([n, 1n]), wrap([n, 2n])), true);
    assert.equal(compare('<', wrap([n]), wrap([n, 1n])), true);
    assert.equal(compare('<=', wrap([[n]]), wrap([[other]])), false);
  }
  assert.equal(equals(new Map([['x', n]]), new Map([['x', n]])), true);
  assert.equal(equals(new Map([['x', n]]), new Map([['x', other]])), false);
  assert.equal(equals(new Set([n]), new Set([n])), true);
  assert.equal(equals(new Set([n]), new Set([other])), false);
  assert.equal(compare('in', n, [n]), true);
  assert.equal(compare('in', other, [n]), false);
  const vm = new VirtualMachine(), items = [n];
  assert.equal(vm.call(getAttr(items, 'count'), [n]), 1n);
  assert.equal(vm.call(getAttr(items, 'index'), [n]), 0n);
  vm.call(getAttr(items, 'remove'), [n]);
  assert.deepEqual(items, []);
});

test('scalar user equality is not bypassed by identity; containers retain shortcuts', () => {
  const vm = new VirtualMachine();
  let calls = 0;
  const cls = new KynClass('NeverEqual', {
    __eq__: native('__eq__', () => { calls++; return false; }),
    __hash__: native('__hash__', () => 1n),
    __le__: native('__le__', () => false),
  });
  const value = new KynInstance(cls), other = new KynInstance(cls);
  assert.equal(equals(value, value, vm), false);
  assert.equal(compare('!=', value, value, vm), true);
  assert.equal(calls, 2);
  assert.equal(equals([value], [value], vm), true);
  assert.equal(equals(new KynTuple([value]), new KynTuple([value]), vm), true);
  assert.equal(equals(new Map([['x', value]]), new Map([['x', value]]), vm), true);
  assert.equal(compare('in', value, [value], vm), true);
  assert.equal(compare('<=', [value], [value], vm), true);
  assert.equal(calls, 2);
  assert.equal(compare('<=', [value], [other], vm), false);
  const dict = new Map();
  dictSet(dict, value, 3n, vm);
  assert.equal(getItem(dict, value, vm), 3n);
  assert.equal(calls, 3);
});

test('source-level scalar equality and generic descriptors use the existing VM', () => {
  const env = run(`class NeverEqual:
    def __eq__(self, other):
        return False
x = NeverEqual()
scalar = x == x
container = [x] == [x]
class Descriptor:
    def __get__(self, instance, owner):
        if instance is None:
            return owner
        return 42
    def __set__(self, instance, value):
        instance.saved = value
class Owner:
    item = Descriptor()
obj = Owner()
obj.item = 7
read = obj.item
saved = obj.saved
owner = Owner.item
`);
  assert.equal(env.get('scalar'), false);
  assert.equal(env.get('container'), true);
  assert.equal(env.get('read'), 42n);
  assert.equal(env.get('saved'), 7n);
  assert.equal(env.get('owner'), env.get('Owner'));
});

test('inplace list extension and repetition preserve aliases and snapshot direct self-extension', () => {
  const vm = new VirtualMachine(), list = [1n], alias = list;
  assert.equal(inplace('+', list, [2n], vm), alias);
  assert.deepEqual(alias, [1n, 2n]);
  assert.equal(inplace('+', list, new KynRange(3n, 5n), vm), alias);
  assert.deepEqual(alias, [1n, 2n, 3n, 4n]);
  inplace('+', list, list, vm);
  assert.deepEqual(list, [1n, 2n, 3n, 4n, 1n, 2n, 3n, 4n]);
  const child = [], repeated = [child];
  assert.equal(inplace('*', repeated, 3n, vm), repeated);
  assert.equal(repeated[2], child);
  assert.equal(inplace('*', repeated, 0n, vm), repeated);
  assert.deepEqual(repeated, []);
  inplace('*', list, -2n, vm);
  assert.deepEqual(alias, []);
  langError('TypeError', () => inplace('+', list, 1n, vm));
  langError('TypeError', () => inplace('*', list, 1, vm));
});

test('inplace dispatches __iop__ before binary and reflected fallback', () => {
  const vm = new VirtualMachine(), seen = [];
  const value = new KynInstance(new KynClass('Accumulator', {
    __iadd__: native('__iadd__', ([self, rhs]) => { seen.push(rhs); return self; }),
    __add__: native('__add__', () => { throw new Error('binary must not run'); }),
  }));
  assert.equal(inplace('+', value, 7n, vm), value);
  assert.deepEqual(seen, [7n]);
  const replacement = new KynInstance(new KynClass('Replacement', {
    __imul__: native('__imul__', () => 99n),
  }));
  assert.equal(inplace('*', replacement, 2n, vm), 99n);
  const fallback = new KynInstance(new KynClass('Fallback', {
    __add__: native('__add__', () => 'fallback'),
  }));
  const reflected = new KynInstance(new KynClass('Reflected', {
    __radd__: native('__radd__', ([self, lhs]) => lhs),
  }));
  assert.equal(inplace('+', fallback, 2n, vm), 'fallback');
  assert.equal(inplace('+', 3n, reflected, vm), 3n);
  assert.equal(inplace('+', 2n, 3n, vm), 5n);
  const tuple = new KynTuple([1n]);
  const joined = inplace('+', tuple, new KynTuple([2n]), vm);
  assert.notEqual(joined, tuple);
  assert.deepEqual(joined.items, [1n, 2n]);
});

test('inplace supports every existing binary __iop__ name', () => {
  const vm = new VirtualMachine();
  const names = { '+': 'add', '-': 'sub', '*': 'mul', '/': 'truediv', '//': 'floordiv',
    '%': 'mod', '**': 'pow', '<<': 'lshift', '>>': 'rshift', '&': 'and', '|': 'or', '^': 'xor', '@': 'matmul' };
  for (const [op, name] of Object.entries(names)) {
    const value = new KynInstance(new KynClass(name, {
      [`__i${name}__`]: native(name, ([self, rhs]) => new KynTuple([self, rhs])),
    }));
    const result = inplace(op, value, 3n, vm);
    assert.equal(result.items[0], value);
    assert.equal(result.items[1], 3n);
  }
});

test('inplace dict and set operations mutate the original objects, including self operands', () => {
  for (const [op, expected] of [['|', [1n, 2n, 3n]], ['&', [2n]], ['-', [1n]], ['^', [1n, 3n]]]) {
    const set = new Set([1n, 2n]), alias = set;
    assert.equal(inplace(op, set, new Set([2, 3n])), alias);
    assert.deepEqual([...alias], expected);
  }
  const set = new Set([1n]);
  inplace('|', set, set);
  assert.deepEqual([...set], [1n]);
  inplace('^', set, set);
  assert.equal(set.size, 0);
  const dict = new Map([[1n, 'first']]), alias = dict;
  assert.equal(inplace('|', dict, new Map([[true, 'updated'], [2n, 'second']])), alias);
  assert.deepEqual([...alias], [[1n, 'updated'], [2n, 'second']]);
  assert.equal(inplace('|', dict, [new KynTuple([3n, 'third'])]), dict);
  assert.equal(getItem(alias, 3n), 'third');
  assert.equal(inplace('|', dict, dict), dict);
  langError('TypeError', () => inplace('|', set, [2n]));
});

test('dict and set iterators reject insert/delete/clear, but allow value updates and no-op insertions', () => {
  const vm = new VirtualMachine();
  const mutations = [
    dict => dictSet(dict, 'new', 3n),
    dict => deleteItem(dict, 'b'),
    dict => vm.call(getAttr(dict, 'pop'), ['b']),
    dict => vm.call(getAttr(dict, 'popitem')),
    dict => vm.call(getAttr(dict, 'clear')),
    dict => inplace('|', dict, new Map([['new', 3n]])),
    dict => dict.set('new', 3n),
  ];
  for (const mutate of mutations) {
    const dict = new Map([['a', 1n], ['b', 2n]]), iterator = iterate(dict, vm);
    assert.equal(iterator.next().value, 'a');
    mutate(dict);
    langError('RuntimeError', () => iterator.next());
    langError('RuntimeError', () => iterator.next());
  }
  for (const mutate of [set => setAdd(set, 3n),
    set => vm.call(getAttr(set, 'remove'), [2n]),
    set => vm.call(getAttr(set, 'discard'), [2n]),
    set => vm.call(getAttr(set, 'pop')),
    set => vm.call(getAttr(set, 'clear')),
    set => inplace('^', set, new Set([2n, 3n]))]) {
    const set = new Set([1n, 2n]), iterator = iterate(set, vm);
    iterator.next(); mutate(set);
    langError('RuntimeError', () => iterator.next());
  }
  const dict = new Map([['a', 1n], ['b', 2n]]), iterator = iterate(dict);
  iterator.next(); dictSet(dict, 'b', 4n);
  assert.equal(iterator.next().value, 'b');
  assert.equal(getItem(dict, 'b'), 4n);
  assert.equal(iterator.next().done, true);
  dictSet(dict, 'new', 5n);
  assert.equal(iterator.next().done, true);
  const set = new Set([1n, 2n]), setIterator = iterate(set);
  setIterator.next(); setAdd(set, 2); inplace('|', set, new Set([1, 2]));
  assert.equal(setIterator.next().value, 2n);
});

test('tracked key replacement is detected even when final container size is unchanged', () => {
  const dict = new Map([['a', 1n], ['b', 2n]]), iterator = iterate(dict);
  iterator.next(); deleteItem(dict, 'b'); dictSet(dict, 'c', 3n);
  langError('RuntimeError', () => iterator.next());
  const env = run(`d = {1: 1, 2: 2}
caught = False
try:
    for k in d:
        d[3] = 3
except RuntimeError:
    caught = True
`);
  assert.equal(env.get('caught'), true);
});

test('sequence iterators latch exhaustion for IndexError and its subclasses', () => {
  const vm = new VirtualMachine();
  const base = new KynExceptionType('IndexError');
  const child = new KynExceptionType('EndOfSequence', base);
  const grandchild = new KynExceptionType('FinalIndex', child);
  for (const type of ['IndexError', grandchild, new KynExceptionType('StopIteration')]) {
    const indices = [];
    const value = new KynInstance(new KynClass('Sequence', {
      __getitem__: native('__getitem__', ([_self, index]) => {
        indices.push(index);
        if (index === 1n) throw new KynException(type);
        return index;
      }),
    }));
    const iterator = iterate(value, vm);
    assert.equal(iterator.next().value, 0n);
    assert.equal(iterator.next().done, true);
    assert.equal(iterator.next().done, true);
    assert.deepEqual([...iterator], []);
    assert.deepEqual(indices, [0n, 1n]);
  }
});

test('non-exhaustion sequence errors propagate without advancing the index', () => {
  const vm = new VirtualMachine();
  let failed = false;
  const value = new KynInstance(new KynClass('RetryableSequence', {
    __getitem__: native('__getitem__', ([_self, index]) => {
      if (!failed) { failed = true; throw new KynException('ValueError', 'not exhausted'); }
      return index;
    }),
  }));
  const iterator = iterate(value, vm);
  langError('ValueError', () => iterator.next());
  assert.equal(iterator.next().value, 0n);
});

test('data descriptors take precedence and receive the actual instance and owner', () => {
  const vm = new VirtualMachine(), writes = [], deletes = [];
  const descriptor = readDescriptor({
    __set__: native('__set__', ([self, instance, value]) => { writes.push([self, instance, value]); return null; }),
    __delete__: native('__delete__', ([self, instance]) => { deletes.push([self, instance]); return null; }),
  });
  const base = new KynClass('Base', { item: descriptor }), cls = new KynClass('Child', {}, [base]);
  const instance = new KynInstance(cls);
  instance.attributes.set('item', 'shadow');
  assertBinding(getAttr(instance, 'item', vm), descriptor, instance, cls);
  assertBinding(getAttr(cls, 'item', vm), descriptor, null, cls);
  setAttr(instance, 'item', 7n, vm);
  assert.deepEqual(writes, [[descriptor, instance, 7n]]);
  assert.equal(instance.attributes.get('item'), 'shadow');
  deleteAttr(instance, 'item', vm);
  assert.deepEqual(deletes, [[descriptor, instance]]);
  assert.equal(instance.attributes.get('item'), 'shadow');
  setAttr(cls, 'item', 'class replacement', vm);
  assert.equal(getAttr(cls, 'item', vm), 'class replacement');
  assert.equal(getAttr(instance, 'item', vm), 'shadow');
  deleteAttr(cls, 'item', vm);
  assertBinding(getAttr(cls, 'item', vm), descriptor, null, cls);
});

test('non-data descriptors can be shadowed, then revealed by instance deletion', () => {
  const vm = new VirtualMachine(), descriptor = readDescriptor();
  const cls = new KynClass('Owner', { item: descriptor }), instance = new KynInstance(cls);
  assertBinding(getAttr(instance, 'item', vm), descriptor, instance, cls);
  setAttr(instance, 'item', 8n, vm);
  assert.equal(getAttr(instance, 'item', vm), 8n);
  deleteAttr(instance, 'item', vm);
  assertBinding(getAttr(instance, 'item', vm), descriptor, instance, cls);
  langError('AttributeError', () => deleteAttr(instance, 'item', vm));
  // Special descriptor hooks live on its type, not in the descriptor's own fields.
  descriptor.attributes.set('__set__', native('ignored', () => { throw new Error('instance hook'); }));
  setAttr(instance, 'item', 9n, vm);
  assert.equal(getAttr(instance, 'item', vm), 9n);
});

test('set-only/delete-only descriptors have clear write/delete errors and inherited hooks', () => {
  const vm = new VirtualMachine();
  const setterBase = new KynClass('SetterBase', {
    __set__: native('__set__', ([_self, instance, value]) => { instance.attributes.set('saved', value); return null; }),
  });
  const descriptor = readDescriptor({}, [setterBase]);
  const cls = new KynClass('Owner', { item: descriptor }), instance = new KynInstance(cls);
  instance.attributes.set('item', 'shadow');
  assertBinding(getAttr(instance, 'item', vm), descriptor, instance, cls);
  setAttr(instance, 'item', 5n, vm);
  assert.equal(instance.attributes.get('saved'), 5n);
  langError('AttributeError', () => deleteAttr(instance, 'item', vm));
  const deleteOnly = readDescriptor({ __delete__: native('__delete__', () => null) });
  cls.attributes.set('item', deleteOnly);
  langError('AttributeError', () => setAttr(instance, 'item', 6n, vm));
  const noGetter = new KynInstance(setterBase);
  cls.attributes.set('item', noGetter);
  assert.equal(getAttr(instance, 'item', vm), 'shadow');
  deleteAttr(instance, 'saved', vm);
  instance.attributes.delete('item');
  assert.equal(getAttr(instance, 'item', vm), noGetter);
  langError('TypeError', () => getAttr(new KynInstance(new KynClass('NoVM', { item: descriptor })), 'item'));
});

test('descriptor AttributeError activates __getattr__, but other errors propagate', () => {
  const vm = new VirtualMachine();
  const descriptor = new KynInstance(new KynClass('MissingDescriptor', {
    __get__: native('__get__', () => { throw new KynException('AttributeError', 'missing descriptor value'); }),
  }));
  const cls = new KynClass('Owner', {
    item: descriptor,
    __getattr__: native('__getattr__', ([_self, name]) => `fallback:${name}`),
  });
  const instance = new KynInstance(cls);
  assert.equal(getAttr(instance, 'item', vm), 'fallback:item');
  assert.equal(getAttr(instance, 'missing', vm), 'fallback:missing');
  descriptor.cls.attributes.set('__get__', native('__get__', () => { throw new KynException('ValueError', 'broken'); }));
  langError('ValueError', () => getAttr(instance, 'item', vm));
});

test('explicit super follows C3 after startClass and ignores instance shadows', () => {
  const vm = new VirtualMachine(), descriptor = readDescriptor({ __set__: native('__set__', () => null) });
  const root = new KynClass('Root', { item: descriptor, label: 'root' });
  const left = new KynClass('Left', { label: 'left' }, [root]);
  const right = new KynClass('Right', {
    label: 'right',
    method: native('method', ([self]) => self),
  }, [root]);
  const leaf = new KynClass('Leaf', {}, [left, right]), instance = new KynInstance(leaf);
  assert.deepEqual(leaf.mro, [leaf, left, right, root]);
  instance.attributes.set('label', 'shadow');
  instance.attributes.set('item', 'shadow');
  const proxy = new KynSuper(left, instance);
  assert.equal(typeName(proxy), 'super');
  assert.equal(getAttr(proxy, 'label', vm), 'right');
  const method = getAttr(proxy, 'method', vm);
  assert.ok(method instanceof KynBoundMethod);
  assert.equal(vm.call(method), instance);
  assertBinding(getAttr(proxy, 'item', vm), descriptor, instance, leaf);
  assertBinding(getAttr(new KynSuper(left, leaf), 'item', vm), descriptor, null, leaf);
  assert.equal(getAttr(new KynSuper(left, leaf), 'method', vm), right.attributes.get('method'));
  assert.equal(getAttr(proxy, '__thisclass__', vm), left);
  assert.equal(getAttr(proxy, '__self__', vm), instance);
  assert.equal(getAttr(proxy, '__self_class__', vm), leaf);
  assert.equal(getAttr(new KynSuper(right, instance), 'label', vm), 'root');
  assert.match(repr(proxy), /^<super:/);
  langError('AttributeError', () => getAttr(new KynSuper(root, instance), 'label', vm));
  langError('TypeError', () => new KynSuper(left, new KynInstance(root)));
  langError('TypeError', () => new KynSuper(1n, instance));
  langError('TypeError', () => new KynSuper(left, null));
});

test('generic super descriptors bypass instance fields even when non-data', () => {
  const vm = new VirtualMachine(), descriptor = readDescriptor();
  const base = new KynClass('Base', { item: descriptor });
  const cls = new KynClass('Child', {}, [base]), instance = new KynInstance(cls);
  instance.attributes.set('item', 1n);
  assert.equal(getAttr(instance, 'item', vm), 1n);
  assertBinding(getAttr(new KynSuper(cls, instance), 'item', vm), descriptor, instance, cls);
  // Native call boundaries recognize the explicit value without VM changes.
  const proxy = vm.call(native('super', ([start, obj]) => new KynSuper(start, obj)), [cls, instance]);
  assert.ok(proxy instanceof KynSuper);
});

test('deleteAttr and setAttr dispatch user hooks and preserve plain namespace errors', () => {
  const vm = new VirtualMachine(), calls = [];
  const hooked = new KynInstance(new KynClass('Hooked', {
    __setattr__: native('__setattr__', ([self, name, value]) => { calls.push(['set', self, name, value]); return null; }),
    __delattr__: native('__delattr__', ([self, name]) => { calls.push(['delete', self, name]); return null; }),
  }));
  setAttr(hooked, 'x', 2n, vm); deleteAttr(hooked, 'x', vm);
  assert.deepEqual(calls, [['set', hooked, 'x', 2n], ['delete', hooked, 'x']]);
  const base = new KynClass('Base', { inherited: 1n }), cls = new KynClass('Child', {}, [base]);
  const instance = new KynInstance(cls);
  setAttr(instance, 'own', 2n); deleteAttr(instance, 'own');
  langError('AttributeError', () => getAttr(instance, 'own'));
  langError('AttributeError', () => deleteAttr(instance, 'inherited'));
  langError('AttributeError', () => deleteAttr(cls, 'inherited'));
  langError('TypeError', () => deleteAttr(instance, 1n));
  langError('AttributeError', () => deleteAttr([], 'x'));
  const environment = new Environment(null, { value: 1n });
  environment.setConst('constant', 2n);
  const module = markModule(environment.bindings, environment);
  deleteAttr(module, 'value');
  assert.equal(environment.has('value'), false);
  langError('TypeError', () => deleteAttr(module, 'constant'));
  langError('AttributeError', () => deleteAttr(module, 'missing'));
});

test('deleteItem supports lists, dict structural keys, user hooks, and clear errors', () => {
  const vm = new VirtualMachine(), list = [0n, 1n, 2n], alias = list;
  assert.equal(deleteItem(list, -1n), null);
  assert.deepEqual(alias, [0n, 1n]);
  langError('IndexError', () => deleteItem(list, 2n));
  langError('TypeError', () => deleteItem(list, 1));
  langError('TypeError', () => deleteItem('abc', 0n));
  langError('TypeError', () => deleteItem(new KynTuple([1n]), 0n));
  const dict = new Map();
  dictSet(dict, new KynTuple([1n]), 'value');
  deleteItem(dict, new KynTuple([1]));
  assert.equal(dict.size, 0);
  langError('KeyError', () => deleteItem(dict, 'missing'));
  langError('TypeError', () => deleteItem(dict, []));
  const keys = [], user = new KynInstance(new KynClass('Deletable', {
    __delitem__: native('__delitem__', ([_self, key]) => { keys.push(key); return null; }),
  }));
  deleteItem(user, 2n, vm);
  const slice = new KynSlice(null, null, -1n);
  deleteItem(user, slice, vm);
  assert.deepEqual(keys, [2n, slice]);
});

test('normal and extended list slice assignment preserve aliases and snapshot replacement', () => {
  const list = [0n, 1n, 2n, 3n], alias = list;
  assert.equal(setSlice(list, 1n, 3n, null, [8n, 9n, 10n]), null);
  assert.deepEqual(alias, [0n, 8n, 9n, 10n, 3n]);
  setSlice(list, 3n, 1n, 1n, new KynTuple([7n]));
  assert.deepEqual(list, [0n, 8n, 9n, 7n, 10n, 3n]);
  setItem(list, new KynSlice(1n, 3n), list);
  assert.deepEqual(alias, [0n, 0n, 8n, 9n, 7n, 10n, 3n, 7n, 10n, 3n]);
  const reverse = [0n, 1n, 2n, 3n];
  setSlice(reverse, null, null, -1n, reverse);
  assert.deepEqual(reverse, [3n, 2n, 1n, 0n]);
  setSlice(reverse, null, null, 2n, new KynRange(8n, 10n));
  assert.deepEqual(reverse, [8n, 2n, 9n, 0n]);
  assert.deepEqual(getItem(reverse, new KynSlice(null, null, -1n)), [0n, 9n, 2n, 8n]);
  setSlice(reverse, -100n, 100n, null, []);
  assert.deepEqual(reverse, []);
});

test('slice assignment rejects mismatches and iterator failures before any writes', () => {
  const vm = new VirtualMachine(), list = [0n, 1n, 2n, 3n], original = list.slice();
  for (const replacement of [[9n], [9n, 8n, 7n]]) {
    langError('ValueError', () => setSlice(list, null, null, 2n, replacement, vm));
    assert.deepEqual(list, original);
  }
  langError('ValueError', () => setSlice(list, null, null, 0n, [9n], vm));
  langError('TypeError', () => setSlice(list, null, null, null, 2n, vm));
  assert.deepEqual(list, original);
  let calls = 0;
  const failing = new KynIterator(() => {
    if (calls++) throw new KynException('ValueError', 'replacement failed');
    return { done: false, value: 9n };
  });
  langError('ValueError', () => setSlice(list, null, null, null, failing, vm));
  assert.deepEqual(list, original);
  langError('TypeError', () => setSlice(new KynTuple(list), null, null, null, [], vm));
});

test('slice deletion handles normal, reverse, extended, and empty slices without alias loss', () => {
  const list = [0n, 1n, 2n, 3n, 4n, 5n], alias = list;
  deleteItem(list, new KynSlice(null, null, -2n));
  assert.deepEqual(alias, [0n, 2n, 4n]);
  deleteItem(list, new KynSlice(2n, 1n));
  assert.deepEqual(list, [0n, 2n, 4n]);
  langError('ValueError', () => deleteItem(list, new KynSlice(null, null, 0n)));
  assert.deepEqual(list, [0n, 2n, 4n]);
  deleteItem(list, new KynSlice(1n, 100n));
  assert.deepEqual(alias, [0n]);
  deleteItem(list, new KynSlice(null, null));
  assert.deepEqual(alias, []);
});

test('setSlice forwards a KynSlice to user __setitem__ without built-in slice validation', () => {
  const vm = new VirtualMachine(), calls = [];
  const user = new KynInstance(new KynClass('SliceTarget', {
    __setitem__: native('__setitem__', ([_self, key, value]) => { calls.push([key, value]); return null; }),
  }));
  const replacement = [1n];
  setSlice(user, 2n, 5n, 0n, replacement, vm);
  assert.ok(calls[0][0] instanceof KynSlice);
  assert.deepEqual([calls[0][0].start, calls[0][0].stop, calls[0][0].step], [2n, 5n, 0n]);
  assert.equal(calls[0][1], replacement);
});
