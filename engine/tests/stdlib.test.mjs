import test from 'node:test';
import assert from 'node:assert/strict';
import { run, createRuntime } from '../index.mjs';
import { NativeFunction, KynIterator, KynException, KynExceptionType } from '../values.mjs';

function output(source, options = {}) {
  let value = '';
  run(source, { ...options, stdout: text => { value += text; } });
  return value;
}

test('int parses bases and rejects malformed conversions', () => {
  assert.equal(output('print(int("ff",16), int("0b101",0), int("-10"), int(True))'), '255 5 -10 1\n');
  for (const expression of ['int("+_1")', 'int(3,10)', 'int("1__2")', 'int("09",0)', 'int("x")', 'int("1",1)']) {
    assert.throws(() => output(expression));
  }
});

test('sort key is evaluated once and zip strict reports mismatched lengths', () => {
  const source = `log = []
def key(x):
    log.append(x)
    return -x
print(sorted([1, 3, 2], key=key), log)
print(list(zip([1, 2], [3, 4], strict=True)))
`;
  assert.equal(output(source), '[3, 2, 1] [1, 3, 2]\n[(1, 3), (2, 4)]\n');
  assert.throws(() => output('list(zip([1], [2,3], strict=True))'), error => error.code === 'ValueError');
});

test('arbitrary integer helpers and standard math module', () => {
  assert.equal(output('import math\nprint(math.factorial(20), math.gcd(18,24), pow(2,100,17), abs(True))'), '2432902008176640000 6 16 1\n');
});

test('JSON rejects cycles and nonfinite floats instead of silently corrupting data', () => {
  assert.throws(() => output('import json\nx = []\nx.append(x)\njson.dumps(x)'), /chu trình|cycle/iu);
  assert.throws(() => output('import json\njson.dumps(float("inf"))'), /hữu hạn|finite/iu);
});

test('introspection and lazy iterators follow the explicit value model', () => {
  assert.equal(output('i = iter(range(2))\nprint(next(i), next(i), next(i,"end"))\nprint(isinstance(True,int), isinstance([1],list), type(1) is int, type(int) is type, callable(print))'), '0 1 end\nTrue True True True True\n');
  assert.equal(output('class X:\n    def __len__(self):\n        return 7\nx=X()\nsetattr(x,"v",42)\nprint(len(x), getattr(x,"v"), hasattr(x,"missing"))'), '7 42 False\n');
  assert.equal(output('print(len(set([(1,2),(1,2)])), len(dict([((1,2),3),((1,2),4)])))'), '1 1\n');
});

test('Unicode and named print options', () => {
  assert.equal(output('print(chr(128512), ord("😀"), sep="|", end="!")'), '😀|128512!');
  assert.equal(output('print(round(2.5), round(3.5), round(-2.5), round(1250,-2))'), '2 4 -2 1200\n');
});

test('lazy builtins acquire iterators without pulling values or running callbacks', () => {
  const env = run(`log = []
class Source:
    def __init__(self, name):
        self.name = name
        self.index = 0
    def __iter__(self):
        log.append(("iter", self.name))
        return self
    def __next__(self):
        log.append((self.name, self.index))
        if self.index == 3:
            raise StopIteration()
        value = self.index
        self.index += 1
        return value
class Sequence:
    def __len__(self):
        log.append("len")
        return 3
    def __getitem__(self, index):
        log.append(("get", index))
        return index * 10
def callback(value):
    log.append(("callback", value))
    return value * 2
r = reversed(Sequence())
e = enumerate(Source("e"), start=1000000000000000000000000000000)
z = zip(Source("z1"), Source("z2"))
m = map(callback, Source("m"))
f = filter(callback, Source("f"))
before = log[:]
first = [next(r), next(e), next(z), next(m), next(f)]
identities = [iter(r) is r, iter(e) is e, iter(z) is z, iter(m) is m, iter(f) is f]
`);
  const plain = values => values.map(value => value?.items ?? value);
  assert.deepEqual(plain(env.get('before')), ['len', ['iter', 'e'], ['iter', 'z1'], ['iter', 'z2'], ['iter', 'm'], ['iter', 'f']]);
  assert.deepEqual(plain(env.get('log')), [...plain(env.get('before')), ['get', 2n], ['e', 0n], ['z1', 0n], ['z2', 0n], ['m', 0n], ['callback', 0n], ['f', 0n], ['callback', 0n], ['f', 1n], ['callback', 1n]]);
  assert.deepEqual(plain(env.get('first')), [20n, [10n ** 30n, 0n], [0n, 0n], 0n, 1n]);
  assert.deepEqual(env.get('identities'), [true, true, true, true, true]);
  for (const name of ['r', 'e', 'z', 'm', 'f']) assert.ok(env.get(name) instanceof KynIterator);
});

test('reversed streams huge ranges and Unicode, observes mutation, and stays exhausted', () => {
  const size = 10n ** 50n;
  const last = (size - 1n) / 3n * 3n;
  assert.equal(output(`r = reversed(range(0, ${size}, 3))
print(next(r), next(r))
print(list(reversed(range(10, -10, -3))), list(reversed("a😀b")))
values = [1, 2, 3]
r = reversed(values)
values[2] = 9
print(next(r))
values.pop()
values.pop()
print(next(r, "end"))
values.append(7)
print(next(r, "end"))
`), `${last} ${last - 3n}\n[-8, -5, -2, 1, 4, 7, 10] ['b', '😀', 'a']\n9\nend\nend\n`);
  assert.throws(() => output('reversed(iter(range(3)))'), error => error.code === 'TypeError');
  assert.throws(() => output('reversed({1, 2})'), error => error.code === 'TypeError');
  assert.equal(output(`log = []
class Backward:
    def __next__(self):
        log.append("next")
        raise StopIteration()
class Reversible:
    def __reversed__(self):
        log.append("reverse")
        return Backward()
r = reversed(Reversible())
print(log)
print(next(r, "end"), next(r, "end"), log)
`), "['reverse']\nend end ['reverse', 'next']\n");
});

function loggedIterator(name, values, events) {
  let index = 0;
  return new KynIterator(() => {
    events.push(`${name}:${index}`);
    return index < values.length ? { done: false, value: values[index++] } : { done: true };
  });
}

test('zip strict errors occur on advancement and stop probing at the first mismatch', () => {
  for (const [values, expected] of [
    [[[1n], [2n, 3n], [4n, 5n]], ['a:0', 'b:0', 'c:0', 'a:1', 'b:1']],
    [[[1n, 2n], [3n], [4n, 5n]], ['a:0', 'b:0', 'c:0', 'a:1', 'b:1']],
    [[[], [], [4n]], ['a:0', 'b:0', 'c:0']],
  ]) {
    const events = [], runtime = createRuntime();
    const sources = values.map((items, index) => loggedIterator('abc'[index], items, events));
    const z = runtime.vm.call(runtime.vm.builtins.get('zip'), sources, new Map([['strict', true]]));
    assert.ok(z instanceof KynIterator);
    assert.deepEqual(events, []);
    const advance = () => runtime.vm.call(runtime.vm.builtins.get('next'), [z]);
    if (values[0].length) assert.deepEqual(advance().items, values.map(items => items[0]));
    assert.throws(advance, error => error instanceof KynException && error.type === 'ValueError');
    assert.deepEqual(events, expected);
  }
  assert.equal(output('print(list(zip()), list(zip([1,2], [3], strict=False)), list(zip([], [], strict=True)))'), '[] [(1, 3)] []\n');
});

test('zip and map stop at the shortest source without advancing later sources', () => {
  for (const name of ['zip', 'map']) {
    const events = [], runtime = createRuntime();
    const sources = [[1n, 2n], [3n], [4n, 5n]].map((values, index) => loggedIterator('abc'[index], values, events));
    const args = name === 'map' ? [new NativeFunction('identity', values => { events.push('callback'); return values[0]; }), ...sources] : sources;
    const iterator = runtime.vm.call(runtime.vm.builtins.get(name), args);
    const next = runtime.vm.builtins.get('next');
    runtime.vm.call(next, [iterator]);
    assert.equal(runtime.vm.call(next, [iterator, 'end']), 'end');
    assert.equal(runtime.vm.call(next, [iterator, 'end']), 'end');
    assert.deepEqual(events, name === 'map' ? ['a:0', 'b:0', 'c:0', 'callback', 'a:1', 'b:1'] : ['a:0', 'b:0', 'c:0', 'a:1', 'b:1']);
  }
});

test('map and filter resume after callback failures, including callback StopIteration', () => {
  assert.equal(output(`log = []
def callback(value):
    log.append(value)
    if value == 2:
        raise ValueError("callback")
    return value * 10
for constructor in [map, filter]:
    values = constructor(callback, [1, 2, 3])
    print(next(values))
    try:
        next(values, "end")
    except ValueError:
        print("failed")
    print(next(values), next(values, "end"))
print(log)
def stop(value):
    if value == 1:
        raise StopIteration()
    return value
values = map(stop, [0, 1, 2])
print(next(values), next(values, "default"), next(values), next(values, "end"))
`), "10\nfailed\n30 end\n1\nfailed\n3 end\n[1, 2, 3, 1, 2, 3]\n0 default 2 end\n");
  assert.equal(output('print(next(map(0, []), "end"), next(filter(0, []), "end"))'), 'end end\n');
  for (const expression of ['map(0, [1])', 'filter(0, [1])']) {
    assert.throws(() => output(`next(${expression})`), error => error.code === 'TypeError');
  }
});

test('callable sentinel iterators compare lazily and latch sentinel exhaustion', () => {
  assert.equal(output(`log = []
state = [0]
def read():
    value = state[0]
    state[0] += 1
    log.append(("call", value))
    return value
class Sentinel:
    def __eq__(self, value):
        log.append(("equal", value))
        return value == 2
end = object()
values = iter(read, Sentinel())
print(log)
print(next(values), next(values), next(values, end) is end, next(values, end) is end)
print(log)
`), "[]\n0 1 True True\n[('call', 0), ('equal', 0), ('call', 1), ('equal', 1), ('call', 2), ('equal', 2)]\n");
  assert.equal(output(`state = [0]
class Reader:
    def __call__(self):
        value = state[0]
        state[0] += 1
        if value == 1:
            raise ValueError("retry")
        return value
values = iter(Reader(), 3)
print(next(values))
try:
    next(values, "end")
except ValueError:
    print("failed")
print(next(values), next(values, "end"), next(values, "end"))
`), '0\nfailed\n2 end end\n');
  assert.throws(() => output('iter([], 0)'), error => error.code === 'TypeError');
});

test('next supports next-only language instances and defaults, not host attributes', () => {
  assert.equal(output(`class NextOnly:
    def __init__(self):
        self.index = 0
    def __next__(self):
        if self.index == 2:
            raise StopIteration()
        self.index += 1
        return self.index
values = NextOnly()
values.__next__ = lambda: 999
end = object()
print(next(values), next(values), next(values, end) is end, next(values, None))
`), '1 2 True None\n');
  const end = new Map(), finished = new KynExceptionType('Finished', new KynExceptionType('StopIteration'));
  let calls = 0;
  const finish = new NativeFunction('finish', () => { calls++; throw new KynException(finished); });
  const env = run(`class NextOnly:
    def __next__(self):
        return finish()
value = next(NextOnly(), end)
values = iter(finish, 0)
first = next(values, end)
second = next(values, end)
`, { globals: { finish, end } });
  for (const name of ['value', 'first', 'second']) assert.equal(env.get(name), end);
  assert.equal(calls, 2);
  for (const expression of ['next([])', 'next(1, "end")', 'iter(range(1), 0)', 'next(iter([]))']) {
    assert.throws(() => output(expression), error => error.code === (expression === 'next(iter([]))' ? 'StopIteration' : 'TypeError'));
  }
  const runtime = createRuntime();
  assert.throws(() => runtime.vm.call(runtime.vm.builtins.get('next'), [{ __next__: () => 1n }, end]), error => error.type === 'TypeError');
  assert.throws(() => output('getattr(iter(range(1)), "advance")'), error => error.code === 'AttributeError');
});

test('itertools and lazy builtins partially consume infinite streams with arbitrary BigInts', () => {
  const size = 10n ** 60n;
  assert.equal(output(`import itertools
print(list(itertools.islice(itertools.count(${size}, 7), 3)))
print(list(itertools.islice(itertools.repeat("x", ${size}), 2)))
print(list(itertools.islice(enumerate(itertools.count(), start=${size}), 3)))
print(list(itertools.islice(zip(itertools.count(), itertools.repeat(9)), 3)))
print(list(itertools.islice(map(lambda x: x * 2, itertools.count()), 3)))
print(list(itertools.islice(filter(lambda x: x % 2, itertools.count()), 3)))
print(list(itertools.islice(itertools.chain([8], itertools.count()), 4)))
print(list(itertools.islice(itertools.accumulate(itertools.count(1)), 4)))
print(list(itertools.islice(itertools.dropwhile(lambda x: x < 3, itertools.count()), 3)))
print(list(itertools.takewhile(lambda x: x < 3, itertools.count())))
wide_step = itertools.islice(itertools.count(), 0, None, ${size})
wide_stop = itertools.islice(itertools.count(), 0, ${size})
print(next(wide_step), next(wide_stop), next(wide_stop), next(wide_stop))
print(list(itertools.islice([0, 1, 2], ${size}, None)))
`, { maxSteps: 10000 }), `[${size}, ${size + 7n}, ${size + 14n}]\n['x', 'x']\n[(${size}, 0), (${size + 1n}, 1), (${size + 2n}, 2)]\n[(0, 9), (1, 9), (2, 9)]\n[0, 2, 4]\n[1, 3, 5]\n[8, 0, 1, 2]\n[1, 3, 6, 10]\n[3, 4, 5]\n[0, 1, 2]\n0 0 1 2\n[]\n`);
});

test('itertools defers pulls and callbacks, including the initial accumulator value', () => {
  const events = [], runtime = createRuntime();
  const globals = Object.fromEntries(['chain', 'slice', 'take', 'drop', 'acc'].map(name => [`${name}_source`, loggedIterator(name, name === 'take' || name === 'drop' ? [0n, 1n, 2n] : [1n, 2n, 3n], events)]));
  globals.predicate = new NativeFunction('predicate', ([value]) => { events.push(`predicate:${value}`); return value < 1n; });
  globals.add = new NativeFunction('add', ([total, value]) => { events.push(`add:${total}:${value}`); return total + value; });
  const env = runtime.run(`import itertools
c = itertools.chain(chain_source)
s = itertools.islice(slice_source, 1, 3)
t = itertools.takewhile(predicate, take_source)
d = itertools.dropwhile(predicate, drop_source)
a = itertools.accumulate(acc_source, add, initial=10)
r = itertools.repeat(1)
n = itertools.count()
`, { globals });
  assert.deepEqual(events, []);
  for (const name of ['c', 's', 't', 'd', 'a', 'r', 'n']) assert.ok(env.get(name) instanceof KynIterator);
  runtime.run('first = [next(c), next(s), next(t), next(d), next(a)]', { globals: env });
  assert.deepEqual(env.get('first'), [1n, 2n, 0n, 1n, 10n]);
  assert.deepEqual(events, ['chain:0', 'slice:0', 'slice:1', 'take:0', 'predicate:0', 'drop:0', 'predicate:0', 'drop:1', 'predicate:1']);
  const priorEvents = events.slice();
  runtime.run('second = [next(a), next(t, "end"), next(t, "end"), next(d)]', { globals: env });
  assert.deepEqual(env.get('second'), [11n, 'end', 'end', 2n]);
  assert.deepEqual(events, [...priorEvents, 'acc:0', 'add:10:1', 'take:1', 'predicate:1', 'drop:2']);
  assert.equal(output(`import itertools
log = []
class Source:
    def __init__(self, value):
        self.value = value
    def __iter__(self):
        log.append(self.value)
        return iter([self.value])
values = itertools.chain(Source(1), Source(2))
print(log)
print(next(values), log)
print(next(values), log)
`), '[]\n1 [1]\n2 [1, 2]\n');
});

test('islice has exact skipping, finite-stop draining, and no overconsumption', () => {
  assert.equal(output(`import itertools
source = itertools.count()
values = itertools.islice(source, 2, 8, 3)
print(next(values), next(values), next(values, "end"), next(source))
source = itertools.count()
print(list(itertools.islice(source, 5, 2)), next(source))
source = itertools.count()
print(list(itertools.islice(source, 0)), next(source))
source = itertools.count()
print(list(itertools.islice(source, None, 4, None)), next(source))
source = itertools.count()
print(next(itertools.islice(source, 2, None, 3)), next(source))
`), '2 5 end 8\n[] 5\n[] 0\n[0, 1, 2, 3] 4\n2 3\n');
});

test('itertools callbacks resume after failure and preserve predicate and accumulator state', () => {
  assert.equal(output(`import itertools
log = []
def predicate(value):
    log.append(value)
    if value == 2:
        raise ValueError("predicate")
    return value < 3
source = iter([1, 2, 3, 4])
take = itertools.takewhile(predicate, source)
print(next(take))
try:
    next(take)
except ValueError:
    print("failed")
print(next(take, "end"), next(take, "end"), next(source), log)
log = []
drop = itertools.dropwhile(predicate, [1, 2, 3, 4])
try:
    next(drop)
except ValueError:
    print("failed")
print(next(drop), next(drop), next(drop, "end"), log)
log = []
def add(total, value):
    log.append((total, value))
    if value == 2:
        raise ValueError("add")
    return total + value
acc = itertools.accumulate([1, 2, 3, 4], add, initial=10)
print(next(acc), next(acc))
try:
    next(acc)
except ValueError:
    print("failed")
print(next(acc), next(acc), next(acc, "end"), log)
values = itertools.chain([1], 42, [3])
print(next(values))
try:
    next(values)
except TypeError:
    print("failed")
print(next(values), next(values, "end"))
`), "1\nfailed\nend end 4 [1, 2, 3]\nfailed\n3 4 end [1, 2, 3]\n10 11\nfailed\n14 18 end [(10, 1), (11, 2), (11, 3), (14, 4)]\n1\nfailed\n3 end\n");
  assert.equal(output(`log = []
failed = [False]
class Sequence:
    def __len__(self):
        return 3
    def __getitem__(self, index):
        log.append(index)
        if index == 1 and not failed[0]:
            failed[0] = True
            raise ValueError("retry")
        return index
values = reversed(Sequence())
print(next(values))
try:
    next(values)
except ValueError:
    print("failed")
print(next(values), next(values), next(values, "end"), log)
`), '2\nfailed\n1 0 end [2, 1, 1, 0]\n');
});

test('normal exhaustion latches even when a custom source would produce later values', () => {
  for (const expression of ['enumerate(source)', 'zip(source)', 'map(lambda x: x, source)', 'filter(None, source)', 'itertools.chain(source)', 'itertools.islice(source, None)', 'itertools.takewhile(lambda x: True, source)', 'itertools.dropwhile(lambda x: False, source)', 'itertools.accumulate(source)']) {
    let calls = 0;
    const source = new KynIterator(() => ++calls === 2 ? { done: true } : { done: false, value: 1n });
    const end = new Map();
    const env = run(`import itertools\nvalues = ${expression}\nfirst = next(values)\nsecond = next(values, end)\nthird = next(values, end)`, { globals: { source, end } });
    assert.equal(env.get('second'), end, expression);
    assert.equal(env.get('third'), end, expression);
    assert.equal(calls, 2, expression);
  }
});

test('iterator constructors enforce arity, keywords and numeric validation eagerly', () => {
  const cases = [
    ['enumerate()', 'TypeError'], ['enumerate([], 1.0)', 'TypeError'], ['enumerate([], 1, start=2)', 'TypeError'],
    ['reversed([], extra=True)', 'TypeError'], ['zip([], other=[])', 'TypeError'], ['map(lambda x: x)', 'TypeError'],
    ['map(lambda x: x, [], unknown=True)', 'TypeError'], ['filter(None)', 'TypeError'], ['iter([], 0, 1)', 'TypeError'], ['next(iter([]), default=1)', 'TypeError'],
    ['itertools.count(None)', 'TypeError'], ['itertools.count("1")', 'TypeError'], ['itertools.count(1, start=2)', 'TypeError'], ['itertools.count(unknown=1)', 'TypeError'],
    ['itertools.repeat()', 'TypeError'], ['itertools.repeat(1, 1.0)', 'TypeError'], ['itertools.repeat(1, None)', 'TypeError'], ['itertools.repeat(1, object=2)', 'TypeError'],
    ['itertools.chain(iterable=[])', 'TypeError'], ['itertools.islice([])', 'TypeError'], ['itertools.islice([], 1, 2, 3, 4)', 'TypeError'],
    ['itertools.islice([], 1.0)', 'TypeError'], ['itertools.islice([], -1)', 'ValueError'], ['itertools.islice([], -1, 3)', 'ValueError'], ['itertools.islice([], 0, 3, 0)', 'ValueError'], ['itertools.islice([], 0, 3, -1)', 'ValueError'],
    ['itertools.takewhile(None)', 'TypeError'], ['itertools.dropwhile(None, [], extra=True)', 'TypeError'],
    ['itertools.accumulate()', 'TypeError'], ['itertools.accumulate([], None, 1)', 'TypeError'], ['itertools.accumulate([], unknown=1)', 'TypeError'],
  ];
  for (const [expression, type] of cases) assert.throws(() => output(`import itertools\n${expression}`), error => error.code === type, expression);
  assert.equal(output(`import itertools
print(list(enumerate(iterable=[8], start=True)))
print(list(itertools.islice(itertools.count(start=True, step=False), 3)))
print(list(itertools.islice(itertools.count(1.5, .5), 3)))
print(list(itertools.repeat(object="x", times=-3)), list(itertools.repeat(1, False)))
value = []
values = list(itertools.repeat(value, True))
print(values[0] is value)
print(list(itertools.accumulate(iterable=[1, 2, 3], func=None)))
print(list(itertools.accumulate([], initial=7)), list(itertools.accumulate([], initial=None)))
print(list(itertools.accumulate([1, 2, 3], lambda x, y: x * y, initial=2)))
print(next(itertools.takewhile(0, []), "end"), next(itertools.dropwhile(0, []), "end"), next(itertools.accumulate([], 0), "end"))
`), "[(1, 8)]\n[1, 1, 1]\n[1.5, 2.0, 2.5]\n[] []\nTrue\n[1, 3, 6]\n[7] []\n[2, 2, 4, 12]\nend end end\n");
});

test('every lazy stream and skipping loop stays inside the VM step budget', () => {
  const huge = 10n ** 60n;
  for (const expression of ['itertools.count()', 'itertools.repeat(1)', 'itertools.chain(itertools.repeat(1))', 'itertools.accumulate(itertools.repeat(1))', 'itertools.takewhile(lambda x: True, itertools.count())', 'enumerate(itertools.count())', 'zip(itertools.count(), itertools.repeat(1))', 'map(lambda x: x, itertools.count())', `reversed(range(${huge}))`]) {
    assert.throws(() => output(`import itertools\nlist(${expression})`, { maxSteps: 200 }), error => error.code === 'E_STEP_LIMIT', expression);
  }
  for (const expression of ['filter(lambda x: False, itertools.count())', 'itertools.dropwhile(lambda x: True, itertools.count())', `itertools.islice(itertools.count(), ${huge}, None)`, `itertools.islice(itertools.count(), ${huge}, 0)`]) {
    assert.throws(() => output(`import itertools\nnext(${expression}, "end")`, { maxSteps: 200 }), error => error.code === 'E_STEP_LIMIT', expression);
  }
});

test('standard library provides functools, statistics, and collections modules', async () => {
  const { createRuntime } = await import('../index.mjs');
  let output = '';
  const rt = createRuntime({ stdout: (text) => { output += text; } });
  rt.run(`
import functools
import statistics
import collections

def add(a, b):
    return a + b

total = functools.reduce(add, [1, 2, 3, 4], 10)
add5 = functools.partial(add, 5)
mu = statistics.mean([2, 4, 6, 8])
med = statistics.median([10, 2, 6])
cnt = collections.Counter(["a", "b", "a", "c", "a"])
print(total, add5(7), mu, med, cnt["a"], cnt["b"])
`);
  assert.equal(output, '20 12 5.0 6.0 3 1\n');
});

test('standard library provides re and random modules with deterministic seeding', async () => {
  const { createRuntime } = await import('../index.mjs');
  let output = '';
  const rt = createRuntime({ stdout: (text) => { output += text; } });
  rt.run(`
import re
import random

m1 = re.match("kyn", "kyn-lang")
m2 = re.search("v[0-9]+", "release v220 ready")
nums = re.findall("[0-9]+", "a10 b20 c30")
subbed = re.sub("[0-9]+", "#", "id=42")
parts = re.split(",\\s*", "a, b, c")

random.seed(12345)
r1 = random.randint(1, 100)
c1 = random.choice(["x", "y", "z"])
random.seed(12345)
r2 = random.randint(1, 100)
c2 = random.choice(["x", "y", "z"])
samp = random.sample([1, 2, 3, 4], 2)
print(m1.group(0), m2.group(0), nums, subbed, parts, r1 == r2, c1 == c2, len(samp))
`);
  assert.equal(output, "kyn v220 ['10', '20', '30'] id=# ['a', 'b', 'c'] True True 2\n");
});
