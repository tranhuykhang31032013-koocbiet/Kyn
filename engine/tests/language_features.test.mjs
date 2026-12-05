import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { run, compile, createRuntime, VirtualMachine, NativeFunction, serializeArtifact, deserializeArtifact } from '../index.mjs';
import { BYTECODE_VERSION } from '../protocol.mjs';

const cases = [
  ['finite BigInt ratios and underflow', 'print((2**1077)/(2**54-1), 0/-1, -1/(2**1076))', '8.98846567431158e+307 -0.0 -0.0\n'],
  ['NaN identity, keys and formatting', `import math
a = float("nan")
b = float("nan")
d = {a: 1, b: 2}
print(len(d), len({a,b}), d[a], d[b])
print(a == a, a is b, float(a) is a, math.nan is math.nan)
print([a] == [a], [a] <= [b], [a] >= [b])
print(f"{a:.2f} {a:+F} {float('inf'):.3f}")`, '2 2 1 2\nFalse False True True\nTrue False False\nnan +NAN inf\n'],
  ['mutable inplace operators and aliases', `a = [1]
b = a
a += [2]
a *= 2
print(a is b, b)
d = {1: 2}
e = d
d |= {3: 4}
s = {1,2}
t = s
s &= {2,3}
print(d is e, e, s is t, sorted(t))`, 'True [1, 2, 1, 2]\nTrue {1: 2, 3: 4} True [2]\n'],
  ['inplace hooks and single lvalue evaluation', `log = []
class A:
    def __iadd__(self, other):
        log.append("iadd")
        return self
items = [A()]
alias = items[0]
def target():
    log.append("target")
    return items
def index():
    log.append("index")
    return 0
target()[index()] += 2
print(items[0] is alias, log)`, "True ['target', 'index', 'iadd']\n"],
  ['scalar equality keeps container identity shortcuts', `class A:
    def __eq__(self, other):
        return False
a = A()
print(a == a, [a] == [a], a in [a])`, 'False True True\n'],
  ['dictionary mutation is detected during iteration', `d = {1: 1}
try:
    for k in d:
        d[2] = 2
except RuntimeError:
    print("mutation")
for k in d:
    d[k] = 9
print(list(d.values()))`, 'mutation\n[9, 9]\n'],
  ['sequence iterators remain exhausted', `class S:
    def __init__(self):
        self.a = [1]
    def __getitem__(self, i):
        return self.a[i]
s = S()
i = iter(s)
print(next(i), next(i, "end"))
s.a.extend([2,3])
print(next(i, "end"))`, '1 end\nend\n'],
  ['generic descriptors, property setters and deletion', `class D:
    def __get__(self, obj, owner):
        return 7
    def __set__(self, obj, value):
        obj.saved = value
class C:
    x = D()
    @property
    def value(self):
        return self.saved
    @value.setter
    def value(self, value):
        self.saved = value
    @value.deleter
    def value(self):
        del self.saved
c = C()
print(c.x == 7)
c.x = 9
c.value = 12
print(c.x, c.value, isinstance(C.value, property))
del c.value
print(hasattr(c, "saved"))`, 'True\n7 12 True\nFalse\n'],
  ['C3 super and static/class methods', `class A:
    def route(self):
        return ["A"]
    @classmethod
    def who(cls):
        return cls.__name__
    @staticmethod
    def add(a,b):
        return a+b
class B(A):
    def route(self):
        return ["B"] + super().route()
    @classmethod
    def who(cls):
        return super().who() + ":B"
class C(A):
    def route(self):
        return ["C"] + super().route()
class D(B,C):
    def route(self):
        return ["D"] + super().route()
print(D().route(), D.who(), D().add(2,3))`, "['D', 'B', 'C', 'A'] D:B 5\n"],
  ['slice writes, augmented slices and deletion', `a = [0,1,2,3,4]
b = a
a[1:3] = [8,9,10]
a[::2] = [20,21,22]
a[1:3] += [7]
del a[4::-2]
print(a is b, b)
d = {1:2}
del d[1]
print(d)`, 'True [8, 7, 22, 4]\n{}\n'],
  ['global and nonlocal deletion', `x = 1
def remove():
    global x
    del x
remove()
try:
    print(x)
except NameError:
    print("global")
def outer():
    y = 2
    def remove():
        nonlocal y
        del y
    remove()
    try:
        return y
    except UnboundLocalError:
        return "nonlocal"
print(outer())`, 'global\nnonlocal\n'],
  ['positional-only and lazy infinite streams', `from itertools import count, islice, accumulate
def f(a, /, b=2, **kw):
    return (a,b,kw)
print(f(1,a=9))
print(list(islice(map(lambda x: x*x, count(3)),4)))
print(list(accumulate([1,2,3])))`, "(1, 2, {'a': 9})\n[9, 16, 25, 36]\n[1, 3, 6]\n"],
];
const python = spawnSync('python', ['--version'], { encoding: 'utf8' });
for (const [name, source, expected] of cases) {
  test(`upgrade golden path: ${name}`, () => {
    for (const optimize of [false, true]) {
      let output = '';
      run(source, { optimize, stdout: text => { output += text; } });
      assert.equal(output, expected);
    }
    let output = '';
    const artifact = deserializeArtifact(serializeArtifact(compile(source), source));
    createRuntime({ stdout: text => { output += text; } }).runBytecode(artifact);
    assert.equal(output, expected);
  });
  test(`CPython upgrade differential: ${name}`, { skip: python.status !== 0 }, () => {
    const result = spawnSync('python', ['-X', 'utf8', '-c', source], { encoding: 'utf8', timeout: 10000 });
    assert.equal(result.status, 0, result.stderr);
    assert.equal(result.stdout.replaceAll('\r\n', '\n'), expected);
  });
}

test('malformed nested bytecode is rejected before native effects and validated code is frozen', () => {
  let calls = 0;
  const effect = new NativeFunction('effect', () => { calls++; return null; });
  const vm = new VirtualMachine({ builtins: { effect } });
  const code = compile('effect()\ndef invalid():\n    return 1');
  code.instructions.find(item => item.op === 'MAKE_FUNCTION').arg.code.instructions.push({ op: 'CALL', arg: [{ kind: 'bad' }] });
  assert.throws(() => vm.run(code), error => error.code === 'E_BYTECODE');
  assert.equal(calls, 0);
  const valid = compile('effect()');
  vm.run(valid);
  assert.equal(calls, 1);
  assert.ok(Object.isFrozen(valid.instructions[0]));
  assert.throws(() => valid.instructions.push({ op: 'HALT' }), TypeError);
  let getterCalls = 0;
  const getter = { get version() { getterCalls++; return BYTECODE_VERSION; } };
  assert.throws(() => vm.run(getter), error => error.code === 'E_BYTECODE');
  assert.equal(getterCalls, 0);
});

test('from-import propagates an existing child dependency failure', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-package-failure-'));
  try {
    fs.mkdirSync(path.join(dir, 'pkg'));
    fs.writeFileSync(path.join(dir, 'pkg', '__init__.kyn'), 'pass');
    fs.writeFileSync(path.join(dir, 'pkg', 'child.kyn'), 'import missing_dependency');
    let output = '';
    run('try:\n    from pkg import child\nexcept ModuleNotFoundError:\n    print("dependency")', {
      filename: path.join(dir, 'main.kyn'), stdout: text => { output += text; },
    });
    assert.equal(output, 'dependency\n');
  } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
