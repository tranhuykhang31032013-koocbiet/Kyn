import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { run } from '../index.mjs';

const python = spawnSync('python', ['--version'], { encoding: 'utf8' });
const cases = [
  ['integer arithmetic', 'print(2 ** 100, -7 // 3, -7 % 3, 7 // -3, 7 % -3)'],
  ['closures', `def outer(x):
    def inner(y=2):
        return x + y
    return inner
print(outer(10)(), outer(5)(6))`],
  ['boolean short circuit', 'print([] or 7, [1] and 8, not {}, 0 or 2, False and unknown)'],
  ['slicing Unicode', 's = "a😀ệ"\nprint(s[1], s[::-1], [0,1,2,3,4][4:0:-2])'],
  ['comprehension clauses', 'print([(x,y) for x in range(3) for y in range(2) if x != y])'],
  ['default arguments evaluated once', `def f(a=[]):
    a.append(len(a))
    return a
print(f())
print(f())`],
  ['recursive function', `def fib(n):
    if n < 2:
        return n
    return fib(n-1) + fib(n-2)
print(fib(12))`],
  ['global and nonlocal reads use declared scope', `x = 1
def outer():
    x = 2
    def global_read():
        global x
        return x
    def bump():
        nonlocal x
        x += 1
        return x
    return (global_read, bump)
a, b = outer()
print(a(), b(), b(), x)`],
  ['unbound locals do not silently read globals', `x = 1
def f():
    print(x)
    x = 2
try:
    f()
except UnboundLocalError:
    print("unbound")`],
  ['comparison chains evaluate middle once', `calls = []
def f(x):
    calls.append(x)
    return x
print(f(1) < f(2) < f(3), calls)
print(f(8) < f(7) < unknown, calls)`],
  ['f-string', 'name = "Việt"\nx = 42\nprint(f"Xin chào {name}: {x}")'],
  ['keyword-only and expanded arguments', `def f(a, *args, b=7, **kwargs):
    return (a, args, b, kwargs)
print(f(1, 2, 3, b=4, c=5))`],
  ['inheritance and overriding', `class A:
    def f(self):
        return 7
class B(A):
    def f(self):
        return 9
print(A().f(), B().f())`],
  ['try else finally ordering', `log = []
try:
    log.append(1)
except ValueError:
    log.append(2)
else:
    log.append(3)
finally:
    log.append(4)
print(log)`],
];

for (const [name, source] of cases) test(`CPython differential: ${name}`, { skip: python.status !== 0 }, () => {
  const result = spawnSync('python', ['-X', 'utf8', '-c', source], { encoding: 'utf8', timeout: 10000 });
  assert.equal(result.status, 0, result.stderr);
  let actual = '';
  run(source, { stdout: value => { actual += value; } });
  assert.equal(actual.replaceAll('\r\n', '\n'), result.stdout.replaceAll('\r\n', '\n'));
});
