import test from 'node:test';
import assert from 'node:assert/strict';
import { run } from '../index.mjs';

function execute(source) {
  let output = '';
  const env = run(source, { stdout: text => { output += text; } });
  return { env, output };
}

test('generator supports yield, send, close, throw and typeName', () => {
  const { output } = execute(`
def count_up(n):
    i = 0
    while i < n:
        yield i
        i += 1

g = count_up(3)
print(type(g).__name__, list(g))
`);
  assert.equal(output, 'generator [0, 1, 2]\n');

  assert.throws(() => execute(`
def gen():
    yield 1
g = gen()
g.send(42)
`), /non-None|TypeError/u);

  const { output: closeOut } = execute(`
def gen():
    yield 1
    yield 2
g = gen()
x = next(g)
g.close()
print(x)
`);
  assert.equal(closeOut, '1\n');
});

test('async coroutine reports coroutine type and rejects non-awaitable await', () => {
  const { output } = execute(`
async def ping():
    return 42

c = ping()
print(type(c).__name__, await c)
`);
  assert.equal(output, 'coroutine 42\n');

  assert.throws(() => execute(`
async def bad():
    return await 123
await bad()
`), /TypeError|await/u);
});


test('generator expression, yield expression, starred unpacking, annotations, comma format, asyncio.gather and soft keywords', () => {
  const { output } = execute(`
import re, asyncio, collections, random, datetime, dataclasses

g = (x * 2 for x in range(5) if x % 2 == 0)
print(list(g))

def echo():
    x = yield "ready"
    yield x * 10
e = echo()
print(next(e), e.send(7))

a, *b, c = [1, 2, 3, 4, 5]
print(a, b, c)

val: int = 1234567
def add(x: int, y: int = 2) -> int:
    return x + y
print(add(val), f"{val:,}")

async def work(n):
    return n * 2
async def main():
    return await asyncio.gather(work(3), work(4))
print(asyncio.run(main()))

def trim_last(ds):
    return ds[:-1]
def match(x):
    return x + 1
m = re.match(r"(\\d+)", "987abc")
print(trim_last([1, 2, 3]), match(5), m.group(1))

random.seed(42)
cnt = collections.Counter(["a", "b", "a"])
d = datetime.date(2026, 12, 3)
print(cnt.most_common(1), random.randint(1, 100), d.isoformat())
`);
  assert.equal(
    output,
    "[0, 4, 8]\nready 70\n1 [2, 3, 4] 5\n1234569 1,234,567\n[6, 8]\n[1, 2] 6 987\n[('a', 2)] 61 2026-12-03\n",
  );
});
