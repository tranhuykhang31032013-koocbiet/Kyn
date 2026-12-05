import test from 'node:test';
import assert from 'node:assert/strict';
import { run } from '../index.mjs';

function execute(source) {
  let output = '';
  const env = run(source, { stdout: text => { output += text; } });
  return { env, output };
}

test('generator supports tao_sinh alias, send, close, throw and typeName', () => {
  const { output } = execute(`
hàm đếm(n):
    i = 0
    trong khi i < n:
        tạo_sinh i
        i += 1

g = đếm(3)
in(type(g).__name__, list(g))
`);
  assert.equal(output, 'generator [0, 1, 2]\n');

  assert.throws(() => execute(`
hàm gen():
    sinh 1
g = gen()
g.send(42)
`), /non-None|TypeError/u);

  const { output: closeOut } = execute(`
hàm gen():
    sinh 1
    sinh 2
g = gen()
x = next(g)
g.close()
in(x)
`);
  assert.equal(closeOut, '1\n');
});

test('async coroutine reports coroutine type and rejects non-awaitable await', () => {
  const { output } = execute(`
bất_đồng_bộ hàm ping():
    trả về 42

c = ping()
in(type(c).__name__, chờ c)
`);
  assert.equal(output, 'coroutine 42\n');

  assert.throws(() => execute(`
bất_đồng_bộ hàm bad():
    trả về chờ 123
chờ bad()
`), /TypeError|await/u);
});


test('generator expression, yield expression, starred unpacking, annotations, comma format, asyncio.gather and soft keywords', () => {
  const { output } = execute(`
import re, asyncio, collections, random, datetime, dataclasses

g = (x * 2 for x in range(5) if x % 2 == 0)
in(list(g))

hàm echo():
    x = sinh "ready"
    sinh x * 10
e = echo()
in(next(e), e.send(7))

a, *b, c = [1, 2, 3, 4, 5]
in(a, b, c)

val: int = 1234567
hàm add(x: int, y: int = 2) -> int:
    trả về x + y
in(add(val), f"{val:,}")

bất_đồng_bộ hàm work(n):
    trả về n * 2
bất_đồng_bộ hàm main():
    trả về chờ asyncio.gather(work(3), work(4))
in(asyncio.run(main()))

hàm xóa(ds):
    trả về ds[:-1]
hàm match(x):
    trả về x + 1
m = re.match(r"(\\d+)", "987abc")
in(xóa([1, 2, 3]), match(5), m.group(1))

random.seed(42)
cnt = collections.Counter(["a", "b", "a"])
d = datetime.date(2026, 12, 3)
in(cnt.most_common(1), random.randint(1, 100), d.isoformat())
`);
  assert.equal(
    output,
    "[0, 4, 8]\nready 70\n1 [2, 3, 4] 5\n1234569 1,234,567\n[6, 8]\n[1, 2] 6 987\n[('a', 2)] 61 2026-12-03\n",
  );
});
