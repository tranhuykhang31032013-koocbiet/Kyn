import test from 'node:test';
import assert from 'node:assert/strict';
import { run, parse, compile, Snapshot, createRuntime } from '../index.mjs';

function execute(source) {
  let output = '';
  const env = run(source, { stdout: text => { output += text; } });
  return { env, output };
}

test('match parenthesized patterns distinguish (a | b) from tuple patterns', () => {
  const { output } = execute(`
def classify(v):
    match v:
        case (1 | 2):
            return "one-or-two"
        case (3, 4):
            return "pair"
        case (5,):
            return "single"
        case ():
            return "empty"
        case _:
            return "other"

print(classify(1), classify(2), classify((3, 4)), classify((5,)), classify(()), classify(9))
`);
  assert.equal(output, 'one-or-two one-or-two pair single empty other\n');
});

test('parser preserves parameter and return annotations for @wasm float functions', () => {
  const ast = parse(`
@wasm
def scale(x: float, factor: float = 2.0) -> float:
    return x * factor
`);
  const fn = ast.body[0];
  assert.equal(fn.type, 'Function');
  assert.equal(fn.params[0].annotation?.name, 'float');
  assert.equal(fn.params[1].annotation?.name, 'float');
  assert.equal(fn.returnAnnotation?.name, 'float');

  const { output } = execute(`
@wasm
def scale(x: float, factor: float = 2.5) -> float:
    return x * factor

print(scale(4.0))
`);
  assert.equal(output, '10.0\n');
});

test('starred unpacking works in list, tuple, and set literals and yield from works as expression', () => {
  const { output } = execute(`
a = [1, 2]
print([0, *a, 3])
print((0, *a, 3))
s = {0, *a, 3}
print(len(s), 2 in s)

def inner():
    yield 10
    yield 20

def outer():
    res = yield from inner()
    yield res

print(list(outer()))
`);
  assert.equal(output, '[0, 1, 2, 3]\n(0, 1, 2, 3)\n4 True\n[10, 20, None]\n');
});

test('generator supports yield inside try/finally and with, and gen.throw() caught by try/except', () => {
  const { output } = execute(`
events = []
class CM:
    def __enter__(self):
        events.append("enter")
        return "ctx"
    def __exit__(self, exc_type, exc_val, exc_tb):
        events.append("exit")
        return False

def gen_with():
    try:
        with CM() as c:
            yield c
            yield "after"
    finally:
        events.append("finally")

print(list(gen_with()), events)

def gen_throw():
    try:
        yield 1
        yield 2
    except ValueError as e:
        yield "caught:" + str(e)
    yield "done"

g = gen_throw()
print(next(g))
print(g.throw(ValueError("boom")))
print(next(g))
`);
  assert.equal(
    output,
    "['ctx', 'after'] ['enter', 'exit', 'finally']\n1\ncaught:boom\ndone\n"
  );

  assert.throws(() => execute(`
def g():
    yield 1
gen = g()
next(gen)
gen.throw(RuntimeError("uncaught"))
`), /uncaught/u);
});

test('collections Counter, defaultdict, and deque behave as proper Pythonic types', () => {
  const { output } = execute(`
from collections import Counter, defaultdict, deque

c = Counter(["kyn", "vm", "kyn", "wasm"])
print(str(c))
print(sorted(c.keys()))
print(c.get("kyn"), c["missing"])
print(c.most_common(1))

c_num = Counter([1, 1.0, (2, 3), (2, 3)])
print(c_num[1], c_num[(2, 3)])

d = defaultdict(list)
d["items"].append(42)
print(len(d), list(d.keys()), d["items"])

dq = deque([1, 2, 3])
dq.appendleft(0)
dq.append(4)
print(len(dq), dq[0], dq[-1])
print(dq.popleft(), dq.pop(), list(dq))
dq.rotate(1)
print(list(dq))
dq.clear()
print(len(dq))
`);
  assert.equal(
    output,
    "Counter({'kyn': 2, 'vm': 1, 'wasm': 1})\n['kyn', 'vm', 'wasm']\n2 0\n[('kyn', 2)]\n2 2\n1 ['items'] [42]\n5 0 4\n0 4 [1, 2, 3]\n[3, 1, 2]\n0\n"
  );
});

test('snapshot preserves generator _savedFrames when paused inside try/finally', () => {
  const source = `
log = []
def gen():
    try:
        yield "first"
        yield "second"
    finally:
        log.append("cleaned")

g = gen()
a = next(g)
suspend("paused")
b = next(g)
c = list(g)
print(a, b, c, log)
`;
  const chunk = compile(source, '<gen-snap>');
  const rt1 = createRuntime({ stdout: () => {} });
  rt1.vm.run(chunk);
  assert.equal(rt1.vm.isSuspended, true);

  const raw = Snapshot.serialize(rt1.vm.freeze());
  const snap = Snapshot.deserialize(raw);

  let resumedOut = '';
  const rt2 = createRuntime({ stdout: text => { resumedOut += text; } });
  rt2.vm.resume(snap, null, { chunk });
  assert.equal(resumedOut, "first second [] ['cleaned']\n");
});
