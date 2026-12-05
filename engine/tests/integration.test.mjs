import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { run, createRuntime, compile, serializeArtifact, deserializeArtifact, KynError } from '../index.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const cli = path.join(root, 'engine', 'cli.mjs');
function execute(source, options = {}) {
  let output = '';
  const env = run(source, { stdout: text => { output += text; }, ...options });
  return { env, output };
}

function temporary(fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kyn-engine-'));
  try { return fn(dir); } finally { fs.rmSync(dir, { recursive: true, force: true }); }
}

test('Python Vietnamese printing, arbitrary integers and math', () => {
  const { output, env } = execute('x = 2 ** 100\nin("Xin chào", x)\ny = (-7 // 3, -7 % 3)\n');
  assert.equal(output, 'Xin chào 1267650600228229401496703205376\n');
  assert.equal(env.get('x'), 2n ** 100n);
  assert.equal(execute('in(-2 ** 2, 2 ** -2)').output, '-4 0.25\n');
});

test('closures, positional/keyword/default/expanded arguments', () => {
  const source = `hàm tạo(n):
    hàm cộng(x=2, *args, **kwargs):
        trả về n + x + sum(args) + kwargs.get("b", 0)
    trả về cộng
f = tạo(10)
in(f(), f(3, *[4, 5], **{"b": 6}))
`;
  assert.equal(execute(source).output, '12 28\n');
});

test('positional-only functions and lambdas bind kwargs without collisions', () => {
  const source = 'def f(a, /, b=2, **kw):\n    return (a, b, kw)\nprint(f(1, a=9))\nprint((lambda a=4, /: a)())\ntry:\n    f(a=1)\nexcept TypeError:\n    print("positional")';
  assert.equal(execute(source).output, "(1, 2, {'a': 9})\n4\npositional\n");
  for (const invalid of ['def f(/): pass', 'def f(a, /, /): pass', 'def f(*a, /): pass', 'def f(a=1, /, b): pass']) assert.throws(() => compile(invalid));
});

test('comprehensions, unpacking and iteration do not leak local variables', () => {
  const source = `i = 99
bình_phương = [i * i cho i trong range(6) nếu i % 2 == 0]
cặp = [(x, y) cho x trong range(2) cho y trong range(2)]
bảng = {x: x * x cho x trong range(3)}
a, b = [1, 2]
in(bình_phương, i, len(cặp), bảng[2], a + b)
`;
  assert.equal(execute(source).output, '[0, 4, 16] 99 4 4 3\n');
});

test('loop break, continue and loop else have correct control flow', () => {
  const source = `x = []
cho i trong range(5):
    nếu i == 1:
        tiếp tục
    nếu i == 3:
        dừng
    x.append(i)
nếu không:
    x.append(99)
y = 0
trong khi y < 2:
    y += 1
nếu không:
    x.append(y)
in(x)
`;
  assert.equal(execute(source).output, '[0, 2, 2]\n');
});

test('Vietnamese negated filters and ternary else remain unambiguous', () => {
  assert.equal(execute('in([x cho x trong range(4) nếu không x % 2])').output, '[0, 2]\n');
  assert.equal(execute('in("a" nếu không Sai nếu không "b")').output, 'a\n');
  assert.equal(execute('in(1 nếu Đúng nếu không 2, 1 nếu Sai nếu không 2)').output, '1 2\n');
  assert.equal(execute('in(1 if not False else 2)').output, '1\n');
});

test('class instances, inherited methods and attribute assignment', () => {
  const source = `lớp BộĐếm:
    hàm __init__(self, đầu=0):
        self.giá = đầu
    hàm tăng(self):
        self.giá += 1
        trả về self.giá
lớp Con(BộĐếm):
    bỏ qua
x = Con(4)
in(x.tăng(), x.giá)
`;
  assert.equal(execute(source).output, '5 5\n');
});

test('exceptions, return/finally and deferred cleanup are not swallowed', () => {
  const source = `log = []
hàm xử_lý():
    trì_hoãn log.append("defer")
    thử:
        ném ValueError("lỗi")
    bắt ValueError như e:
        log.append("caught")
        trả về 7
    cuối cùng:
        log.append("finally")
in(xử_lý(), log)
`;
  assert.equal(execute(source).output, "7 ['caught', 'finally', 'defer']\n");
});

test('short-circuit, null coalescing, inclusive ranges and safe indexing', () => {
  const source = `a = Sai và chưa_định_nghĩa
b = Đúng hoặc chưa_định_nghĩa
x = 0 ?? 99
y = Không ?? 99
z = {"a": [1]}?["a"]?[9] ?? "rỗng"
in(a, b, x, y, z, list(1..=3))
`;
  assert.equal(execute(source).output, 'False True 0 99 rỗng [1, 2, 3]\n');
});

test('constant reassignment raises an error and pipeline calls functions', () => {
  assert.throws(() => execute('hằng x = 1\nx = 2'), /hằng|constant|Const/iu);
  assert.equal(execute('hàm gấp(x):\n    trả về x * 2\nin(5 |> gấp)\n').output, '10\n');
});

test('string code points, slices and dictionaries do not expose JS prototypes', () => {
  const { output } = execute('s = "a😀ệ"\nin(len(s), s[1], s[::-1])\nx = {"__proto__": 5, "constructor": 6}\nin(x["__proto__"], x["constructor"])\n');
  assert.equal(output, '3 😀 ệ😀a\n5 6\n');
  assert.throws(() => execute('x = [1]\nx.constructor.constructor("return process")()'));
});

test('stdlib JSON preserves integers beyond IEEE754 and Unicode', () => {
  const source = `nhập json
x = json.loads('{"n":123456789012345678901234567890,"s":"Việt"}')
in(x["n"] == 123456789012345678901234567890)
in(json.dumps(x, ensure_ascii=Sai))
`;
  const { output } = execute(source);
  assert.equal(output, 'True\n{"n":123456789012345678901234567890,"s":"Việt"}\n');
});

test('local .kyn modules use their own VM without Python fallback', () => temporary(dir => {
  fs.writeFileSync(path.join(dir, 'tiện_ích.kyn'), 'hàm nhân(x):\n    trả về x * 3\n', 'utf8');
  const result = execute('từ tiện_ích nhập nhân\nin(nhân(7))', { filename: path.join(dir, 'main.kyn') });
  assert.equal(result.output, '21\n');
  assert.throws(() => execute('nhập pathlib'), /Import|module/iu);
}));

test('module attributes stay live with their globals and protect constants', () => temporary(dir => {
  fs.writeFileSync(path.join(dir, 'counter.kyn'), 'n = 0\nhằng K = 7\ndef tick():\n    global n\n    n += 1\n    return n\n', 'utf8');
  const source = 'import counter\nprint(counter.tick(), counter.n)\ncounter.n = 10\nprint(counter.tick(), counter.n)\ntry:\n    counter.K = 8\nexcept TypeError:\n    print(counter.K)';
  assert.equal(execute(source, { filename: path.join(dir, 'main.kyn') }).output, '1 1\n11 11\n7\n');
}));

test('packages support dotted, from and relative imports with one initialization', () => temporary(dir => {
  const pkg = path.join(dir, 'gói');
  fs.mkdirSync(pkg);
  fs.writeFileSync(path.join(pkg, '__init__.kyn'), 'events = ["init"]\nfrom . import child\n', 'utf8');
  fs.writeFileSync(path.join(pkg, 'child.kyn'), 'from . import events\nevents.append("child")\nanswer = 42\n', 'utf8');
  const source = 'import gói.child\nfrom gói import child\nimport gói.child as alias\nprint(gói.child is child, child is alias, child.answer, gói.events, child.__package__)';
  assert.equal(execute(source, { filename: path.join(dir, 'main.kyn') }).output, "True True 42 ['init', 'child'] gói\n");
}));

test('namespace packages and nested relative imports resolve from the entry root', () => temporary(dir => {
  fs.mkdirSync(path.join(dir, 'pkg', 'inner'), { recursive: true });
  fs.writeFileSync(path.join(dir, 'helper.kyn'), 'n = 40\n', 'utf8');
  fs.writeFileSync(path.join(dir, 'pkg', 'base.kyn'), 'n = 2\n', 'utf8');
  fs.writeFileSync(path.join(dir, 'pkg', 'inner', 'child.kyn'), 'import helper\nfrom ..base import n\nanswer = helper.n + n\n', 'utf8');
  assert.equal(execute('import pkg.inner.child\nprint(pkg.inner.child.answer)', { filename: path.join(dir, 'main.kyn') }).output, '42\n');
  assert.equal(execute('try:\n    from . import helper\nexcept ImportError:\n    print("no package")', { filename: path.join(dir, 'main.kyn') }).output, 'no package\n');
}));

test('circular imports share partial namespaces and failed imports can be retried', () => temporary(dir => {
  fs.writeFileSync(path.join(dir, 'a.kyn'), 'early = 7\nimport b\nanswer = b.n\n', 'utf8');
  fs.writeFileSync(path.join(dir, 'b.kyn'), 'import a\nn = a.early + 1\n', 'utf8');
  assert.equal(execute('import a\nimport b\nprint(a.answer, b.n)', { filename: path.join(dir, 'main.kyn') }).output, '8 8\n');
  const runtime = createRuntime();
  const main = path.join(dir, 'main.kyn');
  fs.writeFileSync(path.join(dir, 'retry.kyn'), 'raise ValueError("broken")', 'utf8');
  runtime.run('try:\n    import retry\nexcept ValueError:\n    pass', { filename: main });
  fs.writeFileSync(path.join(dir, 'retry.kyn'), 'n = 42', 'utf8');
  assert.equal(runtime.run('import retry\nanswer = retry.n', { filename: main }).get('answer'), 42n);
}));

test('module syntax failures remain catchable language exceptions', () => temporary(dir => {
  fs.writeFileSync(path.join(dir, 'broken.kyn'), 'if :\n', 'utf8');
  assert.equal(execute('try:\n    import broken\nexcept SyntaxError:\n    print("syntax")', { filename: path.join(dir, 'main.kyn') }).output, 'syntax\n');
}));

test('runtime exceptions during module import stay catchable in the importer', () => temporary(dir => {
  fs.writeFileSync(path.join(dir, 'failing.kyn'), 'raise ValueError("module failed")', 'utf8');
  const result = execute('try:\n    import failing\nexcept ValueError:\n    print("caught")', { filename: path.join(dir, 'main.kyn') });
  assert.equal(result.output, 'caught\n');
}));

test('execution and recursion budgets produce structured errors', () => {
  assert.throws(() => execute('trong khi Đúng:\n    bỏ qua\n', { maxSteps: 100 }), /limit|ngân sách|giới hạn|opcode|bước/iu);
  assert.throws(() => execute('hàm f():\n    trả về f()\nf()', { maxFrames: 8 }), /recurs|đệ quy|giới hạn|frame/iu);
});

test('bytecode artifacts round-trip BigInt and reject invalid opcodes/version', () => {
  const source = 'x = 2 ** 100';
  const text = serializeArtifact(compile(source, 'big.kyn'), source);
  const runtime = createRuntime();
  assert.equal(runtime.runBytecode(deserializeArtifact(text)).get('x'), 2n ** 100n);
  const malformed = JSON.parse(text);
  malformed.chunk.instructions[0].op = 'EXEC_PYTHON';
  assert.throws(() => deserializeArtifact(JSON.stringify(malformed)), KynError);
  malformed.chunk.version = 999;
  assert.throws(() => deserializeArtifact(JSON.stringify(malformed)), KynError);
});

test('CLI runs UTF-8 and --check never executes including empty source', () => {
  const processResult = args => spawnSync(process.execPath, [cli, ...args], { cwd: root, encoding: 'utf8' });
  let result = processResult(['-c', 'in("Tiếng Việt")']);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stdout, 'Tiếng Việt\n');
  result = processResult(['-c', 'in("SIDE_EFFECT")', '--check']);
  assert.equal(result.status, 0, result.stderr);
  assert.doesNotMatch(result.stdout, /SIDE_EFFECT/u);
  assert.equal(processResult(['-c', '', '--check']).status, 0);
  assert.equal(processResult(['-c', 'nếu :']).status, 1);
  assert.equal(processResult(['--max-steps', '0', '-c', '']).status, 1);
});

test('REPL consumes piped lines and preserves globals, closures and constants', () => {
  const input = 'x = 1\nhàm f():\n    trả về x\n\nx = 2\nin(f())\nhằng K = 1\nK = 2\nin(K)\n:quit\n';
  const result = spawnSync(process.execPath, [cli, 'repl'], { input, encoding: 'utf8', timeout: 10_000, cwd: root });
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /\n2\n1\n/u);
  assert.match(result.stderr, /constant/u);
  assert.doesNotMatch(result.stderr, /unsettled|top-level await/u);
  const eof = spawnSync(process.execPath, [cli, 'repl'], { input: 'in("EOF")\n', encoding: 'utf8', timeout: 10_000, cwd: root });
  assert.equal(eof.status, 0, eof.stderr);
  assert.match(eof.stdout, /\nEOF\n/u);
});

test('relocated bytecode imports modules beside the artifact rather than stale source paths', () => temporary(dir => {
  const original = path.join(dir, 'original');
  const moved = path.join(dir, 'moved');
  fs.mkdirSync(original);
  fs.mkdirSync(moved);
  const source = path.join(original, 'main.kyn');
  const artifact = path.join(moved, 'main.kbc');
  fs.writeFileSync(source, 'import util\nprint(util.answer)', 'utf8');
  fs.writeFileSync(path.join(original, 'util.kyn'), 'answer = 0', 'utf8');
  fs.writeFileSync(path.join(moved, 'util.kyn'), 'answer = 42', 'utf8');
  const compiled = spawnSync(process.execPath, [cli, 'compile', source, '-o', artifact], { encoding: 'utf8' });
  assert.equal(compiled.status, 0, compiled.stderr);
  const executed = spawnSync(process.execPath, [cli, 'run', artifact], { encoding: 'utf8', cwd: root });
  assert.equal(executed.status, 0, executed.stderr);
  assert.equal(executed.stdout, '42\n');
}));

test('CLI compiles and executes independent bytecode file', () => temporary(dir => {
  const source = path.join(dir, 'hello.kyn');
  const artifact = path.join(dir, 'hello.kbc');
  fs.writeFileSync(source, 'in("độc lập", 2 ** 80)', 'utf8');
  const compiled = spawnSync(process.execPath, [cli, 'compile', source, '-o', artifact], { encoding: 'utf8' });
  assert.equal(compiled.status, 0, compiled.stderr);
  assert.equal(fs.existsSync(artifact), true);
  const executed = spawnSync(process.execPath, [cli, 'run', artifact], { encoding: 'utf8' });
  assert.equal(executed.status, 0, executed.stderr);
  assert.equal(executed.stdout, 'độc lập 1208925819614629174706176\n');
}));
