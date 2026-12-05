import test from 'node:test';
import assert from 'node:assert/strict';
import { compile, createRuntime, optimizeBytecode, serializeArtifact, deserializeArtifact } from '../index.mjs';

function execute(code) {
  let output = '';
  const runtime = createRuntime({ stdout: text => { output += text; } });
  const env = runtime.runBytecode(code);
  return { output, env };
}

test('bytecode optimizer folds scalars without mutating original', () => {
  const original = compile('x = (2 + 3) * 4\nprint(x)');
  const before = serializeArtifact(original);
  const optimized = optimizeBytecode(original);
  assert.ok(optimized.stats.foldedExpressions >= 2);
  assert.equal(execute(optimized.code).output, '20\n');
  assert.equal(serializeArtifact(original), before);
  assert.equal(execute(deserializeArtifact(serializeArtifact(optimized.code))).output, '20\n');
});

test('optimized control flow and function defaults preserve semantics', () => {
  const source = `def f(x=2 + 3):
    if x < 10:
        return x + (2 * 3)
    return 9
n = 0
for i in range(3):
    n += f()
print(n)
`;
  const code = compile(source);
  assert.equal(execute(optimizeBytecode(code).code).output, execute(code).output);
});

test('optimizer never evaluates dead exceptions or folds side effects', () => {
  const code = compile('if False:\n    x = 1 / 0\nprint("ok")');
  assert.equal(execute(optimizeBytecode(code).code).output, 'ok\n');
  assert.throws(() => execute(optimizeBytecode(compile('x = 1 / 0')).code), /zero|0/u);
});


test('peephole optimizer eliminates redundant CONST+POP, STORE+LOAD and collapses JUMP chains', () => {
  const manual = {
    version: 2,
    name: '<peephole>',
    filename: '<peephole>',
    instructions: [
      { op: 'CONST', arg: 42, span: null },
      { op: 'POP', arg: null, span: null },
      { op: 'CONST', arg: 7, span: null },
      { op: 'STORE', arg: 'x', span: null },
      { op: 'LOAD', arg: 'x', span: null },
      { op: 'JUMP', arg: 6, span: null },
      { op: 'JUMP', arg: 7, span: null },
      { op: 'RETURN', arg: null, span: null },
    ],
  };
  const { code, stats } = optimizeBytecode(manual);
  assert.ok(stats.peepholeRemoved >= 3);
  assert.equal(code.instructions.some((i) => i.op === 'POP'), false);
  assert.equal(code.instructions.some((i) => i.op === 'DUP'), true);
  assert.equal(code.instructions.at(-1).op, 'RETURN');
});

test('optimizer folds constant comparisons, null coalescing, and inverts not+jump', () => {
  const src = `if 2 < 5:
    a = None ?? 99
else:
    a = 0
b = 10 ?? 20
x = True
if not x:
    c = 1
else:
    c = 2
print(a, b, c)
`;
  const compiled = compile(src);
  const { code, stats } = optimizeBytecode(compiled);
  assert.ok(stats.foldedComparisons >= 1);
  assert.ok(stats.simplifiedBranches >= 2);
  assert.equal(execute(code).output, '99 10 2\n');
});

test('diagnostics render multi-line context frame and automatic error-code tip', async () => {
  const { formatDiagnostic, KynError, setLocale } = await import('../index.mjs');
  setLocale('en');
  const src = 'alpha = 1\nbeta = alpah + 2\ngamma = 3\n';
  const err = new KynError('NameError', "name 'alpah' is not defined", {
    filename: 'app.kyn', line: 2, column: 8, endLine: 2, endColumn: 13,
  });
  const out = formatDiagnostic(err, src, { color: false });
  assert.match(out, /app\.kyn:2:8 \[NameError\]/);
  assert.match(out, /1 \| alpha = 1/);
  assert.match(out, /2 \| beta = alpah \+ 2/);
  assert.match(out, /\^\^\^\^\^/);
  assert.match(out, /3 \| gamma = 3/);
  assert.match(out, /Hint: 'alpha'/);
  assert.match(out, /Tip:/);
});

test('peephole eliminates self-assignment LOAD+STORE and fallthrough conditional jumps', () => {
  const manual = {
    version: 2,
    name: '<peephole2>',
    filename: '<peephole2>',
    instructions: [
      { op: 'CONST', arg: 10, span: null },
      { op: 'STORE', arg: 'x', span: null },
      { op: 'LOAD', arg: 'x', span: null },
      { op: 'STORE', arg: 'x', span: null },
      { op: 'CONST', arg: true, span: null },
      { op: 'JUMP_IF_FALSE', arg: 6, span: null },
      { op: 'LOAD', arg: 'x', span: null },
      { op: 'RETURN', arg: null, span: null },
    ],
  };
  const { code, stats } = optimizeBytecode(manual);
  assert.ok(stats.peepholeRemoved >= 2);
  assert.equal(execute(code).env.get('x'), 10);
});
