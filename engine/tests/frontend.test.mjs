import test from 'node:test';
import assert from 'node:assert/strict';
import { parse, Parser } from '../parser.mjs';
import { compile, Compiler, disassemble } from '../compiler.mjs';
import { KynError } from '../diagnostics.mjs';
import { OPCODES, BYTECODE_VERSION } from '../protocol.mjs';

// Deliberately small stack-contract oracle, independent of the production VM.
// It tests emitted evaluation order and branch/stack balance, not VM features.
function linear(code, initial = {}) {
  const env = new Map(Object.entries(initial));
  const stack = [];
  const truth = value => value !== null && value !== false && value !== 0n && value !== 0 && value !== '' && !(Array.isArray(value) && !value.length);
  const binary = (op, a, b) => {
    switch (op) {
      case '+': return a + b;
      case '-': return a - b;
      case '*': return a * b;
      case '**': return typeof b === 'bigint' && b < 0n ? Number(a) ** Number(b) : a ** b;
      case '%': return a % b;
      default: throw new Error(`Oracle does not support BINARY ${op}`);
    }
  };
  const compare = (op, a, b) => {
    switch (op) {
      case '==': case 'is': return a === b;
      case '!=': case 'is not': return a !== b;
      case '<': return a < b;
      case '<=': return a <= b;
      case '>': return a > b;
      case '>=': return a >= b;
      case 'in': return b.includes(a);
      case 'not in': return !b.includes(a);
      default: throw new Error(`Oracle does not support COMPARE ${op}`);
    }
  };
  let pc = 0;
  let steps = 0;
  while (pc < code.instructions.length) {
    assert.ok(++steps < 10000, 'oracle execution terminates');
    const { op, arg } = code.instructions[pc++];
    switch (op) {
      case 'CONST': stack.push(arg); break;
      case 'LOAD': assert.ok(env.has(arg), `LOAD ${arg} exists`); stack.push(env.get(arg)); break;
      case 'STORE': case 'DECLARE_CONST': env.set(arg, stack.pop()); break;
      case 'DELETE': env.delete(arg); break;
      case 'POP': assert.ok(stack.length); stack.pop(); break;
      case 'DUP': assert.ok(stack.length); stack.push(stack.at(-1)); break;
      case 'ROT2': { const b = stack.pop(); const a = stack.pop(); stack.push(b, a); break; }
      case 'BINARY': case 'INPLACE': { const b = stack.pop(); const a = stack.pop(); stack.push(binary(arg, a, b)); break; }
      case 'UNARY': {
        const value = stack.pop();
        stack.push(arg === '-' ? -value : arg === '+' ? value : arg === '~' ? ~value : !truth(value));
        break;
      }
      case 'COMPARE': { const b = stack.pop(); const a = stack.pop(); stack.push(compare(arg, a, b)); break; }
      case 'JUMP': pc = arg; break;
      case 'JUMP_IF_FALSE': if (!truth(stack.pop())) pc = arg; break;
      case 'JUMP_IF_TRUE': if (truth(stack.pop())) pc = arg; break;
      case 'JUMP_IF_NOT_NULL': if (stack.pop() !== null) pc = arg; break;
      case 'CALL': {
        assert.ok(arg.every(spec => spec.kind === 'positional'));
        const args = stack.splice(stack.length - arg.length);
        const callee = stack.pop();
        stack.push(callee(...args));
        break;
      }
      case 'BUILD_LIST': case 'BUILD_TUPLE': stack.push(stack.splice(stack.length - arg)); break;
      case 'GET_ATTR': { const target = stack.pop(); stack.push(arg.optional && target === null ? null : target[arg.name]); break; }
      case 'SET_ATTR': { const value = stack.pop(); stack.pop()[arg] = value; break; }
      case 'GET_ITEM': { const index = stack.pop(); const target = stack.pop(); stack.push(target[index]); break; }
      case 'SET_ITEM': { const value = stack.pop(); const index = stack.pop(); stack.pop()[index] = value; break; }
      case 'UNPACK': {
        const elements = Array.from(stack.pop());
        assert.equal(elements.length, arg);
        stack.push(...elements.reverse());
        break;
      }
      case 'ITER': stack.push(stack.pop()[Symbol.iterator]()); break;
      case 'FOR_NEXT': {
        const next = stack.at(-1).next();
        if (next.done) { stack.pop(); pc = arg; } else stack.push(next.value);
        break;
      }
      case 'ASSERT': {
        const message = arg ? stack.pop() : 'assertion failed';
        assert.ok(truth(stack.pop()), message);
        break;
      }
      case 'HALT': assert.equal(stack.length, 0, 'module stack is balanced'); return env;
      default: throw new Error(`Oracle does not support ${op}`);
    }
  }
  assert.fail('module has HALT');
}

function expression(source) { return parse(source).body[0].value; }
function syntaxError(source, pattern = /./u) {
  assert.throws(() => compile(source, 'bad.kyn'), error => {
    assert.ok(error instanceof KynError);
    assert.match(error.message, pattern);
    assert.equal(error.span.filename, 'bad.kyn');
    assert.ok(error.span.line > 0 && error.span.column > 0);
    return true;
  });
}

function validateChunks(code) {
  assert.equal(code.version, BYTECODE_VERSION);
  assert.ok(Array.isArray(code.instructions));
  for (const instruction of code.instructions) {
    assert.ok(OPCODES.includes(instruction.op), instruction.op);
    assert.ok(Object.hasOwn(instruction, 'arg'));
    assert.ok(Object.hasOwn(instruction, 'span'));
    if (instruction.op.startsWith('JUMP') || instruction.op === 'FOR_NEXT') {
      assert.ok(Number.isInteger(instruction.arg));
      assert.ok(instruction.arg >= 0 && instruction.arg < code.instructions.length);
    }
    const visit = value => {
      if (!value || typeof value !== 'object') return;
      if (Array.isArray(value.instructions)) { validateChunks(value); return; }
      Object.values(value).forEach(visit);
    };
    visit(instruction.arg);
  }
}

test('frontend exports compile current-version stack bytecode with source spans', () => {
  assert.equal(new Parser('').parse().type, 'Module');
  const code = new Compiler('sample.kyn').compile('x = 12345678901234567890');
  assert.equal(code.name, '<module>');
  assert.equal(code.filename, 'sample.kyn');
  assert.deepEqual(code.instructions.map(item => item.op), ['CONST', 'STORE', 'HALT']);
  assert.equal(code.instructions[0].arg, 12345678901234567890n);
  assert.equal(code.instructions[0].span.filename, 'sample.kyn');
  assert.match(disassemble(code), /CONST "12345678901234567890n"/u);
  assert.deepEqual(compile('').instructions.map(item => item.op), ['HALT']);
});

test('power binds above unary and associates right, including negative exponent', () => {
  const unary = expression('-2 ** 2');
  assert.equal(unary.type, 'Unary');
  assert.equal(unary.operand.op, '**');
  const power = expression('2 ** -2');
  assert.equal(power.op, '**');
  assert.equal(power.right.type, 'Unary');
  assert.equal(expression('2 ** 3 ** 2').right.op, '**');
  assert.equal(expression('not a == b').operand.type, 'Compare');
  const env = linear(compile('a = -2 ** 2\nb = 2 ** -2\nc = 2 ** 3 ** 2'));
  assert.equal(env.get('a'), -4n);
  assert.equal(env.get('b'), 0.25);
  assert.equal(env.get('c'), 512n);
});

test('boolean and coalescing operators short-circuit and preserve operands', () => {
  let calls = 0;
  const code = compile(`a = False and boom()
b = True or boom()
c = 0 ?? boom()
d = "" ?? boom()
e = None ?? count()
f = 4 and 9
g = 0 or 8
h = 0 and boom()
i = None ?? None ?? 7
`);
  const env = linear(code, { boom() { assert.fail('short-circuited expression executes'); }, count() { calls++; return 5n; } });
  assert.equal(calls, 1);
  assert.deepEqual(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'].map(name => env.get(name)), [false, true, 0n, '', 5n, 9n, 8n, 0n, 7n]);
  assert.ok(code.instructions.some(item => item.op === 'JUMP_IF_NOT_NULL'));
});

test('comparison chains evaluate each middle once and skip later operands', () => {
  const calls = [];
  const env = linear(compile('yes = first() < middle() <= last()\nno = middle() < first() < boom()'), {
    first() { calls.push('first'); return 1n; }, middle() { calls.push('middle'); return 2n; },
    last() { calls.push('last'); return 3n; }, boom() { assert.fail('failed comparison must skip later operands'); },
  });
  assert.equal(env.get('yes'), true);
  assert.equal(env.get('no'), false);
  assert.deepEqual(calls, ['first', 'middle', 'last', 'middle', 'first']);
  assert.ok([...env.keys()].every(name => !name.startsWith('\u0000')));
  assert.deepEqual(expression('a is not b not in c').operators, ['is not', 'not in']);
});

test('indented and one-line suites and printing parse', () => {
  const code = compile(`x = 0
if True: x = 1; x += 2
else:
    x = 100
print(x)
`);
  const output = [];
  const env = linear(code, { print(value) { output.push(value); return null; } });
  assert.equal(env.get('x'), 3n);
  assert.deepEqual(output, [3n]);
  assert.equal(parse('if False: pass\nelif True: pass\nelse: pass').body[0].branches.length, 2);
});

test('assignment/unpacking and augmented lvalues have single evaluation', () => {
  let targetCalls = 0;
  let indexCalls = 0;
  let rhsCalls = 0;
  const list = [2n];
  const object = { value: 1n, nullable: null };
  const env = linear(compile(`a, (b, c) = [1, [2, 3]]
d = e = 5
get()[index()] += rhs()
obj.value *= 4
obj.nullable ??= rhs()
obj.value ??= boom()
get()[index()] ??= boom()
`), {
    get() { targetCalls++; return list; }, index() { indexCalls++; return 0n; }, rhs() { rhsCalls++; return 3n; },
    obj: object, boom() { assert.fail('nonnull ??= must skip its rhs'); },
  });
  assert.deepEqual(['a', 'b', 'c', 'd', 'e'].map(name => env.get(name)), [1n, 2n, 3n, 5n, 5n]);
  assert.equal(targetCalls, 2);
  assert.equal(indexCalls, 2);
  assert.equal(rhsCalls, 2);
  assert.deepEqual(list, [5n]);
  assert.deepEqual(object, { value: 4n, nullable: 3n });
  assert.ok([...env.keys()].every(name => !name.startsWith('\u0000')));
});

test('for/while break, continue and else keep iterators and stacks balanced', () => {
  const env = linear(compile(`total = 0
for i in [1, 2, 3, 4]:
    if i == 2: continue
    if i == 4: break
    total += i
else:
    total = 99
while total < 6:
    total += 1
else:
    total += 10
for unused in []:
    total = 100
else:
    total += 1
`));
  assert.equal(env.get('total'), 17n);
  assert.ok([...env.keys()].every(name => !name.startsWith('\u0000')));
});

test('assert message expressions are lazy', () => {
  linear(compile('assert True, boom()'), { boom() { assert.fail('successful assert evaluates its message'); } });
  let calls = 0;
  assert.throws(() => linear(compile('assert False, message()'), { message() { calls++; return 'expected failure'; } }), /expected failure/u);
  assert.equal(calls, 1);
});

test('function/lambda arguments, defaults and decorators use the agreed layout', () => {
  const code = compile(`@decorate(1)
@decorate(2)
def f(a, b=2, *rest, flag=True, **options):
    def inner(): return a + b
    return inner
f(1, *[3], flag=False, **{})
g = lambda x=1, *, y=2: x + y
`);
  const make = code.instructions.find(item => item.op === 'MAKE_FUNCTION');
  assert.deepEqual(make.arg.params, [
    { name: 'a', kind: 'positional', hasDefault: false }, { name: 'b', kind: 'positional', hasDefault: true },
    { name: 'rest', kind: 'vararg', hasDefault: false }, { name: 'flag', kind: 'keyword', hasDefault: true },
    { name: 'options', kind: 'kwarg', hasDefault: false },
  ]);
  const call = code.instructions.find(item => item.op === 'CALL' && item.arg.length === 4);
  assert.deepEqual(call.arg, [{ kind: 'positional' }, { kind: 'star' }, { kind: 'keyword', name: 'flag' }, { kind: 'kwstar' }]);
  assert.equal(make.arg.code.instructions.at(-1).op, 'RETURN');
  assert.match(disassemble(code), /inner/u);
  validateChunks(code);
});

test('containers, slices, optional access, ranges and pipeline retain syntax', () => {
  const code = compile(`a = (1,)
b = {1, 2}
c = {"x": [1, 2]}
d = c?["x"]?.size ?? 3
e = c["x"][::-1]
f = 1..=3 |> list
`);
  assert.ok(code.instructions.some(item => item.op === 'GET_ITEM' && item.arg?.optional));
  assert.ok(code.instructions.some(item => item.op === 'GET_ATTR' && item.arg.optional));
  assert.ok(code.instructions.some(item => item.op === 'GET_SLICE'));
  assert.deepEqual(code.instructions.filter(item => item.op === 'BINARY').map(item => item.arg), ['..=', '|>']);
  assert.equal(expression('1 + 2..4 * 3').op, '..');
  validateChunks(code);
});

test('multi-clause list, set and dictionary comprehensions contain expression chunks', () => {
  const code = compile(`a = [(x, y) for x in xs or [] if x > 0 for y in ys if y]
b = {x for x in xs}
c = {a: b for (a, b) in pairs}
`);
  const comps = code.instructions.filter(item => item.op === 'COMPREHENSION').map(item => item.arg);
  assert.deepEqual(comps.map(item => item.kind), ['list', 'set', 'dict']);
  assert.equal(comps[0].clauses.length, 2);
  assert.deepEqual(comps[2].clauses[0].target, ['a', 'b']);
  assert.equal(comps[0].element.instructions.at(-1).op, 'RETURN');
  assert.equal(comps[2].key.instructions.at(-1).op, 'RETURN');
  validateChunks(code);
});

test('fstrings parse escaped braces, expression fields, conversions and literal specs', () => {
  const code = compile(`x = f"{{x}}={value!r:>10} / {1 + 2}"
y = "prefix " f"{value!s}" " suffix"
z = rf"\\n{value}"
a = f"\\\\n{value}"
`);
  const formats = code.instructions.filter(item => item.op === 'FORMAT').map(item => item.arg);
  assert.deepEqual(formats[0][0], { text: '{x}=' });
  assert.equal(formats[0][1].conversion, 'r');
  assert.equal(formats[0][1].spec, '>10');
  assert.equal(formats[0][1].code.instructions[0].span.filename, '<string>');
  assert.equal(formats[0][1].code.instructions[0].span.column, 14);
  assert.deepEqual(formats[1][0], { text: 'prefix ' });
  assert.deepEqual(formats[1].at(-1), { text: ' suffix' });
  assert.deepEqual(formats[2][0], { text: '\\n' });
  assert.deepEqual(formats[3][0], { text: '\\n' });
  validateChunks(code);
});

test('classes, imports, try/with, const and defer use only protocol instructions', () => {
  const code = compile(`import math as m, json
from helper import f as g, x
const a, b = [1, 2]
@dec
class Child(Base):
    def set(self, value): self.value = value
    def get(self): return self.value
def work():
    defer cleanup()
    with manager() as resource:
        try:
            assert resource
            raise ValueError("bad") from None
        except (ValueError, TypeError) as error:
            return error
        else:
            pass
        finally:
            cleanup()
`);
  const imports = code.instructions.filter(item => item.op === 'IMPORT').map(item => item.arg);
  assert.deepEqual(imports[0], { module: 'math', names: null, alias: 'm' });
  assert.deepEqual(imports[2], { module: 'helper', level: 0, names: [{ name: 'f', alias: 'g' }, { name: 'x', alias: null }], alias: null });
  assert.equal(code.instructions.filter(item => item.op === 'DECLARE_CONST').length, 2);
  assert.equal(code.instructions.find(item => item.op === 'BUILD_CLASS').arg.baseCount, 1);
  validateChunks(code);
});

test('structured break/continue are relayed without inventing VM opcodes', () => {
  const code = compile(`for x in xs:
    try:
        if x: break
        continue
    except ValueError:
        pass
    else:
        fail()
    finally:
        cleanup()
else:
    done()
`);
  const guard = code.instructions.find(item => item.op === 'TRY').arg;
  const structured = guard.body.instructions.find(item => item.op === 'TRY').arg;
  const hasSignalStore = value => {
    if (!value || typeof value !== 'object') return false;
    if (value.op === 'STORE' && value.arg.startsWith('\u0000kyn:control-kind:')) return true;
    return Object.values(value).some(hasSignalStore);
  };
  assert.ok(hasSignalStore(structured.body));
  assert.ok(structured.elseCode.instructions.some(item => item.op === 'JUMP_IF_FALSE'));
  assert.equal(structured.finallyCode.instructions.at(-1).op, 'HALT');
  validateChunks(code);
});

test('global and nonlocal writes resolve in a prepass even inside nested blocks', () => {
  const code = compile(`x = 1
def outer():
    n = 2
    def inner():
        if True:
            nonlocal n
            global x
        n += 1
        x = 4
        return n
    return inner
`);
  const outer = code.instructions.find(item => item.op === 'MAKE_FUNCTION' && item.arg.name === 'outer').arg.code;
  const inner = outer.instructions.find(item => item.op === 'MAKE_FUNCTION' && item.arg.name === 'inner').arg.code;
  assert.ok(inner.instructions.some(item => item.op === 'STORE_NONLOCAL' && item.arg === 'n'));
  assert.ok(inner.instructions.some(item => item.op === 'STORE_GLOBAL' && item.arg === 'x'));
});

test('production VM executes structured loop control and all nested finally cleanup', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`log = []
for i in [0, 1, 2, 3]:
    try:
        if i == 1: continue
        if i == 2: break
        log.append(i)
    except ValueError:
        pass
    else:
        log.append("else")
    finally:
        try:
            log.append("first")
        finally:
            log.append("second")
        log.append("last")
else:
    log.append("loop-else")
print(log)
`, { stdout(text) { output += text; } });
  assert.equal(output, "[0, 'else', 'first', 'second', 'last', 'first', 'second', 'last', 'first', 'second', 'last']\n");
});

test('production VM preserves finally overrides of returns, exceptions and loop control', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`log = []
def return_then_break():
    for i in [1]:
        try:
            return 7
        finally:
            break
    return 9
def error_then_return():
    try:
        raise ValueError("old")
    finally:
        return 11
for i in [1, 2]:
    try:
        raise ValueError("suppressed")
    finally:
        continue
else:
    log.append("continued")
for i in [1, 2]:
    try:
        try:
            break
        finally:
            raise ValueError("cancel break")
    except ValueError:
        log.append(i)
    log.append("after")
def skip_else():
    try:
        return 3
    except ValueError:
        pass
    else:
        log.append("wrong else")
    finally:
        log.append("return finally")
print(return_then_break(), error_then_return(), skip_else(), log)
`, { stdout(text) { output += text; } });
  assert.equal(output, "9 11 3 ['continued', 1, 'after', 2, 'after', 'return finally']\n");
});

test('production VM clears a pending return when context cleanup raises', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`class Manager:
    def __enter__(self): return self
    def __exit__(self, kind, error, tb): raise ValueError("cleanup")
def f():
    try:
        with Manager():
            return 7
    except ValueError:
        pass
    return 9
print(f())
`, { stdout(text) { output += text; } });
  assert.equal(output, '9\n');
});

test('module-captured global reads bypass shadowing enclosing locals', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`x = 5
def outer():
    x = 100
    def inner():
        global x
        return x
    return inner
def declaring():
    global x
    return lambda: x
def increment():
    global x
    x += 1
print(outer()(), declaring()())
increment()
print(outer()(), x)
`, { stdout(text) { output += text; } });
  assert.equal(output, '5 5\n6 6\n');
});

test('scoped imports, context targets and exception aliases honor global/nonlocal writes', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`m = None
resource = None
error = None
class Manager:
    def __init__(self, value): self.value = value
    def __enter__(self): return self
    def __exit__(self, kind, error, tb): return False
def use():
    global m, resource, error
    import math as m
    with Manager(2) as resource, Manager(resource.value + 1) as other:
        total = resource.value + other.value
    try:
        raise ValueError("named")
    except ValueError as error:
        text = str(error)
    return (total, text, m.sqrt(9))
print(use())
try:
    print(error)
except NameError:
    print("deleted")
x = [1, 2, 3]
def comp():
    global x
    return [x * 2 for x in x]
print(comp(), x)
`, { stdout(text) { output += text; } });
  assert.match(output, /\(5, 'named', 3(?:\.0)?\)\ndeleted\n\[2, 4, 6\] \[1, 2, 3\]\n/u);
});

test('local cells never fall back to outer bindings before assignment or after deletion', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`x = 99
def unbound():
    if False: x = 1
    return x
def deleted(x):
    del x
    return x
def empty_closure():
    if False: x = 1
    def get(): return x
    return get
def initialized_nonlocal():
    if False: n = 1
    def set():
        nonlocal n
        n = 7
    def get(): return n
    set()
    return get()
def constants():
    const value = 2
    return value
for f in [unbound, lambda: deleted(1), empty_closure()]:
    try:
        f()
    except NameError:
        print("unbound")
print(initialized_nonlocal(), x, constants())
`, { stdout(text) { output += text; } });
  assert.equal(output, 'unbound\nunbound\nunbound\n7 99 2\n');
});

test('decorator/default evaluation order and fstring execution use native bytecode', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`log = []
def decorator(n):
    log.append(n)
    def apply(f):
        log.append(n + 10)
        return f
    return apply
def default():
    log.append(3)
    return 5
@decorator(1)
@decorator(2)
def f(x=default(), *, y=2): return x + y
print(f(), f(y=4), log)
s = f"{{ok}} {f():04d} {'x'!r}"
print(s)
`, { stdout(text) { output += text; } });
  assert.equal(output, "7 9 [1, 2, 3, 12, 11]\n{ok} 0007 'x'\n");
});

test('matrix operators and contextual khác identifiers coexist with else clauses', async () => {
  const { run } = await import('../index.mjs');
  let output = '';
  run(`class Box:
    def __init__(self, value): self.value = value
    def __matmul__(self, khác): return self.value + khác
a = Box(4)
b = a @ 3
a @= 2
khác = 1
if False: pass
khác = 2
if False: pass
khác: khác = 3
def echo(khác): return f"{khác}"
print(b, a, echo(khác=8), khác)
`, { stdout(text) { output += text; } });
  assert.equal(output, '7 6 8 3\n');
  assert.equal(expression('a + b @ c ** d').right.op, '@');
});

test('scope-invalid control statements are rejected before execution', () => {
  for (const source of [
    'return 1', 'break', 'continue', 'if True: return 1', 'nonlocal x',
    'def f():\n    nonlocal missing\n', 'def f(x):\n    global x\n',
    'def f():\n    global x\n    nonlocal x\n',
    'for x in []:\n    def f():\n        break\n',
    'def f():\n    class C:\n        return 1\n',
    'while False: pass\nelse: continue\n',
    'def f():\n    x = 1\n    global x\n',
    'def f():\n    print(x)\n    global x\n',
    'def outer():\n    x = 1\n    def inner():\n        x = 2\n        nonlocal x\n',
    'def f(): from helper import *',
  ]) syntaxError(source);
});

test('duplicate parameters, invalid argument ordering and malformed blocks are syntax errors', () => {
  for (const source of [
    'def f(x, x): pass', 'def f(x=1, y): pass', 'def f(*args=1): pass', 'def f(**kw, x): pass',
    'def f(*): pass', 'def f(*, **kw): pass', 'def f(*a, *b): pass',
    'f(a=1, a=2)', 'f(a=1, 2)', 'f(**kw, *args)', 'f(**kw, 2)',
    'if True\n    pass', 'if True:\npass', 'elif True: pass', 'try: pass',
    'try: pass\nelse: pass\nfinally: pass', 'try: pass\nexcept: pass\nexcept ValueError: pass',
    '1 = x', 'a + b = 2', 'a?.x = 2', 'a?[0] = 2', 'a, b += [1, 2]',
    'const a, a = [1, 2]', 'const obj.x = 2', 'a = (1 + )', 'f(,)', 'x = 1 + not False', 'x = 1 + lambda: 2',
    'x = f"{}"', 'x = f"}"', 'x = f"{x!a}"', 'x = f"{x:{width}}"',
  ]) syntaxError(source);
});

test('unsupported features fail explicitly with clear diagnostics', () => {
  for (const source of [
    'x = [*xs]', 'x = {**kw}',
    'with manager() as (a, b): pass',
  ]) syntaxError(source, /Chưa hỗ trợ|chưa hỗ trợ|hiện chỉ hỗ trợ|Giao thức|not supported|Unsupported|Protocol/iu);
});
