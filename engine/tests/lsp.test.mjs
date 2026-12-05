import test from 'node:test';
import assert from 'node:assert/strict';
import { KynLSP } from '../lsp.mjs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

function fixture() {
  const messages = [];
  const server = new KynLSP({ write(buffer) {
    const separator = buffer.indexOf('\r\n\r\n');
    const body = buffer.subarray(separator + 4);
    assert.equal(Number(buffer.subarray(0, separator).toString().match(/Content-Length: (\d+)/u)[1]), body.length);
    messages.push(JSON.parse(body.toString('utf8')));
  } });
  const request = (method, params = {}, id = undefined) => server.handle({ jsonrpc: '2.0', method, params, ...(id === undefined ? {} : { id }) });
  request('initialize', {}, 1);
  return { server, messages, request };
}

test('independent LSP initializes and never runs source during diagnostics', () => {
  const { messages, request } = fixture();
  assert.equal(messages[0].result.capabilities.positionEncoding, 'utf-16');
  request('textDocument/didOpen', { textDocument: { uri: 'file:///demo.kyn', version: 1, text: 'print("MUST_NOT_EXECUTE")\n' } });
  assert.deepEqual(messages.at(-1).params.diagnostics, []);
  request('textDocument/didChange', { textDocument: { uri: 'file:///demo.kyn', version: 2 }, contentChanges: [{ text: 'if :\n' }] });
  assert.equal(messages.at(-1).params.diagnostics.length, 1);
});

test('UTF-16 incremental edits and diagnostic positions after astral characters', () => {
  const { server, messages, request } = fixture();
  const uri = 'file:///unicode.kyn';
  request('textDocument/didOpen', { textDocument: { uri, version: 1, text: 'x = "😀"\n' } });
  request('textDocument/didChange', { textDocument: { uri, version: 2 }, contentChanges: [{ range: { start: { line: 0, character: 5 }, end: { line: 0, character: 7 } }, text: 'ệ' }] });
  assert.equal(server.documents.get(uri).text, 'x = "ệ"\n');
  request('textDocument/didChange', { textDocument: { uri, version: 3 }, contentChanges: [{ text: 'x = "😀" $\n' }] });
  assert.equal(messages.at(-1).params.diagnostics[0].range.start.character, 9);
});

test('LSP streams fragmented UTF-8 messages with byte Content-Length', () => {
  const { server, messages } = fixture();
  const body = Buffer.from(JSON.stringify({ jsonrpc: '2.0', method: 'textDocument/didOpen', params: { textDocument: { uri: 'file:///Việt.kyn', version: 1, text: 'x = 1' } } }), 'utf8');
  const packet = Buffer.concat([Buffer.from(`Content-Length: ${body.length}\r\n\r\n`), body]);
  for (let index = 0; index < packet.length; index += 3) server.receive(packet.subarray(index, index + 3));
  assert.equal(messages.at(-1).params.uri, 'file:///Việt.kyn');
  assert.deepEqual(messages.at(-1).params.diagnostics, []);
});

test('completion, hover and symbols use Vietnamese tokens', () => {
  const { messages, request } = fixture();
  const uri = 'file:///symbols.kyn';
  request('textDocument/didOpen', { textDocument: { uri, version: 1, text: 'def tính(x):\n    return x\n' } });
  request('textDocument/completion', { textDocument: { uri }, position: { line: 0, character: 0 } }, 2);
  assert.equal(messages.at(-1).result.items.some(item => item.label === 'return'), true);
  request('textDocument/hover', { textDocument: { uri }, position: { line: 0, character: 1 } }, 3);
  assert.match(messages.at(-1).result.contents.value, /def.*def/u);
  request('textDocument/documentSymbol', { textDocument: { uri } }, 4);
  assert.equal(messages.at(-1).result[0].name, 'tính');
});

test('CLI LSP process exchanges byte frames, diagnoses edits and exits cleanly', () => {
  const cli = fileURLToPath(new URL('../cli.mjs', import.meta.url));
  const frame = message => {
    const body = Buffer.from(JSON.stringify({ jsonrpc: '2.0', ...message }), 'utf8');
    return Buffer.concat([Buffer.from(`Content-Length: ${body.length}\r\n\r\n`), body]);
  };
  const uri = 'file:///Việt.kyn';
  const input = Buffer.concat([
    frame({ id: 1, method: 'initialize', params: {} }),
    frame({ method: 'textDocument/didOpen', params: { textDocument: { uri, version: 1, text: 'print("MUST_NOT_EXECUTE")\n' } } }),
    frame({ method: 'textDocument/didChange', params: { textDocument: { uri, version: 2 }, contentChanges: [{ text: 'if :\n' }] } }),
    frame({ id: 2, method: 'shutdown' }),
    frame({ method: 'exit' }),
  ]);
  const result = spawnSync(process.execPath, [cli, 'lsp'], { input, timeout: 10_000 });
  assert.equal(result.status, 0, result.stderr?.toString());
  assert.equal(result.stderr.length, 0);
  const messages = [];
  let data = result.stdout;
  while (data.length) {
    const separator = data.indexOf('\r\n\r\n');
    assert.ok(separator >= 0);
    const size = Number(data.subarray(0, separator).toString().match(/^Content-Length: (\d+)$/mu)[1]);
    const body = data.subarray(separator + 4, separator + 4 + size);
    assert.equal(body.length, size);
    messages.push(JSON.parse(body.toString('utf8')));
    data = data.subarray(separator + 4 + size);
  }
  assert.equal(messages.length, 4);
  assert.equal(messages[0].result.capabilities.positionEncoding, 'utf-16');
  assert.deepEqual(messages[1].params.diagnostics, []);
  assert.equal(messages[2].params.diagnostics.length, 1);
  assert.equal(messages[3].result, null);
  const abrupt = spawnSync(process.execPath, [cli, 'lsp'], { input: frame({ method: 'exit' }), timeout: 10_000 });
  assert.equal(abrupt.status, 1);
});

test('LSP rejects malformed protocol and stale document changes', () => {
  const { server, messages, request } = fixture();
  server.receive(Buffer.from('Content-Length: 99999999\r\n\r\n'));
  assert.equal(messages.at(-1).error.code, -32600);
  const uri = 'file:///version.kyn';
  request('textDocument/didOpen', { textDocument: { uri, version: 5, text: 'x = 1' } });
  request('textDocument/didChange', { textDocument: { uri, version: 4 }, contentChanges: [{ text: 'if :' }] });
  assert.equal(server.documents.get(uri).text, 'x = 1');
  request('shutdown', {}, 8);
  request('textDocument/completion', { textDocument: { uri } }, 9);
  assert.equal(messages.at(-1).error.code, -32600);
});


test('LSP supports go-to-definition, references and semanticTokens/full', () => {
  const { messages, request } = fixture();
  assert.equal(messages[0].result.capabilities.definitionProvider, true);
  assert.equal(messages[0].result.capabilities.referencesProvider, true);
  assert.ok(messages[0].result.capabilities.semanticTokensProvider);

  const uri = 'file:///nav.kyn';
  const code = [
    'class Hộp:',
    '    def __init__(self, giá_trị):',
    '        self.v = giá_trị',
    'def nhân_đôi(x):',
    '    kết_quả = x * 2',
    '    return kết_quả',
    'biến = nhân_đôi(21)',
  ].join('\n') + '\n';
  request('textDocument/didOpen', { textDocument: { uri, version: 1, text: code } });

  // Go-to-definition on nhân_đôi call at line 6, character 8
  request('textDocument/definition', { textDocument: { uri }, position: { line: 6, character: 8 } }, 10);
  const defRes = messages.at(-1).result;
  assert.ok(Array.isArray(defRes) && defRes.length === 1);
  assert.equal(defRes[0].range.start.line, 3);

  // References on kết_quả (includeDeclaration: false)
  request('textDocument/references', {
    textDocument: { uri },
    position: { line: 4, character: 5 },
    context: { includeDeclaration: false },
  }, 11);
  const refRes = messages.at(-1).result;
  assert.equal(refRes.length, 1);
  assert.equal(refRes[0].range.start.line, 5);

  // Semantic tokens full
  request('textDocument/semanticTokens/full', { textDocument: { uri } }, 12);
  const semRes = messages.at(-1).result;
  assert.ok(Array.isArray(semRes.data) && semRes.data.length > 0);
  assert.equal(semRes.data.length % 5, 0);
});

test('LSP provides completions and hover docs for v2.2 stdlib modules', () => {
  const { messages, request } = fixture();
  const uri = 'file:///stdlib_lsp.kyn';
  request('textDocument/didOpen', { textDocument: { uri, version: 1, text: 'import statistics\nimport random\n' } });
  request('textDocument/completion', { textDocument: { uri }, position: { line: 0, character: 0 } }, 20);
  const items = messages.at(-1).result.items;
  assert.ok(items.some(i => i.label === 'statistics'));
  assert.ok(items.some(i => i.label === 'functools'));
  assert.ok(items.some(i => i.label === 'random'));
  assert.ok(items.some(i => i.label === 're'));
  request('textDocument/hover', { textDocument: { uri }, position: { line: 0, character: 8 } }, 21);
  assert.match(messages.at(-1).result.contents.value, /statistics.*mean/);
});

test('LSP AST scope-aware resolves shadowed parameters, same-named locals in distinct functions, class attrs, and syntax-error fallback', () => {
  const { messages, request } = fixture();
  const uri = 'file:///scope_aware.kyn';
  const code = [
    'x = 100',
    'def alpha(x):',
    '    y = x + 1',
    '    return y',
    'def beta():',
    '    y = 200',
    '    return y',
    'class Box:',
    '    def __init__(self, val):',
    '        self.val = val',
    '    def get(self):',
    '        return self.val',
  ].join('\n') + '\n';

  request('textDocument/didOpen', { textDocument: { uri, version: 1, text: code } });

  // 1) Inside alpha: parameter `x` shadows module `x = 100` -> definition of `x` at line 2 col 8 points to line 1
  request('textDocument/definition', { textDocument: { uri }, position: { line: 2, character: 8 } }, 100);
  const defX = messages.at(-1).result;
  assert.equal(defX.length, 1);
  assert.equal(defX[0].range.start.line, 1);

  // 2) References of `y` inside alpha (line 2 col 4) must NOT include `y` in beta (lines 5-6)
  request('textDocument/references', {
    textDocument: { uri },
    position: { line: 2, character: 4 },
    context: { includeDeclaration: true },
  }, 101);
  const refsY = messages.at(-1).result;
  assert.deepEqual(refsY.map(r => r.range.start.line), [2, 3]);

  // 3) Class attribute `self.val` in Box.get (line 11, char 20) resolves to `self.val` in __init__ (line 9)
  request('textDocument/definition', { textDocument: { uri }, position: { line: 11, character: 20 } }, 102);
  const defAttr = messages.at(-1).result;
  assert.equal(defAttr.length, 1);
  assert.equal(defAttr[0].range.start.line, 9);

  // 4) Hover on shadowed parameter `x` shows parameter detail, and completion includes local `y` inside alpha
  request('textDocument/hover', { textDocument: { uri }, position: { line: 2, character: 8 } }, 103);
  assert.match(messages.at(-1).result.contents.value, /parameter x/);
  request('textDocument/completion', { textDocument: { uri }, position: { line: 3, character: 4 } }, 104);
  assert.ok(messages.at(-1).result.items.some(i => i.label === 'y' && i.detail === 'variable y'));

  // 5) Syntax error fallback: incomplete edit still returns token-scan definition without crashing
  const brokenUri = 'file:///broken.kyn';
  request('textDocument/didOpen', { textDocument: { uri: brokenUri, version: 1, text: 'def ok(z):\n    return z\nif :\n' } });
  request('textDocument/definition', { textDocument: { uri: brokenUri }, position: { line: 1, character: 11 } }, 105);
  const fallbackDef = messages.at(-1).result;
  assert.equal(fallbackDef.length, 1);
  assert.equal(fallbackDef[0].range.start.line, 0);
});

test('LSP AST scope-aware handles defaultValue, with/as, semanticTokens shadowing, and class instance inference', () => {
  const { messages, request } = fixture();
  const uri = 'file:///ast_fixes.kyn';
  const code = [
    'bar = 10',
    'def foo(a=bar):',
    '    return a',
    'def use_shadow():',
    '    foo = 2',
    '    return foo',
    'fn = lambda z=bar: z',
    'class CM:',
    '    def __enter__(self): return self',
    '    def __exit__(self, *a): return False',
    'ctx = CM()',
    'with ctx as f:',
    '    res = f',
    'class A:',
    '    def run(self): return 1',
    'class B:',
    '    def run(self): return 2',
    'b = B()',
    'b.run()',
  ].join('\n') + '\n';

  request('textDocument/didOpen', { textDocument: { uri, version: 1, text: code } });

  // 1) Default parameter bar in def foo(a=bar): (line 1, col 10) and lambda z=bar: (line 6, col 14)
  request('textDocument/definition', { textDocument: { uri }, position: { line: 1, character: 10 } }, 201);
  assert.equal(messages.at(-1).result[0].range.start.line, 0);
  request('textDocument/definition', { textDocument: { uri }, position: { line: 6, character: 14 } }, 202);
  assert.equal(messages.at(-1).result[0].range.start.line, 0);
  request('textDocument/references', { textDocument: { uri }, position: { line: 0, character: 0 }, context: { includeDeclaration: true } }, 203);
  assert.deepEqual(messages.at(-1).result.map(r => r.range.start.line), [0, 1, 6]);

  // 2) with ctx as f: -> f at line 12 col 10 resolves to as f at line 11, and ctx at line 11 col 5 resolves to line 10
  request('textDocument/definition', { textDocument: { uri }, position: { line: 12, character: 10 } }, 204);
  assert.equal(messages.at(-1).result[0].range.start.line, 11);
  request('textDocument/definition', { textDocument: { uri }, position: { line: 11, character: 5 } }, 205);
  assert.equal(messages.at(-1).result[0].range.start.line, 10);
  request('textDocument/references', { textDocument: { uri }, position: { line: 11, character: 12 }, context: { includeDeclaration: true } }, 206);
  assert.deepEqual(messages.at(-1).result.map(r => r.range.start.line), [11, 12]);

  // 3) semanticTokens/full: foo at def foo (line 1) is function (1), foo inside use_shadow (lines 4, 5) is variable (3)
  request('textDocument/semanticTokens/full', { textDocument: { uri } }, 207);
  const data = messages.at(-1).result.data;
  const decoded = [];
  let line = 0, ch = 0;
  for (let i = 0; i < data.length; i += 5) {
    line += data[i];
    ch = data[i] === 0 ? ch + data[i + 1] : data[i + 1];
    decoded.push({ line, ch, len: data[i + 2], type: data[i + 3] });
  }
  const fooDefTok = decoded.find(t => t.line === 1 && t.ch === 4);
  const fooShadowAssign = decoded.find(t => t.line === 4 && t.ch === 4);
  const fooShadowReturn = decoded.find(t => t.line === 5 && t.ch === 11);
  assert.equal(fooDefTok?.type, 1);
  assert.equal(fooShadowAssign?.type, 3);
  assert.equal(fooShadowReturn?.type, 3);

  // 4) Class instance inference: b = B(); b.run() (line 18, col 2) resolves to B.run (line 16), NOT A.run (line 14)
  request('textDocument/definition', { textDocument: { uri }, position: { line: 18, character: 2 } }, 208);
  assert.equal(messages.at(-1).result[0].range.start.line, 16);
});
