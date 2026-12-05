import test from 'node:test';
import assert from 'node:assert/strict';
import { lex } from '../lexer.mjs';
import { KynError, formatDiagnostic } from '../diagnostics.mjs';

const significant = source => lex(source).filter(t => !['NEWLINE', 'EOF'].includes(t.type));

test('Vietnamese phrases and Unicode names keep original spans', () => {
  const tokens = lex('hàm tính(giá):\n    trả về giá + 1\n', 'demo.kyn');
  assert.deepEqual(tokens.filter(t => t.type === 'KW').map(t => t.value), ['def', 'return']);
  const token = tokens.find(t => t.value === 'return');
  assert.equal(token.span.line, 2);
  assert.equal(token.span.column, 5);
  assert.equal(token.span.endColumn, 11);
});

test('NFC identifiers do not normalize literal contents', () => {
  const decomposed = 'a\u0301';
  const tokens = significant(`${decomposed} = "${decomposed}"`);
  assert.equal(tokens[0].value, 'á');
  assert.equal(tokens[2].value, decomposed);
});

test('arbitrary precision, bases, float and range disambiguation', () => {
  const values = significant('999999999999999999999 0xff 0b10 0o70 1e2 .5 1..=5').map(t => t.value);
  assert.deepEqual(values, [999999999999999999999n, 255n, 2n, 56n, 100, .5, 1n, '..=', 5n]);
});

test('strings and comments are not transformed as code', () => {
  assert.deepEqual(significant('"trả về # nếu" # nếu\n').map(t => t.value), ['trả về # nếu']);
  assert.equal(significant('r"a\\nb"')[0].value, 'a\\nb');
  assert.equal(significant('"\\u1ec7"')[0].value, 'ệ');
  assert.equal(significant('"""a\nb"""')[0].value, 'a\nb');
});

test('blank lines, CRLF, bracket continuation and trailing whitespace', () => {
  const tokens = lex('nếu Đúng:\r\n    x = [\r\n  1,\r\n  2]\r\n    # comment\r\n\r\n    ');
  assert.equal(tokens.filter(t => t.type === 'INDENT').length, 1);
  assert.equal(tokens.filter(t => t.type === 'DEDENT').length, 1);
  assert.equal(tokens.filter(t => t.type === 'NEWLINE').length, 2);
  assert.equal(lex('    ').at(-1).type, 'EOF');
});

test('rejects malformed indentation, literals and unclosed delimiters', () => {
  for (const source of ['nếu Đúng:\n    x = 1\n  y = 2', 'nếu Đúng:\n \tx = 1', '"oops', '(1]', '1__2', '0xffg', '01', '1e+', '"\\uQQQQ"']) {
    assert.throws(() => lex(source), KynError, source);
  }
});

test('if-not and else phrases are distinguished at statement boundaries', () => {
  assert.deepEqual(lex('nếu không x:\n    bỏ qua\nnếu không:\n    bỏ qua').filter(t => t.type === 'KW').map(t => t.value), ['if', 'not', 'pass', 'else', 'pass']);
  assert.deepEqual(lex('x = 1 nếu Đúng nếu không 2').filter(t => t.type === 'KW').map(t => t.value), ['if', 'True', 'if', 'not']);
  assert.deepEqual(lex('[x cho x trong range(4) nếu không x]').filter(t => t.type === 'KW').map(t => t.value), ['for', 'in', 'if', 'not']);
});

test('multiword keywords never combine across newline or comments', () => {
  assert.equal(lex('trả\nvề').some(t => t.value === 'return'), false);
  assert.equal(lex('trả # comment\nvề').some(t => t.value === 'return'), false);
});

test('diagnostics use code point columns and original source', () => {
  assert.throws(() => lex('x = "😀" $', 'unicode.kyn'), error => {
    assert.equal(error.span.column, 9);
    assert.match(formatDiagnostic(error, 'x = "😀" $'), /unicode.kyn:1:9/u);
    return true;
  });
});
