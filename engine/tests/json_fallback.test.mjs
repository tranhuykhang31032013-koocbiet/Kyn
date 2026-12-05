import test from 'node:test';
import assert from 'node:assert/strict';
import { run } from '../index.mjs';
import { parseJSONFallback, stringifyJSONFallback } from '../stdlib.mjs';

function output(source) {
  let value = '';
  run(source, { stdout: text => { value += text; } });
  return value;
}

test('json big integers roundtrip on native path (Node 24+)', () => {
  assert.equal(output(`
import json
data = json.loads('{"n": 922337203685477580800000, "s": "123", "f": 1.5, "e": 1e3, "arr": [1, -2, "3"]}')
print(data["n"])
print(json.dumps(data))
`), '922337203685477580800000\n{"n":922337203685477580800000,"s":"123","f":1.5,"e":1000,"arr":[1,-2,"3"]}\n');
});

test('parseJSONFallback preserves BigInt and types without rawJSON', () => {
  const parsed = parseJSONFallback(
    '{"n": 922337203685477580800000, "neg": -42, "s": "123", "f": 1.5, "e": 1e3, "arr": [1, "2", true, null], "inner": {"x": 9007199254740993}}',
  );
  assert.equal(parsed.get('n'), 922337203685477580800000n);
  assert.equal(parsed.get('neg'), -42n);
  assert.equal(parsed.get('s'), '123');
  assert.equal(parsed.get('f'), 1.5);
  assert.equal(parsed.get('e'), 1000);
  assert.deepEqual(parsed.get('arr'), [1n, '2', true, null]);
  assert.equal(parsed.get('inner').get('x'), 9007199254740993n);
});

test('stringifyJSONFallback roundtrips BigInt nested structures with indent', () => {
  const value = new Map([['n', 922337203685477580800000n], ['arr', [1n, 'x', -5n]]]);
  const text = stringifyJSONFallback(value, 2);
  assert.equal(text, '{\n  "n": 922337203685477580800000,\n  "arr": [\n    1,\n    "x",\n    -5\n  ]\n}');
  // Fallback parse of fallback dumps must restore BigInt exactly.
  assert.equal(parseJSONFallback(text).get('n'), 922337203685477580800000n);
});

test('fallback parse ignores number-like text inside strings', () => {
  const parsed = parseJSONFallback('{"a": "123 \\"456\\"", "b": 789}');
  assert.equal(parsed.get('a'), '123 "456"');
  assert.equal(parsed.get('b'), 789n);
});

test('fallback parse rejects invalid JSON like native parse', () => {
  for (const bad of ['{"a": 01}', '{"a": }', '[1,]', '{"a" 1}', 'tru', '"unterminated']) {
    assert.throws(() => parseJSONFallback(bad), SyntaxError, bad);
  }
});
