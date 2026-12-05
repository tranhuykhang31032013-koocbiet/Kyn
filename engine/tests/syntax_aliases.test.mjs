import test from 'node:test';
import assert from 'node:assert/strict';
import { run } from '../index.mjs';

function execute(source) {
  let output = '';
  const env = run(source, { stdout: text => { output += text; } });
  return { output, env };
}

test('không_thì là bí danh else của biểu thức điều kiện', () => {
  const { env } = execute('a = 1 nếu Đúng không_thì 0\nb = 1 nếu Sai không_thì 2\n');
  assert.equal(env.get('a'), 1n);
  assert.equal(env.get('b'), 2n);
});

test('không phải là phủ định một ngôi trong điều kiện', () => {
  const { output } = execute('tên = ""\nnếu không phải tên:\n    in("trống")\nkhác:\n    in("có")\n');
  assert.equal(output, 'trống\n');
});

test('nhập lười ... như ... phân tích như import ... as ...', () => {
  const { env } = execute('nhập lười json như j_lazy\nkq = j_lazy.dumps({"a": 1})\n');
  assert.equal(env.get('kq'), '{"a":1}');
});
