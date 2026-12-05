import test from 'node:test';
import assert from 'node:assert/strict';
import { run } from '../index.mjs';

function execute(source) {
  let output = '';
  const env = run(source, { stdout: text => { output += text; } });
  return { output, env };
}

test('matrix algorithms execute from Vietnamese .kyn library, not Python', () => {
  const source = `from đại_số import MaTrận, đơn_vị
m = MaTrận([[2,1],[1,3]])
product = (m @ m).dữ_liệu
inv = m.nghịch_đảo().dữ_liệu
solution = m.giải_hệ([5,7])
print(product, đơn_vị(2).dữ_liệu)
`;
  const { env, output } = execute(source);
  assert.equal(output, '[[5, 5], [5, 10]] [[1, 0], [0, 1]]\n');
  const inv = env.get('inv');
  assert.ok(Math.abs(inv[0][0] - .6) < 1e-12);
  assert.ok(Math.abs(inv[0][1] + .2) < 1e-12);
  const solution = env.get('solution');
  assert.ok(Math.abs(solution[0] - 1.6) < 1e-12);
  assert.ok(Math.abs(solution[1] - 1.8) < 1e-12);
});

test('selfhost matrix rejects inconsistent shapes and singular systems', () => {
  assert.throws(() => execute('from đại_số import MaTrận\nMaTrận([[1],[2,3]])'));
  assert.throws(() => execute('from đại_số import MaTrận\nMaTrận([[1,2],[2,4]]).nghịch_đảo()'), /suy biến/u);
});

test('selfhost DataFrame, grouping and statistics', () => {
  const source = `from dữ_liệu import KhungDữLiệu, trung_bình, trung_vị, phương_sai
frame = KhungDữLiệu([{"id":1,"nhóm":"a","v":2},{"id":2,"nhóm":"a","v":4},{"id":3,"nhóm":"b","v":9}])
print(frame.tổng_theo_nhóm("nhóm", "v"))
print(frame.lọc(lambda row: row["v"] > 2).cột("id"))
print(frame.sắp_xếp_theo("v", tăng_dần=False).cột("v"))
a = trung_bình([1,2,3])
b = trung_vị([4,1,3,2])
c = phương_sai([1,2,3])
`;
  const { env, output } = execute(source);
  assert.equal(output, "{'a': 6, 'b': 9}\n[2, 3]\n[9, 4, 2]\n");
  assert.equal(env.get('a'), 2);
  assert.equal(env.get('b'), 2.5);
  assert.ok(Math.abs(env.get('c') - 2 / 3) < 1e-12);
});

test('selfhost DataFrame joins rows and keeps unmatched left rows', () => {
  const source = `from dữ_liệu import KhungDữLiệu
a = KhungDữLiệu([{"id":1,"a":"x"},{"id":2,"a":"y"}])
b = KhungDữLiệu([{"id":1,"b":"z"}])
print(a.nối_bảng(b,"id",kiểu="left").hàng)
`;
  assert.equal(execute(source).output, "[{'id': 1, 'a': 'x', 'b': 'z'}, {'id': 2, 'a': 'y'}]\n");
});
