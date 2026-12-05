import test from 'node:test';
import assert from 'node:assert/strict';
import { createRuntime } from '../index.mjs';

function capture(source) {
  let stdout = '';
  createRuntime({ stdout: (text) => { stdout += text; } }).run(source);
  return stdout;
}

test('Node VM ml supports zeros, ones, transpose and dot', () => {
  const out = capture(`
nhập học máy
in ra(học máy.zeros([2, 2]))
in ra(học máy.ones(3))
in ra(học máy.chuyển_vị([[1, 2, 3], [4, 5, 6]]))
in ra(học máy.dot([1, 2, 3], [4, 5, 6]))
`);
  assert.equal(out.trim(), '[[0.0, 0.0], [0.0, 0.0]]\n[1.0, 1.0, 1.0]\n[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]\n32.0');
});

test('Node VM DataFrame supports sắp_xếp, nhóm_theo and nối', () => {
  const out = capture(`
nhập khung dữ liệu
bảng = khung dữ liệu.tạo bảng({"nhóm": ["A", "B", "A"], "điểm": [10, 30, 20]})
s = bảng.sắp_xếp("điểm", True)
in ra(s.thành bản ghi()[0]["điểm"])
g = bảng.nhóm_theo("nhóm", "điểm", "tổng")
in ra(g.tổng("điểm"))
trái = khung dữ liệu.tạo bảng({"id": [1, 2], "tên": ["An", "Bình"]})
phải = khung dữ liệu.tạo bảng({"id": [2, 3], "lớp": ["10A", "10B"]})
kết_quả = trái.nối(phải, "id")
in ra(kết_quả.số hàng, kết_quả.thành bản ghi()[0]["tên"], kết_quả.thành bản ghi()[0]["lớp"])
`);
  assert.equal(out.trim(), '30\n60.0\n1 Bình 10A');
});
