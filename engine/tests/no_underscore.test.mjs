import test from 'node:test';
import assert from 'node:assert/strict';
import { createRuntime } from '../index.mjs';

function capture(source) {
  let stdout = '';
  createRuntime({ stdout: (text) => { stdout += text; } }).run(source);
  return stdout;
}

test('Node VM supports space-separated Vietnamese keywords and builtins without underscores', () => {
  const out = capture(`
bất đồng bộ hàm tính(x):
    trả về x + 5

bất đồng bộ hàm chính():
    kq = chờ tính(10)
    trả về kq

nhập bất đồng bộ
in ra(bất đồng bộ.chạy(chính()))

hàm tạo_dãy(n):
    cho mỗi i trong range(n):
        sinh i * 2

in ra(list(tạo_dãy(4)))

khớp [1, 20]:
    trường hợp [1, y] nếu y > 10:
        in ra("khớp:", y)
    trường hợp _:
        in ra("không")

nhập học máy, khung dữ liệu
in ra(học máy.relu([-2, 3]))
bảng = khung dữ liệu.tạo bảng({"điểm": [10, 20, 30]})
in ra(bảng.trung bình("điểm"), bảng.số hàng)
`);
  assert.equal(out.trim(), '15\n[0, 2, 4, 6]\nkhớp: 20\n[0.0, 3.0]\n20.0 3');
});

test('Node VM supports space-separated metaclass (siêu lớp) without underscores', () => {
  const out = capture(`
hàm Meta(tên, cơ_sở, không_gian):
    không_gian["ok"] = Đúng
    trả về không_gian

lớp Mẫu(siêu lớp=Meta):
    giá_trị = 42

in ra(Mẫu["ok"], Mẫu["giá_trị"])
`);
  assert.equal(out.trim(), 'True 42');
});
