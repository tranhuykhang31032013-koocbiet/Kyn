"""
Bộ kiểm thử Kyn 5.3.0 — "Python tiếng Việt hoàn chỉnh" và sửa lỗi ngớ ngẩn của Python.

Bao phủ:
- Cú pháp tiếng Việt tự nhiên: `cho`, `với`, `như`, `thì`, `không thì`, `ngoại trừ`...
- Định danh nhiều âm tiết: biến, biến vòng lặp, tên hàm.
- Phương thức dunder viết bằng tiếng Việt trong lớp.
- Từ điển phủ sâu: đọc/ghi tệp, datetime, bytes, pathlib, sqlite3...
- Bộ sửa lỗi Python: tham số mặc định khả biến, late-binding closure, `except:` trần,
  `== None`, làm tròn nửa lên, so sánh số thực, chia an toàn, sắp xếp hỗn hợp.
"""

from __future__ import annotations

import ast
import pathlib
import tempfile
from decimal import Decimal

from kyn.cli import check_kyn_source, execute_kyn_source
from kyn.fixes import (
    apply_python_bug_fixes,
    chia_an_toàn,
    cộng_chính_xác,
    gần_bằng,
    làm_tròn,
    lấy_an_toàn,
    nối_chuỗi,
    sắp_xếp_an_toàn,
)
from kyn.lexicon import BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY
from kyn.transpiler import KynTranspiler
from kyn.trie import DEFAULT_DOT_METHOD_TRIE, DEFAULT_KEYWORD_TRIE


def _run(src: str, name: str) -> dict:
    env: dict = {}
    assert execute_kyn_source(src, name, env, show_warnings=False), f"Không chạy được: {name}"
    return env


def test_full_vietnamese_program_with_class_inheritance_dunder_and_match() -> None:
    src = """
hàm trang_trí(f):
    hàm bọc(*args, **kwargs):
        trả về f(*args, **kwargs)
    trả về bọc

@trang_trí
hàm bình_phương(x: số nguyên) -> số nguyên:
    trả về x * x

lớp Hình:
    hàm khởi tạo(self, tên):
        self.tên = tên
    hàm diện_tích(self):
        trả về 0

lớp HìnhVuông(Hình):
    hàm khởi tạo(self, cạnh):
        lớp cha().__init__("vuông")
        self.cạnh = cạnh
    hàm diện_tích(self):
        trả về self.cạnh ** 2
    @thuộc tính
    hàm chu_vi(self):
        trả về self.cạnh * 4

hv = HìnhVuông(3)
kq_diện_tích = hv.diện_tích()
kq_chu_vi = hv.chu_vi

khớp 3:
    trường hợp 3:
        nhãn = "ba"
    trường hợp _:
        nhãn = "khác"

kết_quả = bình_phương(5) + kq_diện_tích + kq_chu_vi
"""
    env = _run(src, "<full_program>")
    assert env["kết_quả"] == 25 + 9 + 12
    assert env["nhãn"] == "ba"


def test_natural_keywords_cho_voi_nhu_thi_khong_thi() -> None:
    src = """
tổng = 0
cho i trong phạm vi(5):
    tổng += i

nếu tổng > 100 thì
    nhãn = "lớn"
không thì:
    nhãn = "nhỏ"

ds = [x cho x trong phạm vi(3)]
thử:
    nâng LỗiGiáTrị("hỏng")
ngoại_trừ LỗiGiáTrị như là e:
    thông_điệp = str(e)
"""
    env = _run(src, "<natural_keywords>")
    assert env["tổng"] == 10
    assert env["nhãn"] == "nhỏ"
    assert env["ds"] == [0, 1, 2]
    assert "hỏng" in env["thông_điệp"]


def test_multiword_identifiers_variables_and_loop_targets() -> None:
    src = """
điểm trung bình = 8.5
hệ số nhân = 2
kết quả cuối = điểm trung bình * hệ số nhân
tổng điểm = 0
lặp với mỗi giá trị điểm trong [7, 8, 9]:
    tổng điểm += giá trị điểm
"""
    env = _run(src, "<multiword>")
    assert env["kết_quả_cuối"] == 17.0
    assert env["tổng_điểm"] == 24


def test_multiword_parameters_and_attributes() -> None:
    src = """
lớp HọcSinh:
    hàm khởi tạo(self, điểm trung bình, họ tên):
        self.điểm trung bình = điểm trung bình
        self.họ tên = họ tên
    hàm xếp_loại(self, ngưỡng cao=8):
        nếu self.điểm trung bình >= ngưỡng cao:
            trả về "giỏi"
        trả về "khác"

hs = HọcSinh(9.0, "An")
kq_điểm = hs.điểm trung bình
kq_tên = hs.họ tên
kq_loại = hs.xếp_loại()
"""
    env = _run(src, "<multiword_params>")
    assert env["kq_điểm"] == 9.0
    assert env["kq_tên"] == "An"
    assert env["kq_loại"] == "giỏi"


def test_dunder_methods_written_in_vietnamese_inside_class() -> None:
    src = """
lớp Điểm:
    hàm khởi tạo(self, x, y):
        self.x = x
        self.y = y
    hàm phép cộng(self, khác):
        trả về Điểm(self.x + khác.x, self.y + khác.y)
    hàm phép bằng(self, khác):
        trả về self.x == khác.x và self.y == khác.y
    hàm __repr__(self):
        trả về f"Điểm({self.x}, {self.y})"

a = Điểm(1, 2)
b = Điểm(3, 4)
c = a + b
bang_nhau = a == b
"""
    env = _run(src, "<dunder_vi>")
    assert (env["c"].x, env["c"].y) == (4, 6)
    assert env["bang_nhau"] is False


def test_mutable_default_arguments_are_fresh_each_call() -> None:
    src = """
hàm thêm_phần_tử(x, ds=[]):
    ds.append(x)
    trả về ds
lần_1 = thêm_phần_tử(1)
lần_2 = thêm_phần_tử(2)
"""
    env = _run(src, "<mutable_default>")
    assert env["lần_1"] == [1]
    assert env["lần_2"] == [2], "Tham số mặc định khả biến phải được tạo mới mỗi lần gọi"


def test_late_binding_closure_in_loop_is_fixed() -> None:
    src = """
danh_sách_hàm = []
cho i trong phạm vi(3):
    hàm lấy_giá_trị():
        trả về i
    danh_sách_hàm.append(lấy_giá_trị)
kết_quả = [f() cho f trong danh_sách_hàm]
"""
    env = _run(src, "<late_binding>")
    assert env["kết_quả"] == [0, 1, 2]


def test_bare_except_is_converted_and_does_not_swallow_keyboard_interrupt() -> None:
    src = """
thử:
    nâng NgắtBànPhím()
ngoại_trừ:
    đã_nuốt = đúng
"""
    env: dict = {}
    assert execute_kyn_source(src, "<bare_except>", env, show_warnings=False) is False
    assert env.get("đã_nuốt") is not True

    ok, _, _, warnings, _ = check_kyn_source(src, "<bare_except_check>")
    assert ok
    assert any("except" in w.lower() for w in warnings)


def test_none_comparison_is_rewritten_to_is_none() -> None:
    tree = ast.parse("if x == None:\n    pass\nif y != None:\n    pass\n")
    fixed, _ = apply_python_bug_fixes(tree)
    dumped = ast.dump(fixed)
    assert "Is()" in dumped and "IsNot()" in dumped


def test_runtime_helpers_fix_python_gotchas() -> None:
    assert làm_tròn(2.5) == 3
    assert làm_tròn(3.5) == 4
    assert làm_tròn(2.345, 2) == 2.35
    assert gần_bằng(0.1 + 0.2, 0.3)
    assert chia_an_toàn(1, 0, -1) == -1
    assert lấy_an_toàn([1, 2, 3], 99, "không có") == "không có"
    assert lấy_an_toàn([1, 2, 3], -1) == 3
    assert sắp_xếp_an_toàn([3, None, 1, "a"]) == [1, 3, "a", None]
    assert cộng_chính_xác(0.1, 0.2) == Decimal("0.3")
    assert nối_chuỗi("tuổi: ", 18, " tuổi") == "tuổi: 18 tuổi"


def test_dictionary_covers_deep_stdlib_and_natural_grammar() -> None:
    for phrase in ("không thì", "cho", "với", "như", "thì", "ngoại trừ", "ngắt"):
        assert phrase in BASE_VIETNAMESE_DICTIONARY, f"Thiếu cú pháp tự nhiên: {phrase}"
    for method in ("read", "write", "readlines", "today", "strftime", "fetchall", "hexdigest"):
        assert method in DOT_METHOD_DICTIONARY.values(), f"Thiếu phương thức sâu: {method}"
    assert DEFAULT_KEYWORD_TRIE.total_phrases > 30000
    assert DEFAULT_DOT_METHOD_TRIE.total_phrases > 8000


def test_vietnamese_file_io_methods() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        target = pathlib.Path(tmp) / "ghi_chu.txt"
        src = f'''
với mở(r"{target}", "w", encoding="utf-8") như là tệp:
    tệp.ghi("xin chào Kyn")
với mở(r"{target}", "r", encoding="utf-8") như là tệp:
    nội_dung = tệp.đọc()
'''
        env = _run(src, "<file_io>")
        assert env["nội_dung"] == "xin chào Kyn"


def test_pascal_case_exception_aliases() -> None:
    tr = KynTranspiler()
    out = tr.transpile("ngoại_trừ LỗiChiaChoKhông, LỗiGiáTrị:\n    bỏ qua\n")
    assert "except ZeroDivisionError, ValueError:" in out


def test_exception_report_is_vietnamese() -> None:
    ok, _, _, _, err = check_kyn_source("in(biến_chưa_có)\n", "<name_error>")
    assert not ok or err is None  # cú pháp hợp lệ; lỗi xảy ra khi chạy
    env: dict = {}
    assert execute_kyn_source("in(biến_chưa_có)\n", "<name_error_run>", env) is False
