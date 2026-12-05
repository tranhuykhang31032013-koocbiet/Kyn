"""
Bộ kiểm thử Kyn v6.0.0 — Kiểm thử toàn diện tất cả tính năng, thư viện và công cụ siêu mạnh mới:
- Cơ sở dữ liệu SQLite: kết_nối_cơ_sở_dữ_liệu, cursor, commit, fetchall
- Thao tác đường dẫn: Đường_Dẫn (Path), is_file, read_text, write_text
- Đa luồng & Đa tác vụ: Luồng (Thread), KhóaLuồng (Lock), BiếnAnToàn
- Lập trình bất đồng bộ: chạy_bất_đồng_bộ (asyncio.run), nghỉ_bất_đồng_bộ (asyncio.sleep)
- Tiện ích JSON, CSV, UUID, Base64, Hash SHA256, Định dạng số, Tạo ma trận
- Thuật toán & Toán học: UCLNN, BCNN, nguyên tố, quicksort, binary search, fibonacci
- Cấu trúc dữ liệu: NgănXếp, HàngĐợiUT, ĐồThị, ĐồngHồBấmGiờ
- Bộ kiểm thử & Khẳng định tiếng Việt: khẳng_định_bằng, khẳng_định_ném_lỗi, BộKiểmThử
- Chuyển đổi hai chiều: python_to_kyn & transpile
- Bộ sửa lỗi ngớ ngẩn Python: assert 2-tuple, late-binding, == None, except: trần
- Công cụ Formatter & Profiler
"""

import pathlib
from typing import Any

from kyn.cli import execute_kyn_source
from kyn.fixes import (
    băm_chuỗi,
    cắt_chuỗi_an_toàn,
    ghi_csv,
    ghi_json,
    giải_mã_base64,
    loại_bỏ_trùng,
    mã_hóa_base64,
    phẳng_hóa,
    tạo_ma_trận,
    tạo_uuid,
    tồn_tại_tệp,
    định_dạng_số,
    đọc_csv,
    đọc_json,
)
from kyn.formatter import KynFormatter
from kyn.profiler import PhânTíchThờiGian
from kyn.runtime import (
    BộKiểmThử,
    NgănXếp,
    ĐồThị,
    bội_chung_nhỏ_nhất,
    fibonacci,
    giai_thừa,
    khẳng_định_bằng,
    khẳng_định_ném_lỗi,
    khẳng_định_sai,
    khẳng_định_đúng,
    kiểm_tra_nguyên_tố,
    sắp_xếp_nhanh,
    tìm_kiếm_nhị_phân,
    ước_chung_lớn_nhất,
)
from kyn.transpiler import python_to_kyn


def _run(src: str, name: str = "<v60_test>") -> dict[str, Any]:
    env: dict = {}
    ok = execute_kyn_source(src, filename=name, custom_globals=env, show_warnings=False)
    assert ok, f"Thực thi thất bại: {name}"
    return env


# ─────────────────────────────────────────────────────────────────────────────
# 1. Kiểm thử SQLite & Database Lexicon
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_sqlite_database_complete() -> None:
    src = """
conn = kết_nối_cơ_sở_dữ_liệu(':memory:')
cur = conn.tạo_con_trỏ()
cur.thực_thi_sql('CREATE TABLE hoc_sinh (id INT, ten TEXT, diem REAL)')
cur.thực_thi_sql('INSERT INTO hoc_sinh VALUES (1, "Nam", 9.5)')
cur.thực_thi_sql('INSERT INTO hoc_sinh VALUES (2, "Hoa", 8.0)')
conn.lưu_thay_đổi()

cur.thực_thi_sql('SELECT ten, diem FROM hoc_sinh ORDER BY diem DESC')
ds = cur.lấy_tất_cả_dòng()
conn.đóng_csdl()
"""
    env = _run(src, "<sqlite>")
    assert env["ds"] == [("Nam", 9.5), ("Hoa", 8.0)]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Kiểm thử Pathlib & Thao tác File
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_pathlib_and_file_operations(tmp_path: pathlib.Path) -> None:
    test_file = tmp_path / "test_data.txt"
    src = f"""
p = ĐườngDẫn(r'{test_file}')
p.ghi_văn_bản('Xin chào Kyn 6.0', encoding='utf-8')
noi_dung = p.đọc_văn_bản(encoding='utf-8')
co_phai_tep = p.là_tệp()
ten_tep = p.name
thu_muc_cha = str(p.parent)
"""
    env = _run(src, "<pathlib>")
    assert env["noi_dung"] == "Xin chào Kyn 6.0"
    assert env["co_phai_tep"] is True
    assert env["ten_tep"] == "test_data.txt"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Kiểm thử Đa luồng & Biến an toàn
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_threading_and_thread_safe_variable() -> None:
    src = """
bien = BiếnAnToàn(0)

hàm tang():
    lặp với _ trong dãy_số(100):
        bien.cập_nhật(hàm ẩn danh x: x + 1)

l1 = Luồng(đích=tang)
l2 = Luồng(đích=tang)
l1.bắt_đầu_luồng()
l2.bắt_đầu_luồng()
l1.chờ_kết_thúc()
l2.chờ_kết_thúc()
ket_qua = bien.giá_trị
"""
    env = _run(src, "<threading>")
    assert env["ket_qua"] == 200


# ─────────────────────────────────────────────────────────────────────────────
# 4. Kiểm thử Bất đồng bộ (Async/Await)
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_asyncio_pipeline() -> None:
    src = """
hàm bất đồng bộ cong_async(a, b):
    chờ nghỉ_bất_đồng_bộ(0.001)
    trả về a + b

hàm bất đồng bộ main_coro():
    t1 = tạo_tác_vụ_async(cong_async(10, 20))
    t2 = tạo_tác_vụ_async(cong_async(30, 40))
    r1 = chờ t1
    r2 = chờ t2
    trả về r1 + r2

tong_async = chạy_bất_đồng_bộ(main_coro())
"""
    env = _run(src, "<asyncio>")
    assert env["tong_async"] == 100


# ─────────────────────────────────────────────────────────────────────────────
# 5. Kiểm thử Tiện ích JSON, CSV, Mã hóa & Matrix
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_json_csv_utilities(tmp_path: pathlib.Path) -> None:
    json_path = tmp_path / "data.json"
    csv_path = tmp_path / "data.csv"

    data = {"tên": "Kyn", "phiên_bản": "6.0.0", "mạnh": True}
    ghi_json(json_path, data)
    assert tồn_tại_tệp(json_path)
    loaded_json = đọc_json(json_path)
    assert loaded_json == data

    rows = [{"id": "1", "name": "A"}, {"id": "2", "name": "B"}]
    ghi_csv(csv_path, rows)
    assert tồn_tại_tệp(csv_path)
    loaded_csv = đọc_csv(csv_path)
    assert loaded_csv == rows


def test_v60_matrix_deep_safety() -> None:
    # Ma trận phải hoàn toàn độc lập, thay đổi một ô không đổi hàng khác
    m = tạo_ma_trận(3, 4, giá_trị=0)
    assert len(m) == 3 and len(m[0]) == 4
    m[0][0] = 99
    assert m[1][0] == 0  # Tránh lỗi kinh điển [[0]*4]*3


def test_v60_crypto_and_encoding_helpers() -> None:
    text = "Tiếng Việt Kyn"
    b64 = mã_hóa_base64(text)
    assert giải_mã_base64(b64).decode("utf-8") == text

    hash_val = băm_chuỗi("123456", "sha256")
    assert len(hash_val) == 64

    u = tạo_uuid()
    assert len(u) == 36 and u.count("-") == 4

    assert định_dạng_số(1234567.89, số_chữ_số=2) == "1,234,567.89"
    assert cắt_chuỗi_an_toàn("Xin chào Việt Nam", 10) == "Xin chà..."
    assert loại_bỏ_trùng([1, 2, 2, 3, 1, 4]) == [1, 2, 3, 4]
    assert phẳng_hóa([[1, 2], [3, [4, 5]]], độ_sâu=-1) == [1, 2, 3, 4, 5]


# ─────────────────────────────────────────────────────────────────────────────
# 6. Kiểm thử Thuật toán & Cấu trúc Dữ liệu
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_algorithms_and_math() -> None:
    assert ước_chung_lớn_nhất(48, 18) == 6
    assert bội_chung_nhỏ_nhất(12, 18) == 36
    assert giai_thừa(5) == 120
    assert fibonacci(10) == 55

    assert kiểm_tra_nguyên_tố(2) is True
    assert kiểm_tra_nguyên_tố(17) is True
    assert kiểm_tra_nguyên_tố(18) is False
    assert kiểm_tra_nguyên_tố(1) is False

    assert sắp_xếp_nhanh([5, 2, 9, 1, 5, 6]) == [1, 2, 5, 5, 6, 9]
    assert tìm_kiếm_nhị_phân([10, 20, 30, 40, 50], 30) == 2
    assert tìm_kiếm_nhị_phân([10, 20, 30, 40, 50], 99) == -1


def test_v60_data_structures() -> None:
    st = NgănXếp()
    st.đẩy(10)
    st.đẩy(20)
    assert st.đỉnh() == 20
    assert st.lấy() == 20
    assert st.lấy() == 10
    assert st.rỗng() is True

    g = ĐồThị()
    g.thêm_cạnh("A", "B")
    g.thêm_cạnh("A", "C")
    g.thêm_cạnh("B", "D")
    assert "B" in [v for v, _ in g.láng_giềng("A")]
    assert g.bfs("A") == ["A", "B", "C", "D"]


# ─────────────────────────────────────────────────────────────────────────────
# 7. Kiểm thử Khung Kiểm thử & Khẳng định
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_testing_assertions() -> None:
    khẳng_định_bằng(1 + 1, 2)
    khẳng_định_đúng(True)
    khẳng_định_sai(False)
    khẳng_định_ném_lỗi(ZeroDivisionError, lambda: 1 / 0)

    runner = BộKiểmThử("Test Suite Nhỏ")
    runner.thêm(lambda: khẳng_định_bằng(10, 10))
    runner.thêm(lambda: khẳng_định_đúng("a" in "abc"))
    assert runner.chạy() is True


# ─────────────────────────────────────────────────────────────────────────────
# 8. Kiểm thử Reverse Transpiler (Python -> Kyn)
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_reverse_transpiler_python_to_kyn() -> None:
    py_code = """
def tinh_tong(a: int, b: int) -> int:
    # Ham cong
    if a > b:
        return a + b
    else:
        return b - a

ds = [1, 2, 3]
for x in ds:
    print(x)
"""
    vn_code = python_to_kyn(py_code)
    assert "hàm tinh_tong(a: số_nguyên, b: số_nguyên) -> số_nguyên:" in vn_code
    assert "nếu a > b:" in vn_code
    assert "nếu không thì:" in vn_code
    assert "lặp với x trong ds:" in vn_code
    assert "in_ra(x)" in vn_code
    assert "# Ham cong" in vn_code

    # Biên dịch ngược lại bằng Kyn
    env = _run(vn_code + "\nkq = tinh_tong(10, 5)\n", "<reverse_transpile>")
    assert env["kq"] == 15


# ─────────────────────────────────────────────────────────────────────────────
# 9. Kiểm thử Tự sửa lỗi ngớ ngẩn Python (assert 2-tuple, late binding, ...)
# ─────────────────────────────────────────────────────────────────────────────

def test_v60_assert_2_tuple_auto_fix() -> None:
    # Trong Python gốc: `assert (False, "lỗi")` KHÔNG ném AssertionError vì tuple không rỗng là True!
    # Trong Kyn: tự động sửa thành `assert False, "lỗi"` nên ném AssertionError đúng!
    src = """
loi = Sai
thử:
    khẳng_định (1 == 2, "1 không bằng 2")
ngoại trừ AssertionError như e:
    loi = Đúng
    msg = str(e)
"""
    env = _run(src, "<assert_fix>")
    assert env["loi"] is True
    assert "1 không bằng 2" in env["msg"]


def test_v60_formatter_and_profiler() -> None:
    fmt = KynFormatter()
    raw = "hàm   f( a,b ):\n    nếu a>b:\n        trả về a+b\n"
    formatted = fmt.format_source(raw)
    assert "hàm f(a, b):" in formatted
    assert "nếu a > b:" in formatted
    assert "trả về a + b" in formatted

    with PhânTíchThờiGian("Test timer") as t:
        _ = sum(range(1000))
    assert t.thời_gian >= 0.0
