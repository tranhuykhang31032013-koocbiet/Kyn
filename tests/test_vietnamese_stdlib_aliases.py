"""
Bộ kiểm thử Kyn 5.4.0 — "Từ điển siêu dày" và các lỗi ngớ ngẩn còn lại.

Bao phủ:
- Biến thể gạch dưới cho mọi cụm từ khóa/builtin/phương thức.
- Sửa lỗi biến trùng tên cụm từ điển (`tổng = tổng cộng 5`).
- `nhập <module>` ngắn gọn, `nhập thư viện <module>`, tiền tố `thư viện`.
- Tên lớp/target nhiều âm tiết sau `from ... import ...`.
- Phân giải phương thức theo module (`re.tìm` → `re.search`, `json.nạp` → `json.loads`).
- Tham số từ khóa tiếng Việt (`đảo_ngược=`, `phân_cách=`, `cuối=`).
- Thuộc tính ngày giờ và `.value` của Enum.
- Phân biệt `os.path.join` với `pathlib.Path.joinpath`.
- Bộ sửa lỗi Python: `open()` thiếu encoding, tham số mặc định khả biến,
  late-binding closure, `except:` trần không nuốt KeyboardInterrupt.
"""

from __future__ import annotations

import contextlib
import io
import pathlib
import tempfile

from kyn.cli import execute_kyn_source
from kyn.fixes import apply_python_bug_fixes, chuyển_số_an_toàn, chặn_giá_trị
from kyn.lexicon import BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY


def _run(src: str, name: str = "<v54>") -> dict:
    env: dict = {}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok = execute_kyn_source(src, name, env, show_warnings=False)
    assert ok, f"Không chạy được: {name}"
    env["__stdout__"] = out.getvalue()
    return env


def test_dense_dictionary_has_underscore_and_unaccented_variants() -> None:
    assert BASE_VIETNAMESE_DICTIONARY["độ_dài"] == "len"
    assert BASE_VIETNAMESE_DICTIONARY["sap_xep"] == "sorted"
    assert BASE_VIETNAMESE_DICTIONARY["khoi_tao"] == "__init__"
    assert DOT_METHOD_DICTIONARY["cắt_khoảng_trắng"] == "strip"
    assert DOT_METHOD_DICTIONARY["noi_chuoi"] == "join"


def test_defined_variable_wins_over_multiword_phrase() -> None:
    env = _run("tổng = 0\ntổng = tổng cộng 5\ntổng = tổng nhân 2\nkq = tổng\n")
    assert env["kq"] == 10


def test_dense_underscore_builtins_and_keywords() -> None:
    env = _run(
        "kq = [độ_dài([1, 2, 3]), sắp_xếp([3, 1, 2]), tổng([1, 2]), "
        "bất_kỳ([0, 1]), tất_cả([1, 1]), giá_trị_tuyệt_đối(-3)]\n"
    )
    assert env["kq"] == [3, [1, 2, 3], 3, True, True, 3]


def test_short_import_and_thu_vien_prefix() -> None:
    env = _run(
        "nhập toán\n"
        "từ thư viện toán học lấy căn bậc hai\n"
        "nhập thư viện contextlib\n"
        "kq = [toán.pi > 3, căn bậc hai(16), contextlib is not None]\n"
    )
    assert env["kq"] == [True, 4.0, True]


def test_from_import_multiword_class_targets() -> None:
    env = _run(
        "từ thư viện lớp dữ liệu nhập lớp dữ liệu\n"
        "từ thư viện liệt kê nhập LiệtKê\n"
        "từ bộ sưu tập nhập BộĐếm\n"
        "@lớp dữ liệu\n"
        "lớp A:\n"
        "    x: số nguyên\n"
        "kq = [A(1).x, issubclass(type(LiệtKê), type), BộĐếm('aab')['a']]\n"
    )
    assert env["kq"] == [1, True, 2]


def test_module_aware_dot_methods_re_and_json() -> None:
    env = _run(
        "nhập re\n"
        "nhập dữ liệu json\n"
        "m = re.tìm_kiếm(r'\\d+', 'ab12')\n"
        "kq = [m.nhóm(), json.nạp('{\"a\": 5}')['a'], json.xuất({'b': 7})]\n"
    )
    assert env["kq"][0] == "12"
    assert env["kq"][1] == 5
    assert "7" in env["kq"][2]


def test_vietnamese_keyword_arguments() -> None:
    env = _run(
        "kq = [\n"
        "    sắp_xếp([3, 1, 2], đảo_ngược=Đúng),\n"
        "    '-'.nối(['a', 'b'], ),\n"
        "]\n"
        "in('a', 'b', phân_cách='-', cuối='!')\n"
    )
    assert env["kq"][0] == [3, 2, 1]
    assert env["__stdout__"] == "a-b!"


def test_datetime_attributes_and_enum_value() -> None:
    env = _run(
        "từ ngày giờ nhập ngày giờ\n"
        "từ thư viện liệt kê nhập LiệtKê\n"
        "lớp Màu(LiệtKê):\n"
        "    ĐỎ = 1\n"
        "d = ngày giờ(2020, 1, 2)\n"
        "kq = [d.năm, d.tháng, Màu.ĐỎ.giá_trị]\n"
    )
    assert env["kq"] == [2020, 1, 1]


def test_os_path_vs_pathlib_join() -> None:
    env = _run(
        "nhập hệ điều hành\n"
        "nhập đường dẫn\n"
        "kq = [\n"
        "    hệ_điều_hành.đường_dẫn.nối_đường_dẫn('a', 'b'),\n"
        "    đường_dẫn.Đường_Dẫn('a').nối_đường_dẫn('b').name,\n"
        "]\n"
    )
    assert env["kq"][0].endswith(("a/b", "a" + "\\" + "b"))
    assert env["kq"][1] == "b"


def test_dense_collection_and_string_methods() -> None:
    env = _run(
        "d = {'a': 1}\n"
        "ds = [1]\n"
        "ds.thêm(2)\n"
        "ds.mở_rộng([3])\n"
        "s = '  Xin chào  '\n"
        "kq = [\n"
        "    s.cắt_khoảng_trắng(),\n"
        "    s.cắt_khoảng_trắng().viết_hoa(),\n"
        "    d.khóa(), d.giá_trị(), d.mục(),\n"
        "    ds,\n"
        "]\n"
    )
    assert env["kq"][0] == "Xin chào"
    assert env["kq"][1] == "XIN CHÀO"
    assert list(env["kq"][2]) == ["a"]
    assert env["kq"][5] == [1, 2, 3]


def test_python_bug_fixes_open_encoding_and_mutable_default() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "tieng_viet.txt"
        src = (
            f"path = {str(path)!r}\n"
            "hàm f(ds=[]):\n"
            "    ds.thêm(1)\n"
            "    trả về ds\n"
            "với mở(path, 'w') như là tệp:\n"
            "    tệp.ghi('Xin chào')\n"
            "với mở(path) như là tệp:\n"
            "    nội_dung = tệp.đọc()\n"
            "kq = [nội_dung, f(), f()]\n"
        )
        env = _run(src, "<open_utf8>")
        assert env["kq"] == ["Xin chào", [1], [1]]
        assert path.read_text(encoding="utf-8") == "Xin chào"


def test_python_bug_fixes_late_binding_closure() -> None:
    env = _run(
        "fs = []\n"
        "cho i trong phạm_vi(3):\n"
        "    fs.thêm(hàm lambda: i)\n"
        "kq = [f() cho f trong fs]\n"
    )
    assert env["kq"] == [0, 1, 2]


def test_python_bug_fixes_bare_except_does_not_swallow_keyboard_interrupt() -> None:
    env = _run(
        "đã_bắt = Sai\n"
        "thử:\n"
        "    nâng LỗiGiáTrị('x')\n"
        "ngoại_trừ:\n"
        "    đã_bắt = Đúng\n"
        "kq = đã_bắt\n"
    )
    assert env["kq"] is True

    env2: dict = {}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ok = execute_kyn_source(
            "thử:\n    nâng NgắtBànPhím()\nngoại_trừ:\n    đã_bắt = Đúng\n",
            "<keyboard_interrupt>",
            env2,
            show_warnings=False,
        )
    # KeyboardInterrupt phải lan truyền, không bị `except:` trần nuốt.
    assert ok is False


def test_new_runtime_helpers() -> None:
    env = _run(
        "kq = [\n"
        "    chặn_giá_trị(15, 0, 10),\n"
        "    chuyển_số_an_toàn('12,5'),\n"
        "    bình_phương(4),\n"
        "    căn_bậc_hai(9),\n"
        "]\n"
    )
    assert env["kq"] == [10, 12.5, 16, 3.0]
    assert chặn_giá_trị(-1, 0, 5) == 0
    assert chuyển_số_an_toàn("không phải số", -1) == -1


def test_fixer_warns_about_nested_list_multiplication() -> None:
    import ast

    tree = ast.parse("x = [[0] * 3] * 3\n")
    _fixed, warnings = apply_python_bug_fixes(tree)
    assert any("tham chiếu dùng chung" in w for w in warnings)


def test_attribute_before_comprehension_keyword_is_not_joined() -> None:
    """`[x.điểm cho x trong ds]` không được biến thành `x.điểm_cho_x`."""
    env = _run(
        "lớp A:\n"
        "    hàm khởi_tạo(self, điểm):\n"
        "        self.điểm = điểm\n"
        "ds = [A(1), A(2), A(3)]\n"
        "kq = [x.điểm cho x trong ds]\n"
    )
    assert env["kq"] == [1, 2, 3]


def test_raise_with_lowercase_exception_phrase() -> None:
    env = _run(
        "thử:\n"
        "    nâng lỗi giá trị('sai')\n"
        "ngoại_trừ lỗi giá trị như là e:\n"
        "    kq = chuỗi(e)\n"
    )
    assert env["kq"] == "sai"
