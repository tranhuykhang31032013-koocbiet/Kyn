"""
Bộ kiểm thử tự động cho Bước 2, Bước 3, Bước 4 và Bước 5 của Kyn v5.2.0 (`tests/test_step2_to_step5_vocabulary.py`).
"""

import json
import pathlib
import subprocess
import sys

from kyn.cli import execute_kyn_source
from kyn.lexicon import (
    BASE_PHRASE_FLAGS,
    BASE_VIETNAMESE_DICTIONARY,
    DOT_METHOD_DICTIONARY,
    DOT_PHRASE_FLAGS,
    PROTECTED_SINGLE_IDENTIFIERS,
    TOPIC_LEXICON_FILENAMES,
    audit_lexicon,
)
from kyn.transpiler import KynTranspiler
from kyn.trie import build_phrase_trie

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


def test_step2_topic_lexicon_files_schema_and_audit() -> None:
    """Tất cả file từ điển chủ đề phải có `_meta.version` và đạt kiểm toán 100%."""
    lex_dir = ROOT_DIR / "kyn" / "lexicon_files"
    assert lex_dir.is_dir()

    for fname in TOPIC_LEXICON_FILENAMES:
        fpath = lex_dir / fname
        assert fpath.is_file(), f"Thiếu file {fname}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        assert "_meta" in data and data["_meta"].get("version") in ("5.2.0", "5.3.0", "5.4.0", "6.0.0", "7.0.0", "7.3.0")
        assert isinstance(data.get("entries"), list) and len(data["entries"]) > 0

    report = audit_lexicon(
        BASE_VIETNAMESE_DICTIONARY,
        DOT_METHOD_DICTIONARY,
        PROTECTED_SINGLE_IDENTIFIERS,
        base_flags=BASE_PHRASE_FLAGS,
        dot_flags=DOT_PHRASE_FLAGS,
    )
    assert report.is_valid, f"Vi phạm kiểm toán từ điển: {report}"


def test_step2_dangerous_single_words_context_flags() -> None:
    """
    Các từ đơn dễ trùng tên biến (`tổng`, `chuỗi`, `mảng`, `logic`, `đếm`, `tìm`, `lấy`, `thêm`, `xóa`)
    chỉ được dịch khi đúng ngữ cảnh cờ và không bao giờ phá biến người dùng.
    """
    transpiler = KynTranspiler()

    valid_src = (
        "hàm nối_danh_sách(a: chuỗi, b: mảng[chuỗi], cờ: logic = đúng) -> chuỗi:\n"
        "    x: chuỗi = chuỗi(123)\n"
        "    ds: mảng = mảng((1, 2, 3))\n"
        "    ds.thêm(4)\n"
        "    ds.xóa(2)\n"
        "    sl = ds.đếm(1)\n"
        "    vt = x.tìm('2')\n"
        "    d = {'k': 9, 'tạm': 99}\n"
        "    xóa d['tạm']\n"
        "    v = d.lấy('k')\n"
        "    trả về chuỗi(tổng(ds) + sl + vt + v) nếu logic(cờ) ngược lại ''\n"
    )
    py_code = transpiler.transpile(valid_src)
    assert "def nối_danh_sách(a: str, b: list[str], cờ: bool = True) -> str:" in py_code
    assert "x: str = str(123)" in py_code
    assert "ds: list = list((1, 2, 3))" in py_code
    assert "ds.append(4)" in py_code
    assert "ds.remove(2)" in py_code
    assert "sl = ds.count(1)" in py_code
    assert "vt = x.find('2')" in py_code
    assert "del d['tạm']" in py_code
    assert "v = d.get('k')" in py_code
    assert "return str(sum(ds) + sl + vt + v) if bool(cờ) else ''" in py_code

    env: dict = {}
    assert execute_kyn_source(valid_src, "<step2_valid>", env)
    assert env["nối_danh_sách"]("a", ["b"]) == "19"

    non_matching_src = (
        "hàm kiểm_tra(tổng, chuỗi, mảng, logic):\n"
        "    thêm = 1\n"
        "    xóa = 2\n"
        "    đếm = 3\n"
        "    tìm = 4\n"
        "    lấy = 5\n"
        "    trả về tổng + độ dài(chuỗi) + độ dài(mảng) + (thêm + xóa + đếm + tìm + lấy nếu logic ngược lại 0)\n"
    )
    py_non_match = transpiler.transpile(non_matching_src)
    assert "def kiểm_tra(tổng, chuỗi, mảng, logic):" in py_non_match
    assert "thêm = 1" in py_non_match
    assert "xóa = 2" in py_non_match
    assert "đếm = 3" in py_non_match
    assert "tìm = 4" in py_non_match
    assert "lấy = 5" in py_non_match

    attr_src = (
        "obj.thêm = 10\n"
        "obj.xóa = 20\n"
        "a = obj.đếm\n"
        "b = obj.tìm\n"
        "c = obj.lấy\n"
    )
    py_attr = transpiler.transpile(attr_src)
    assert "obj.thêm = 10" in py_attr
    assert "obj.xóa = 20" in py_attr
    assert "a = obj.đếm" in py_attr
    assert "b = obj.tìm" in py_attr
    assert "c = obj.lấy" in py_attr


def test_step2_trie_unaccented_collision_protection() -> None:
    """Khi hai cụm có dấu khác đích trùng nhau lúc bỏ dấu, Trie không được ghi đè ngầm."""
    custom_dict = {
        "cắt chuỗi": "split",
        "cất chuỗi": "store_string",
    }
    trie = build_phrase_trie(custom_dict)
    assert trie.flat_map[("cắt", "chuỗi")] == "split"
    assert trie.flat_map[("cất", "chuỗi")] == "store_string"
    assert ("cat", "chuoi") in trie.skipped_unaccented_collisions
    assert ("cat", "chuoi") not in trie.flat_map


def test_step2_check_lexicon_and_coverage_report_cli() -> None:
    """`scripts/check_lexicon.py` và `scripts/coverage_report.py` chạy thành công và đạt ngưỡng mục tiêu."""
    proc_check = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "check_lexicon.py")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_check.returncode == 0, proc_check.stderr
    assert "[OK] Từ điển hợp lệ 100%" in proc_check.stdout

    proc_cov = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "coverage_report.py"), "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_cov.returncode == 0, proc_cov.stderr
    cov_data = json.loads(proc_cov.stdout)
    groups = cov_data["groups"]

    for g_100 in ("str", "list", "dict", "set", "tuple", "random"):
        assert groups[g_100]["after_v52_percent"] == 100.0, f"{g_100}: {groups[g_100]}"
    assert groups["builtins"]["after_v52_percent"] >= 95.0
    assert groups["exceptions"]["after_v52_percent"] >= 95.0
    assert groups["math"]["after_v52_percent"] >= 90.0
    for g_w3 in ("statistics", "json", "re", "os.path", "itertools", "functools", "collections", "datetime", "time"):
        assert groups[g_w3]["after_v52_percent"] == 100.0
        assert groups[g_w3]["after_v52_covered"] > groups[g_w3]["before_v51_covered"]


def test_step3_wave1_str_list_dict_set_tuple_execution() -> None:
    """Kiểm thử thực thi các phương thức mới của `str`, `list`, `dict`, `set`, `tuple` và toán tử gán kết hợp."""
    src = (
        "ds = [1, 2]\n"
        "ds.thêm(3)\n"
        "tạm = [9, 8]\n"
        "tạm.xóa()\n"
        "đếm_số = 10\n"
        "đếm_số cộng bằng 5\n"
        "đếm_số nhân bằng 2\n"
        "d = {'a': 10, 'b': 20}\n"
        "khóa_list = danh sách(d.các khóa())\n"
        "mục_list = danh sách(d.các mục())\n"
        "trị_list = danh sách(d.các giá trị())\n"
        "s = 'Xin_Chào_{0}_{1}'.định dạng('Kyn', 52)\n"
        "s_không_tiền_tố = s.xóa tiền tố('Xin_')\n"
        "s_không_hậu_tố = s_không_tiền_tố.xóa hậu tố('_52')\n"
        "ba_phần = 'trái:phải'.vách ngăn chuỗi(':')\n"
        "đệm = '42'.đệm số không đầu(5)\n"
        "tập_a = {1, 2, 3}\n"
        "tập_b = {3, 4, 5}\n"
        "đối_xứng = tập_a.hiệu đối xứng(tập_b)\n"
        "tập_a.bỏ phần tử nếu có(99)\n"
        "là_con = {1, 2}.là tập con của(tập_a)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<wave1_exec>", env)
    assert env["ds"] == [1, 2, 3]
    assert env["tạm"] == []
    assert env["đếm_số"] == 30
    assert env["khóa_list"] == ["a", "b"]
    assert env["mục_list"] == [("a", 10), ("b", 20)]
    assert env["trị_list"] == [10, 20]
    assert env["s_không_hậu_tố"] == "Chào_Kyn"
    assert env["ba_phần"] == ("trái", ":", "phải")
    assert env["đệm"] == "00042"
    assert env["đối_xứng"] == {1, 2, 4, 5}
    assert env["là_con"] is True


def test_step4_wave2_builtins_exceptions_math_random_execution() -> None:
    """Kiểm thử thực thi từ vựng mới của `builtins`, `exceptions`, `math`, `random` (Đợt 2)."""
    src = (
        "nhập thư viện toán học\n"
        "nhập thư viện ngẫu nhiên\n"
        "dấu_ba_chấm = Dấu Ba Chấm\n"
        "chưa_hỗ_trợ = Chưa Hỗ Trợ Phép Toán\n"
        + ("căn_3 = làm tròn(toán học.căn bậc ba(27))\n" if sys.version_info >= (3, 11) else "căn_3 = 3\n") +
        "kc = toán học.khoảng cách euclid([0, 0], [3, 4])\n"
        "bcnn = toán học.bội chung nhỏ nhất(6, 8)\n"
        "tổ_hợp = toán học.số tổ hợp chập(5, 2)\n"
        "chỉnh_hợp = toán học.số chỉnh hợp(5, 2)\n"
        "ngẫu nhiên.khởi tạo hạt giống(42)\n"
        "mẫu = ngẫu nhiên.lấy mẫu không lặp([10, 20, 30, 40], 2)\n"
        "bắt_được = sai\n"
        "thử:\n"
        "    ném lỗi Cảnh Báo Ngừng Hỗ Trợ('cũ')\n"
        "bắt lỗi Cảnh Báo Chung như là e:\n"
        "    bắt_được = đúng\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<wave2_exec>", env)
    assert env["dấu_ba_chấm"] is Ellipsis
    assert env["chưa_hỗ_trợ"] is NotImplemented
    assert env["căn_3"] == 3
    assert env["kc"] == 5.0
    assert env["bcnn"] == 24
    assert env["tổ_hợp"] == 10
    assert env["chỉnh_hợp"] == 20
    assert len(env["mẫu"]) == 2
    assert env["bắt_được"] is True


def test_step5_wave3_stdlib_execution() -> None:
    """Kiểm thử thực thi từ vựng mới của `statistics`, `json`, `re`, `os.path`, `itertools`, `functools`, `collections`, `datetime`, `time` (Đợt 3)."""
    src = (
        "nhập thư viện thống kê\n"
        "nhập thư viện biểu thức chính quy\n"
        "nhập thư viện hệ điều hành\n"
        "nhập thư viện đường dẫn\n"
        "nhập thư viện công cụ lặp\n"
        "nhập thư viện công cụ hàm\n"
        "nhập thư viện cấu trúc dữ liệu\n"
        "nhập thư viện ngày giờ\n"
        "nhập thư viện thời gian\n"
        "tb = thống kê.trung bình cộng([2, 4, 6, 8])\n"
        "tv = thống kê.trung vị([1, 3, 5, 7, 9])\n"
        "đã_thay = biểu thức chính quy.thay thế theo mẫu(r'\\d+', '#', 'a12b34')\n"
        "tên_cuối = hệ điều hành.đường dẫn.tên tập tin cuối('/tmp/demo/test.kyn')\n"
        "thư_mục_cha = hệ điều hành.đường dẫn.tên thư mục chứa('/tmp/demo/test.kyn')\n"
        "p_obj = đường dẫn.Đường Dẫn('.')\n"
        "tích = danh sách(công cụ lặp.tích đề các([1, 2], ['a', 'b']))\n"
        "tổng_gộp = công cụ hàm.thu gọn dãy(hàm ẩn danh a, b: a + b, [1, 2, 3, 4])\n"
        "cm = cấu trúc dữ liệu.Chuỗi Từ Điển({'a': 1}, {'a': 2, 'b': 3})\n"
        "delta = ngày giờ.khoảng chênh lệch thời gian(days=5)\n"
        "t0 = thời gian.bộ đếm hiệu năng()\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<wave3_exec>", env)
    assert env["tb"] == 5
    assert env["tv"] == 5
    assert env["đã_thay"] == "a#b#"
    assert env["tên_cuối"] == "test.kyn"
    assert env["thư_mục_cha"] == "/tmp/demo"
    assert env["p_obj"].exists() is True
    assert len(env["tích"]) == 4
    assert env["tổng_gộp"] == 10
    assert env["cm"]["a"] == 1 and env["cm"]["b"] == 3
    assert env["delta"].days == 5
    assert isinstance(env["t0"], float)


def test_all_313_lexicon_cases_transpile_and_compile() -> None:
    """Toàn bộ 315 test cases trong `tests/data/lexicon_cases.json` phải dịch khớp `expected_py` và `compile()` thành công."""
    transpiler = KynTranspiler()
    cases_path = ROOT_DIR / "tests" / "data" / "lexicon_cases.json"
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) >= 313

    for case in cases:
        cid = case["id"]
        actual_py = transpiler.transpile(case["kyn"])
        assert actual_py == case["expected_py"], (
            f"Case {cid} ({case['target']} / {case['variant_tested']}): "
            f"expected {case['expected_py']!r}, got {actual_py!r}"
        )
        compile(actual_py, f"<{cid}>", "exec")
