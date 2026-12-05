"""
Bộ kiểm thử 31 hạng mục hợp đồng hành vi lịch sử của Kyn (10 Core + 15 Regression + 6 Advanced)
(`tests/test_legacy_contract.py`).
"""

import asyncio
import importlib
import pathlib
import sys

from kyn.cli import check_kyn_source, execute_kyn_source, main
from kyn.diagnostics import VietnameseTracebackFormatter
from kyn.importer import KynMetaPathFinder, install_kyn_import_hook
from kyn.repl import KynSmartREPL
from kyn.transpiler import KynTranspiler


def test_core_01_mandatory_bilingual_script() -> None:
    src = (
        "hàm giai_thừa(n):\n"
        "    nếu n nhỏ hơn hoặc bằng 1:\n"
        "        trả về 1\n"
        "    ngược lại:\n"
        "        trả về n * giai_thừa(n - 1)\n"
        "kq = giai_thừa(5)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<core_01>", env)
    assert env["kq"] == 120


def test_core_02_greedy_longest_match_and_string_comment_safety() -> None:
    tr = KynTranspiler()
    src = 'in ra màn hình("nếu không phải là trong chuỗi") # nếu không phải là trong chú thích\n'
    out = tr.transpile(src)
    assert out == 'print("nếu không phải là trong chuỗi") # nếu không phải là trong chú thích\n'


def test_core_03_in_keyword_lookahead() -> None:
    tr = KynTranspiler()
    src = "lặp với x trong [1, 2, 3]:\n    in(x)\n"
    out = tr.transpile(src)
    assert out == "for x in [1, 2, 3]:\n    print(x)\n"


def test_core_04_oop_inheritance_loops_and_builtins() -> None:
    src = (
        "lớp HìnhHọc:\n"
        "    hàm khởi tạo(chính nó, tên):\n"
        "        chính nó.tên = tên\n"
        "lớp HìnhVuông(HìnhHọc):\n"
        "    hàm khởi tạo(chính nó, cạnh):\n"
        "        lớp cha().khởi tạo('Vuông')\n"
        "        chính nó.cạnh = cạnh\n"
        "    hàm diện_tích(chính nó):\n"
        "        trả về chính nó.cạnh ** 2\n"
        "hv = HìnhVuông(6)\n"
        "dt = hv.diện_tích()\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<core_04>", env)
    assert env["dt"] == 36


def test_core_05_pep451_import_hook(tmp_path: pathlib.Path) -> None:
    install_kyn_import_hook()
    mod_file = tmp_path / "thu_vien_toan_vn.kyn"
    mod_file.write_text("hàm bình_phương(x):\n    trả về x * x\n", encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("thu_vien_toan_vn")
        assert mod.bình_phương(9) == 81
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("thu_vien_toan_vn", None)


def test_core_06_vietnamese_error_formatting_six_types() -> None:
    fmt = VietnameseTracebackFormatter()
    cases = [
        ("1 / 0\n", "Chia Cho Số Không"),
        ("x_chưa_khai_báo + 1\n", "Chưa Khai Báo"),
        ("'a' + 5\n", "Kiểu Dữ Liệu"),
        ("[1, 2][9]\n", "Chỉ Số"),
        ("{'a': 1}['b']\n", "Khóa Trong Từ Điển"),
        ("int('abc')\n", "Giá Trị Không Hợp Lệ"),
    ]
    for code, expected_phrase in cases:
        try:
            exec(compile(code, "<err_test>", "exec"), {})
        except Exception as exc:
            report = fmt.format_runtime_exception(exc, "<err_test>")
            assert expected_phrase in report


def test_core_07_advanced_python_match_async_yield_lambda() -> None:
    src = (
        "hàm sinh_số(n):\n"
        "    lặp với i trong dãy số(n):\n"
        "        nhường giá trị i * 2\n"
        "hàm phân_loại(v):\n"
        "    so khớp mẫu v:\n"
        "        trường hợp 0:\n"
        "            trả về 'không'\n"
        "        trường hợp _:\n"
        "            trả về 'khác'\n"
        "hàm bất đồng bộ lấy_kết_quả():\n"
        "    trả về danh sách(sinh_số(3))\n"
        "f = hàm ẩn danh x: x + 10\n"
        "kq_match = phân_loại(0)\n"
        "kq_lambda = f(5)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<core_07>", env)
    assert env["kq_match"] == "không"
    assert env["kq_lambda"] == 15
    assert asyncio.run(env["lấy_kết_quả"]()) == [0, 2, 4]


def test_core_08_fstring_interpolation_verbal_operators_and_kwargs() -> None:
    src = (
        "ds = [10, 20, 30]\n"
        'chuỗi_kq = f"Tổng={tính tổng(ds)}, Dài={độ dài(ds)}"\n'
        "kiểm = (10 lớn hơn 5) và (20 khác 10)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<core_08>", env)
    assert env["chuỗi_kq"] == "Tổng=60, Dài=3"
    assert env["kiểm"] is True


def test_core_09_architectural_fixes_walrus_kwargs_multiline_fstring() -> None:
    src = (
        "hàm cấu_hình(trong=1, là=2):\n"
        "    trả về trong + là\n"
        "nếu (trong := cấu_hình(trong=5, là=7)) lớn hơn 10:\n"
        "    kq = f'''Giá trị:\n"
        "{trong + độ dài([1, 2])}'''\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<core_09>", env)
    assert env["kq"] == "Giá trị:\n14"


def test_core_10_fuzzy_suggestions_and_stdlib_aliases() -> None:
    src = (
        "nhập thư viện toán học\n"
        "dùng thư viện đường dẫn\n"
        "căn = toán học.căn bậc hai(16)\n"
        'p = đường dẫn.Đường Dẫn(".")\n'
        "tồn_tại = p.tồn tại()\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<core_10>", env)
    assert env["căn"] == 4.0
    assert env["tồn_tại"] is True


def test_reg_01_lexical_scope_vs_control_flow_block() -> None:
    src = (
        "nếu đúng:\n"
        "    trong = 10\n"
        "kq = trong + 5\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<reg_01>", env)
    assert env["kq"] == 15


def test_reg_02_smart_auto_indent_nested_else() -> None:
    repl = KynSmartREPL()
    assert repl.compute_auto_indent_after_line("nếu x > 0:", 0) == 4
    assert repl.should_dedent_current_line("ngược lại:", 4) == 0


def test_reg_03_cli_check_flag_after_filename_does_not_execute(tmp_path: pathlib.Path) -> None:
    marker = tmp_path / "ran.txt"
    script = tmp_path / "script.kyn"
    script.write_text(f"mở tập tin({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    code = main([str(script), "--check"])
    assert code == 0
    assert not marker.exists()


def test_reg_04_atomic_compile_out_preserves_existing_file_on_error(tmp_path: pathlib.Path) -> None:
    out_py = tmp_path / "existing.py"
    out_py.write_text("# original content\n", encoding="utf-8")
    bad_script = tmp_path / "bad.kyn"
    bad_script.write_text("nếu x == :\n    bỏ qua\n", encoding="utf-8")
    code = main(["--compile-out", str(out_py), str(bad_script)])
    assert code == 1
    assert out_py.read_text(encoding="utf-8") == "# original content\n"


def test_reg_05_indentation_error_from_tokenizer_caught() -> None:
    bad_indent = "nếu đúng:\n    x = 1\n  y = 2\n"
    ok, _, _, _, err = check_kyn_source(bad_indent, "<reg_05>")
    assert not ok
    assert err is not None and "IndentationError" in err


def test_reg_06_bracketed_unpacking_assignment() -> None:
    src = "(trong, khi) = (3, 4)\n[và, hoặc] = [5, 6]\nkq = trong + khi + và + hoặc\n"
    env: dict = {}
    assert execute_kyn_source(src, "<reg_06>", env)
    assert env["kq"] == 18


def test_reg_07_single_line_suite_not_confused_with_type_annotation() -> None:
    src = "nếu đúng: in ra('ok')\nngược lại: bỏ qua\n"
    out = KynTranspiler().transpile(src)
    assert "if True: print('ok')" in out
    assert "else: pass" in out


def test_reg_08_multiline_function_signature_parameters() -> None:
    src = (
        "hàm tính_toán(\n"
        "    trong,\n"
        "    khi=10,\n"
        "):\n"
        "    trả về trong + khi\n"
        "kq = tính_toán(5)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<reg_08>", env)
    assert env["kq"] == 15


def test_reg_09_star_and_power_in_default_parameter_expressions() -> None:
    src = (
        "hàm lũy_thừa_mặc_định(a=2*3, b=2**3, *args, **kwargs):\n"
        "    trả về a + b + độ dài(args) + độ dài(kwargs)\n"
        "kq = lũy_thừa_mặc_định(1, 2, 9, k=1)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<reg_09>", env)
    assert env["kq"] == 5


def test_reg_10_self_attribute_and_unpacking_in_for_target() -> None:
    src = (
        "lớp BộChứa:\n"
        "    hàm khởi tạo(chính nó):\n"
        "        chính nó.v = 0\n"
        "    hàm chạy(chính nó):\n"
        "        lặp với chính nó.v, trong trong [(1, 2), (3, 4)]:\n"
        "            bỏ qua\n"
        "        trả về chính nó.v + trong\n"
        "kq = BộChứa().chạy()\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<reg_10>", env)
    assert env["kq"] == 7


def test_reg_11_unclosed_multiline_string_does_not_pollute_session_ids() -> None:
    repl = KynSmartREPL()
    ok = repl.execute_repl_buffer('trong = """chuỗi chưa đóng\n')
    assert not ok
    assert "trong" not in repl.session_identifiers


def test_reg_12_fstring_debug_and_operator_combination() -> None:
    src = 'x = 5\ns = f"{x=}"\n'
    env: dict = {}
    assert execute_kyn_source(src, "<reg_12>", env)
    assert env["s"] == "x=5"


def test_reg_13_caret_column_mapping_on_syntax_error() -> None:
    src = "in ra màn hình(1 + )\n"
    ok, _, _, _, err = check_kyn_source(src, "<reg_13>")
    assert not ok
    assert err is not None and "^" in err


def test_reg_14_meta_path_finder_placed_after_stdlib_pathfinder() -> None:
    finder = install_kyn_import_hook()
    assert isinstance(finder, KynMetaPathFinder)
    path_idx = next(
        (i for i, f in enumerate(sys.meta_path) if getattr(f, "__name__", "") == "PathFinder"),
        -1,
    )
    kyn_idx = sys.meta_path.index(finder)
    if path_idx != -1:
        assert kyn_idx > path_idx


def test_reg_15_compile_out_single_pass_consistency(tmp_path: pathlib.Path) -> None:
    src_file = tmp_path / "src.kyn"
    out_file = tmp_path / "out.py"
    src_file.write_text("hàm chào():\n    trả về 'xin chào'\n", encoding="utf-8")
    assert main(["--compile-out", str(out_file), str(src_file)]) == 0
    assert "def chào():" in out_file.read_text(encoding="utf-8")


def test_adv_01_decorators_dataclass_lru_cache_and_type_hints() -> None:
    src = (
        "@lớp dữ liệu\n"
        "lớp SảnPhẩm:\n"
        "    tên: chuỗi\n"
        "    giá: số nguyên = 100\n"
        "@bộ nhớ đệm lru(maxsize=32)\n"
        "hàm fib(n: số nguyên) -> số nguyên:\n"
        "    trả về n nếu n < 2 ngược lại fib(n - 1) + fib(n - 2)\n"
        "sp = SảnPhẩm('Sách')\n"
        "f10 = fib(10)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<adv_01>", env)
    assert env["sp"].tên == "Sách" and env["sp"].giá == 100
    assert env["f10"] == 55


def test_adv_02_operator_overloading_and_magic_dunders() -> None:
    src = (
        "lớp Vector:\n"
        "    hàm khởi tạo(chính nó, x):\n"
        "        chính nó.x = x\n"
        "    hàm phép cộng(chính nó, khác):\n"
        "        trả về Vector(chính nó.x + khác.x)\n"
        "    hàm phép bằng(chính nó, khác):\n"
        "        trả về chính nó.x == khác.x\n"
        "v = Vector(3) + Vector(4)\n"
        "bằng_nhau = (v == Vector(7))\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<adv_02>", env)
    assert env["bằng_nhau"] is True


def test_adv_03_ast_shield_mutable_default_argument_trap() -> None:
    src = (
        "hàm ghi_nhận(v, bộ_đệm=[]):\n"
        "    bộ_đệm.thêm vào cuối(v)\n"
        "    trả về bộ_đệm\n"
        "lần_1 = ghi_nhận('a')\n"
        "lần_2 = ghi_nhận('b')\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<adv_03>", env)
    assert env["lần_1"] == ["a"]
    assert env["lần_2"] == ["b"]


def test_adv_04_ast_shield_late_binding_closure_in_lambda() -> None:
    src = (
        "các_hàm = []\n"
        "lặp với i trong dãy số(4):\n"
        "    các_hàm.thêm vào cuối(hàm ẩn danh x: x + i)\n"
        "kq = [f(10) lặp với f trong các_hàm]\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<adv_04>", env)
    assert env["kq"] == [10, 11, 12, 13]


def test_adv_05_float_rounding_and_counter_collection() -> None:
    src = (
        "số = làm tròn số thực chuẩn(0.1 + 0.2)\n"
        "đếm = Bộ Đếm(['a', 'b', 'a', 'c', 'a'])\n"
        "đỉnh = đếm.phổ biến nhất(1)[0]\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<adv_05>", env)
    assert env["số"] == 0.3
    assert env["đỉnh"] == ("a", 3)


def test_adv_06_comprehension_and_match_case_keyword_var_guard() -> None:
    src = (
        "ds = [trong * 2 lặp với trong trong [1, 2, 3]]\n"
        "so khớp mẫu 5:\n"
        "    trường hợp khi:\n"
        "        kq = khi + tổng(ds)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<adv_06>", env)
    assert env["kq"] == 17
