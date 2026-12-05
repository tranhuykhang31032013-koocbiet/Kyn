"""
Bộ kiểm thử 10 trường hợp biên chuyên sâu (`tests/test_deep_edge_cases.py`).
"""

import asyncio

from kyn.cli import check_kyn_source, execute_kyn_source
from kyn.transpiler import KynTranspiler


def test_edge_01_lambda_inside_list_and_dict_literals() -> None:
    src = (
        "bảng = [\n"
        "    hàm ẩn danh trong: trong + 1,\n"
        "    hàm ẩn danh khi: khi * 2,\n"
        "]\n"
        "kq = bảng[0](10) + bảng[1](5)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<edge_01>", env)
    assert env["kq"] == 21


def test_edge_02_lambda_default_parameter_values_with_vietnamese_keywords() -> None:
    src = "f = hàm ẩn danh x, y=độ dài([1, 2, 3]): x + y\nkq = f(7)\n"
    env: dict = {}
    assert execute_kyn_source(src, "<edge_02>", env)
    assert env["kq"] == 10


def test_edge_03_with_statement_tuple_as_target_and_multi_context() -> None:
    src = (
        "nhập thư viện contextlib\n"
        "với ngữ cảnh contextlib.nullcontext((1, 2)) như là (trong, khi):\n"
        "    kq = trong + khi\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<edge_03>", env)
    assert env["kq"] == 3


def test_edge_04_from_stdlib_import_vietnamese_functions_and_classes() -> None:
    src = (
        "từ thư viện toán học lấy căn bậc hai, giai thừa\n"
        "từ thư viện cấu trúc dữ liệu lấy bộ đếm\n"
        "kq = int(căn bậc hai(16)) + giai thừa(4) + bộ đếm('aab')['a']\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<edge_04>", env)
    assert env["kq"] == 30


def test_edge_05_multi_module_import_protects_keyword_named_modules() -> None:
    tr = KynTranspiler()
    src = "nhập thư viện toán học, hệ thống\nx = toán học.pi\n"
    out = tr.transpile(src)
    assert "import math, sys" in out
    assert "x = math.pi" in out


def test_edge_06_contextual_bo_qua_pass_outside_loop_and_continue_inside_loop() -> None:
    src = (
        "hàm rỗng_ngoài():\n"
        "    bỏ qua\n"
        "đếm = 0\n"
        "lặp với i trong dãy số(4):\n"
        "    nếu i == 2:\n"
        "        bỏ qua\n"
        "    đếm += 1\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<edge_06>", env)
    assert env["đếm"] == 3


def test_edge_07_unaccented_ham_and_lop_function_calls_not_turned_into_keywords() -> None:
    src = (
        "hàm ham(x):\n"
        "    trả về x + 1\n"
        "hàm lop(y):\n"
        "    trả về y * 2\n"
        "kq = ham(3) + lop(4)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<edge_07>", env)
    assert env["kq"] == 12


def test_edge_08_nested_fstring_format_specifier_interpolation() -> None:
    src = (
        "giá_trị = 3.14159\n"
        "độ_rộng = 6\n"
        'kq = f"{làm tròn(giá_trị, 2):>{độ dài([1, 2, 3]) + 3}}"\n'
    )
    env: dict = {}
    assert execute_kyn_source(src, "<edge_08>", env)
    assert env["kq"] == "  3.14"


def test_edge_09_ast_shield_async_for_closure_and_counter_default_arg() -> None:
    src = (
        "hàm đếm_mặc_định(k, b=Bộ Đếm()):\n"
        "    b[k] += 1\n"
        "    trả về b[k]\n"
        "hàm bất đồng bộ tạo_closures():\n"
        "    hàm bất đồng bộ sinh():\n"
        "        lặp với v trong [10, 20]:\n"
        "            nhường giá trị v\n"
        "    ds = []\n"
        "    lặp bất đồng bộ với x trong sinh():\n"
        "        ds.thêm vào cuối(hàm ẩn danh: x)\n"
        "    trả về [f() lặp với f trong ds]\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<edge_09>", env)
    assert env["đếm_mặc_định"]("a") == 1
    assert env["đếm_mặc_định"]("a") == 1
    assert asyncio.run(env["tạo_closures"]()) == [10, 20]


def test_edge_10_contextual_syntax_hints_for_assign_in_if_and_print_no_parens() -> None:
    _, _, _, _, err1 = check_kyn_source("nếu x = 5:\n    bỏ qua\n", "<e1>")
    assert err1 is not None and "==" in err1

    ok2, transpiled2, _, _, err2 = check_kyn_source("cho i trong [1, 2]:\n    bỏ qua\n", "<e2>")
    assert ok2 and err2 is None
    assert transpiled2 is not None and "for i in [1, 2]:" in transpiled2

    _, _, _, _, err3 = check_kyn_source('in "xin chào"\n', "<e3>")
    assert err3 is not None and "ngoặc tròn" in err3
