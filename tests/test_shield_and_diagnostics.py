"""
Kiểm thử `KynASTSanitizer` (`kyn/shield.py`) và `VietnameseTracebackFormatter` (`kyn/diagnostics.py`).
"""

import ast

from kyn.cli import check_kyn_source, execute_kyn_source
from kyn.diagnostics import SourceRegistry, VietnameseTracebackFormatter
from kyn.runtime import làm_tròn_số_thực, round_float, tính_chuẩn
from kyn.shield import KynASTSanitizer


def test_mutable_default_sentinel_preserves_explicit_none() -> None:
    src = (
        "hàm thêm_mục(x, ds=[]):\n"
        "    nếu ds là rỗng:\n"
        "        trả về rỗng\n"
        "    ds.thêm vào cuối(x)\n"
        "    trả về ds\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<sentinel_test>", env)
    fn = env["thêm_mục"]
    assert fn(1) == [1]
    assert fn(2) == [2]
    assert fn(3, None) is None


def test_implicit_string_concat_warning() -> None:
    code = 'x = "xin " "chào"\n'
    tree = ast.parse(code)
    res = KynASTSanitizer().sanitize_with_warnings(tree, source_code=code)
    assert any("nối chuỗi ngầm định" in w for w in res.warnings)


def test_trailing_comma_single_tuple_warning() -> None:
    code = "điểm_số = 9.5,\n"
    tree = ast.parse(code)
    res = KynASTSanitizer().sanitize_with_warnings(tree, source_code=code)
    assert any("dấu phẩy thừa cuối dòng" in w for w in res.warnings)


def test_round_float_alias_and_behavior() -> None:
    assert làm_tròn_số_thực(0.1 + 0.2) == 0.3
    assert round_float(0.1 + 0.2) == 0.3
    assert tính_chuẩn(0.1 + 0.2) == 0.3
    assert làm_tròn_số_thực(5) == 5


def test_natural_alias_nhu_is_supported_as_as_keyword() -> None:
    src = "thử:\n    x = 1 / 0\nbắt lỗi ChiaChoKhông như e:\n    bỏ qua\n"
    ok, transpiled, _, _, err_report = check_kyn_source(src, "<nhu_alias>")
    assert ok, err_report
    assert transpiled is not None and "except ZeroDivisionError as e" in transpiled


def test_isolated_source_registry_and_formatter() -> None:
    reg1 = SourceRegistry()
    reg2 = SourceRegistry()
    fmt1 = VietnameseTracebackFormatter(reg1)
    fmt2 = VietnameseTracebackFormatter(reg2)
    fmt1.register_source("f.kyn", "dòng 1 của phiên 1\n")
    fmt2.register_source("f.kyn", "dòng 1 của phiên 2\n")
    assert reg1.get_original_line("f.kyn", 1) == "dòng 1 của phiên 1"
    assert reg2.get_original_line("f.kyn", 1) == "dòng 1 của phiên 2"
