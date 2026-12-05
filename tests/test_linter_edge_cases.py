"""
Hồi quy Hotfix Kyn v1.0.0 (`tests/test_v721_hotfix.py`).

Bốn lỗi được khóa bằng kiểm thử:
1. `x in (1, 2)`, `a not in (b, c)` không còn bị dịch thành `x print (1, 2)`.
2. Tên thuộc tính trước toán tử (`obj.attr in (...)`) không bị nối thành `attr_in`.
3. W005 báo đúng dòng/cột và tắt được bằng `# noqa: W005`.
4. `scripts/build_single.py --check` chỉ kiểm tra, không tạo tệp tên `--check`,
   đồng thời ghi LF thay vì CRLF.
"""

import importlib.util
import pathlib
import subprocess
import sys

from kyn.linter import lint_source
from kyn.transpiler import DEFAULT_TRANSPILER

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


def _dịch(source: str) -> str:
    python_source, _ = DEFAULT_TRANSPILER.transpile_with_map(source)
    return python_source


def test_membership_in_tuple_is_not_print() -> None:
    source = (
        "hàm kiểm_tra(x):\n"
        "    nếu x in (1, 2):\n"
        "        trả về Đúng\n"
        "    trả về Sai\n"
    )
    python_source = _dịch(source)
    assert "if x in (1, 2):" in python_source
    assert "print (1, 2)" not in python_source
    compile(python_source, "<membership_tuple>", "exec")


def test_not_in_tuple_is_not_print() -> None:
    source = (
        "hàm kiểm_tra(a, b, c):\n"
        "    nếu a not in (b, c):\n"
        "        trả về Đúng\n"
        "    trả về Sai\n"
    )
    python_source = _dịch(source)
    assert "if a not in (b, c):" in python_source
    assert "not print" not in python_source
    compile(python_source, "<not_in_tuple>", "exec")


def test_membership_after_closing_paren_and_string() -> None:
    for expression in ("(a + b) in (1, 2)", '"x" in (1, 2)', "f() in (1, 2)"):
        python_source = _dịch(f"kết_quả = {expression}\n")
        assert expression in python_source, (expression, python_source)
        assert "print (" not in python_source


def test_attribute_before_in_is_not_joined() -> None:
    python_source = _dịch("kết_quả = đối_tượng.thuộc_tính in (1, 2)\n")
    assert "đối_tượng.thuộc_tính in (1, 2)" in python_source
    assert "thuộc_tính_in" not in python_source


def test_in_call_still_works_at_statement_start() -> None:
    assert "print(\"xin chào\")" in _dịch('in("xin chào")\n')
    assert "if print(" in _dịch('nếu in("xin chào"):\n    bỏ qua\n')


def test_multiline_membership_compiles() -> None:
    source = (
        "hàm kiểm_tra(danh_sách, giá_trị):\n"
        "    nếu giá_trị in (\n"
        "        danh_sách,\n"
        "        (1, 2),\n"
        "    ):\n"
        "        trả về Đúng\n"
        "    trả về Sai\n"
    )
    python_source = _dịch(source)
    compile(python_source, "<multiline_membership>", "exec")


def test_w005_reports_assignment_line_and_column() -> None:
    source = "x = 1\nlist = [1, 2]\nprint(list)\n"
    cảnh_báo = [d for d in lint_source(source, nguồn_python=True) if d.mã == "W005"]
    assert len(cảnh_báo) == 1
    assert cảnh_báo[0].dòng == 2
    assert cảnh_báo[0].cột >= 1


def test_w005_can_be_suppressed_by_noqa() -> None:
    source = "x = 1\nlist = [1, 2]  # noqa: W005\nprint(list)\n"
    cảnh_báo = [d for d in lint_source(source, nguồn_python=True) if d.mã == "W005"]
    assert cảnh_báo == []


def _nạp_build_single():
    path = ROOT_DIR / "scripts" / "build_single.py"
    spec = importlib.util.spec_from_file_location("kyn_build_single_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_single_check_mode_does_not_write(tmp_path: pathlib.Path) -> None:
    build = _nạp_build_single()
    target = tmp_path / "kyn_single.py"
    build.build_single_file(target)
    trước = target.read_bytes()
    assert b"\r\n" not in trước
    assert build.main(["--check", str(target)]) == 0
    assert target.read_bytes() == trước
    target.write_text("sai nội dung\n", encoding="utf-8")
    assert build.main(["--check", str(target)]) == 1
    assert target.read_text(encoding="utf-8") == "sai nội dung\n"


def test_build_single_cli_check_does_not_create_dash_file(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "kyn_single.py"
    subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "build_single.py"), str(target)],
        cwd=str(ROOT_DIR),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    kết_quả = subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "build_single.py"), "--check", str(target)],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert kết_quả.returncode == 0, kết_quả.stderr
    assert not (tmp_path / "--check").exists()
    assert not (ROOT_DIR / "--check").exists()


def test_version_is_721() -> None:
    import kyn

    assert kyn.__version__ == "1.0.1001"
    assert "1.0.1001" in (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    assert "1.0.1001" in (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
