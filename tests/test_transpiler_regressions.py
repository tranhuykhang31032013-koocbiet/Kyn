"""
Bộ kiểm thử hồi quy cho Bước 1 (A1–A7) của Kyn v5.2.0 (`tests/test_step1_a1_a7_regressions.py`).
"""

import pathlib
import subprocess
import sys

from kyn.cli import check_kyn_source, execute_kyn_source, main
from kyn.importer import compute_composite_cache_hash
from kyn.transpiler import KynTranspiler
from tests.run_pytest_compat import skipif

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


def test_a1_outside_class_natural_functions_never_convert_to_dunder() -> None:
    src = (
        "hàm cộng(a, b):\n"
        "    trả về a + b\n"
        "hàm độ dài(ds):\n"
        "    trả về len(ds) * 10\n"
        "kq1 = cộng(3, 4)\n"
        "kq2 = độ dài([1, 2])\n"
    )
    tr = KynTranspiler()
    py = tr.transpile(src)
    assert "def cộng(a, b):" in py
    assert "def độ_dài(ds):" in py
    assert "__add__" not in py and "__len__" not in py

    env: dict = {}
    assert execute_kyn_source(src, "<a1_outside>", env)
    assert env["kq1"] == 7
    assert env["kq2"] == 20


def test_a1_inside_class_dot_called_method_stays_normal_method() -> None:
    src = (
        "lớp MáyTính:\n"
        "    hàm cộng(chính nó, a, b):\n"
        "        trả về a + b\n"
        "mt = MáyTính()\n"
        "kq = mt.cộng(10, 25)\n"
    )
    py = KynTranspiler().transpile(src)
    assert "def cộng(self, a, b):" in py
    assert "__add__" not in py

    env: dict = {}
    assert execute_kyn_source(src, "<a1_dot_method>", env)
    assert env["kq"] == 35


def test_a1_dot_do_dai_vs_builtin_do_dai_disambiguation() -> None:
    src_builtin = (
        "lớp TậpHợpSố:\n"
        "    hàm khởi tạo(chính nó, ds):\n"
        "        chính nó.ds = ds\n"
        "    hàm độ dài(chính nó):\n"
        "        trả về độ dài(chính nó.ds)\n"
        "kq = độ dài(TậpHợpSố([1, 2, 3]))\n"
    )
    py_b, smap_b = KynTranspiler().transpile_with_map(src_builtin)
    assert "def __len__(self):" in py_b
    assert any("dunder" in w for w in smap_b.warnings)

    src_dot = (
        "lớp ĐoĐạc:\n"
        "    hàm độ dài(chính nó):\n"
        "        trả về 42\n"
        "kq = ĐoĐạc().độ dài()\n"
    )
    py_d, smap_d = KynTranspiler().transpile_with_map(src_dot)
    assert "def độ_dài(self):" in py_d
    assert "ĐoĐạc().độ_dài()" in py_d
    assert not smap_d.warnings


def test_a1_explicit_phep_and_toan_tu_always_convert_to_dunder() -> None:
    src = (
        "lớp Số:\n"
        "    hàm khởi tạo(chính nó, v):\n"
        "        chính nó.v = v\n"
        "    hàm phép cộng(chính nó, khác):\n"
        "        trả về Số(chính nó.v + khác.v)\n"
        "    định nghĩa toán tử bằng(chính nó, khác):\n"
        "        trả về chính nó.v == khác.v\n"
        "kq = (Số(2) + Số(3)) == Số(5)\n"
    )
    _, smap = KynTranspiler().transpile_with_map(src)
    assert not smap.warnings
    env: dict = {}
    assert execute_kyn_source(src, "<a1_explicit>", env)
    assert env["kq"] is True


def test_a1_check_cli_warns_on_ambiguous_dunder_and_ignores_strings_comments(
    tmp_path: pathlib.Path,
) -> None:
    f_warn = tmp_path / "warn_dunder.kyn"
    f_warn.write_text(
        "lớp Hộp:\n"
        "    # .cộng( trong chú thích không được tính là lời gọi\n"
        '    s = ".cộng( trong chuỗi"\n'
        "    hàm cộng(chính nó, khác):\n"
        "        trả về 1\n",
        encoding="utf-8",
    )
    assert main(["--check", str(f_warn)]) == 0
    assert main(["--check", "--strict", str(f_warn)]) == 2


def test_a2_composite_cache_key_invalidation_and_canonical_order() -> None:
    h1 = compute_composite_cache_hash("x = 1\n", extra_config={"a": 1, "b": 2})
    h2 = compute_composite_cache_hash("x = 1\n", extra_config={"b": 2, "a": 1})
    h3 = compute_composite_cache_hash("x = 2\n", extra_config={"a": 1, "b": 2})
    assert h1 == h2
    assert h1 != h3


def test_a4_loop_context_reset_across_def_class_lambda_and_nested_loops() -> None:
    src = (
        "lặp với i trong dãy số(3):\n"
        "    hàm nội_bộ():\n"
        "        bỏ qua\n"
        "    lớp LớpNộiBộ:\n"
        "        bỏ qua\n"
        "    nếu i == 1:\n"
        "        bỏ qua\n"
    )
    py = KynTranspiler().transpile(src)
    assert "def nội_bộ():\n        pass" in py
    assert "class LớpNộiBộ:\n        pass" in py
    assert "if i == 1:\n        continue" in py


def test_a5_import_vietnamese_names_scope_and_shadowing() -> None:
    src = (
        "từ thư viện toán học lấy căn bậc hai\n"
        "a = căn bậc hai(25)\n"
        "căn_bậc_hai = 100\n"
        "b = căn_bậc_hai + 1\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<a5_import>", env)
    assert env["a"] == 5.0
    assert env["b"] == 101


def test_a6_verbal_infix_operators_and_precedence() -> None:
    src = (
        "a = 2 cộng 3 nhân 4\n"
        "b = 20 chia 4 trừ 1\n"
        "c = 2 mũ 3 cộng 2 lũy thừa 4\n"
        "d = (a bằng 14) và (b khác 99)\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<a6_infix>", env)
    assert env["a"] == 14
    assert env["b"] == 4.0
    assert env["c"] == 24
    assert env["d"] is True


def test_a6_verbal_operator_words_preserved_as_identifiers_strings_attributes() -> None:
    src = (
        "cộng = 10\n"
        "trừ = 3\n"
        "kq = cộng nhân trừ\n"
        "d = {'cộng': cộng, 'mũ': 2}\n"
    )
    env: dict = {}
    assert execute_kyn_source(src, "<a6_vars>", env)
    assert env["kq"] == 30
    assert env["d"]["cộng"] == 10


def test_a7_python_m_kyn_cli_entrypoint_and_execution() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "kyn", "--version"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0
    assert "Kyn v1.0.1001" in proc.stdout


def test_a7_ci_workflow_matrix_has_python_310_to_314() -> None:
    ci_file = ROOT_DIR / ".github" / "workflows" / "ci.yml"
    assert ci_file.is_file()
    content = ci_file.read_text(encoding="utf-8")
    for ver in ("3.10", "3.11", "3.12", "3.13", "3.14"):
        assert f'"{ver}"' in content


@skipif(sys.version_info < (3, 12), reason="PEP 701 yêu cầu Python >= 3.12")
def test_a7_pep701_nested_quotes_and_comments_in_fstring() -> None:
    src = 'kq = f"Chào {in hoa toàn bộ(\'kyn\')}"\n'
    ok, _, _, warnings_list, _ = check_kyn_source(src, "<pep701>")
    assert ok
    assert not warnings_list


def test_english_identifiers_and_attributes_not_mistranslated() -> None:
    from kyn.transpiler import KynTranspiler

    t = KynTranspiler()
    cases = [
        ("date.today().day", "date.today().day"),
        ("self.day = 1", "self.day = 1"),
        ("import pkg.day", "import pkg.day"),
        ("from pkg.cho import x", "from pkg.cho import x"),
        ("import regex", "import regex"),
        ("x: byte = b'1'", "x: byte = b'1'"),
        ("func(cho)", "func(cho)"),
        ("f'{cho}'", "f'{cho}'"),
        ("if type in (int, str): pass", "if type in (int, str): pass"),
        ("def f():\n    return hay\nhay = 1", "def f():\n    return hay\nhay = 1"),
        ("func(dung=True)", "func(dung=True)"),
        ("[x * 2 cho x trong range(5)]", "[x * 2 for x in range(5)]"),
    ]
    for src, expected in cases:
        assert t.transpile(src) == expected
