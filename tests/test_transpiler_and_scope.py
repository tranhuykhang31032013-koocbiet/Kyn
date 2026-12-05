"""
Kiểm thử kiến trúc `KynTranspiler` (mỗi hàm ≤ 60 dòng, an toàn đa luồng) và `LexicalScopeManager` (`tests/test_transpiler_and_scope.py`).
"""

import ast
import inspect
import sys
from concurrent.futures import ThreadPoolExecutor

import kyn.transpiler as transpiler_mod
from kyn.scope import LexicalScopeManager
from kyn.transpiler import KynTranspiler
from tests.run_pytest_compat import skipif


def test_all_transpiler_functions_are_at_most_60_lines() -> None:
    src = inspect.getsource(transpiler_mod)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            line_span = (node.end_lineno or node.lineno) - node.lineno + 1
            assert line_span <= 60, f"Hàm {node.name} dài {line_span} dòng (> 60 dòng)"


def test_lexical_scope_manager_pep8_and_legacy_alias() -> None:
    mgr = LexicalScopeManager(initial_module_vars={"toàn_cục"})
    assert mgr.is_defined("toàn_cục")
    mgr.push_scope("function", 1)
    mgr.add_identifier("cục_bộ")
    assert mgr.is_defined("cục_bộ")
    mgr.pop_Exited_block_scopes(0)
    assert not mgr.is_defined("cục_bộ")


def test_contextual_rules_for_ambiguous_keywords() -> None:
    tr = KynTranspiler()
    code = (
        "nếu x > 0:\n"
        "    in(x)\n"
        "nếu không x == 0:\n"
        "    bỏ qua\n"
        "nếu không:\n"
        "    in(0)\n"
    )
    out = tr.transpile(code)
    assert "if x > 0:" in out
    assert "elif x == 0:\n    pass" in out
    assert "else:\n    print(0)" in out


@skipif(
    sys.version_info < (3, 12),
    reason="Cú pháp f-string PEP 701 thực tế (tái sử dụng dấu nháy kép lồng nhau) chỉ hỗ trợ từ Python 3.12 trở lên",
)
def test_pep701_fstring_real_syntax() -> None:
    tr = KynTranspiler()
    src = 'kq = f"Độ dài: {độ dài(["a", "b"])}"\n'
    out = tr.transpile(src)
    assert out == 'kq = f"Độ dài: {len(["a", "b"])}"\n'


def test_thread_safe_concurrent_transpilation() -> None:
    tr = KynTranspiler()
    snippets = [
        f"hàm f_{i}(x):\n    trả về độ dài(x) cộng {i}\n"
        for i in range(24)
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        outputs = list(pool.map(tr.transpile, snippets))
    for i, out in enumerate(outputs):
        assert out == f"def f_{i}(x):\n    return len(x) + {i}\n"
