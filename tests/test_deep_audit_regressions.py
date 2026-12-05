"""Regression tests for the deep tokenize/transpile/diagnostics audit."""

from __future__ import annotations

import collections
import typing
from collections.abc import Sequence

import pytest

from kyn.ai import MạngNơRon
from kyn.bench import _nạp_hàm_kyn, _tạo_hàm_python
from kyn.cli import check_kyn_source, execute_kyn_source
from kyn.diagnostics import SourceRegistry, VietnameseTracebackFormatter
from kyn.fixes import đếm_phần_tử
from kyn.transpiler import KynTranspiler, SourceMap
from scripts.generate_grammar_lexicon import DOT_ENTRIES
from tests.run_pytest_compat import _resolve_test_files

hypothesis = pytest.importorskip("hypothesis")
pytest.importorskip("hypothesis.strategies")
given = hypothesis.given
st = hypothesis.strategies


def test_condition_assignment_is_not_prescanned_as_multiword_lhs() -> None:
    ok, transpiled, _, _, error = check_kyn_source(
        "nếu x = 5:\n    bỏ qua\n", "<condition_assignment>"
    )

    assert not ok
    assert transpiled is not None
    assert transpiled.startswith("if x = 5:")
    assert error is not None and "==" in error


@given(name=st.from_regex(r"bien_[a-z][a-z0-9_]{0,10}", fullmatch=True))
def test_fuzz_condition_header_survives_arbitrary_identifier(name: str) -> None:
    source = f"nếu {name} = 5:\n    bỏ qua\n"

    transpiled = KynTranspiler().transpile(source)

    assert transpiled.startswith(f"if {name} = 5:")


@pytest.mark.parametrize(
    "source",
    [
        "x = 1; điểm trung bình = 2; kq = điểm trung bình\n",
        "nếu Đúng: điểm trung bình = 3\nkq = điểm trung bình\n",
    ],
    ids=["after_semicolon", "inline_suite"],
)
def test_multiword_assignment_at_legal_statement_boundaries(source: str) -> None:
    env: dict = {}

    assert execute_kyn_source(source, "<statement_boundary>", env)
    assert env["kq"] == env["điểm_trung_bình"]


def test_multiword_annotated_assignment_keeps_name_and_type_alias() -> None:
    source = "điểm trung bình: số nguyên = 4\nkq = điểm trung bình\n"
    env: dict = {}

    assert execute_kyn_source(source, "<multiword_annotation>", env)
    assert env["kq"] == 4
    assert env["điểm_trung_bình"] == 4


def test_source_map_boundary_points_after_original_replacement() -> None:
    source_map = SourceMap({0: [(0, 3, "if")]})

    assert source_map.map_transpiled_col_to_original_col(1, 3) == 4


def test_source_registry_replacement_invalidates_stale_derived_maps() -> None:
    registry = SourceRegistry()
    registry.register(
        "same.kyn",
        "nếu Đúng:\n",
        "if True:\n",
        SourceMap({0: [(0, 3, "if")]}),
    )

    registry.register("same.kyn", "x = (\n")

    assert registry.get_source_map("same.kyn") is None


def test_traceback_keeps_user_module_whose_name_ends_with_importer_py() -> None:
    registry = SourceRegistry()
    formatter = VietnameseTracebackFormatter(registry)
    main_file = "main.kyn"
    module_file = "user_package/importer.py"
    registry.register(main_file, "fail()\n")
    registry.register(module_file, "def fail():\n    return 1 / 0\n")
    namespace: dict = {}

    with pytest.raises(ZeroDivisionError) as caught:
        exec(compile("def fail():\n    return 1 / 0\n", module_file, "exec"), namespace)
        exec(compile("fail()", main_file, "exec"), namespace)

    report = formatter.format_runtime_exception(caught.value, main_file)

    assert "return 1 / 0" in report
    assert f"Dòng 2 (trong '{module_file}')" in report


def test_legacy_multiline_fstring_preserves_physical_lines() -> None:
    literal = 'f"""before {\nđộ dài([1]) +\n1\n} after"""'

    transpiled = KynTranspiler()._transpile_fstring_token(literal)

    assert "len([1])" in transpiled
    assert transpiled.count("\n") == literal.count("\n")
    compile(transpiled, "<legacy_multiline_fstring>", "eval")


def test_counter_public_type_hint_resolves() -> None:
    assert typing.get_type_hints(đếm_phần_tử)["return"] is collections.Counter


def test_stdlib_runner_public_type_hints_resolve() -> None:
    assert typing.get_type_hints(_resolve_test_files)["paths"] == Sequence[str] | None


@pytest.mark.parametrize(
    ("target", "expected_aliases"),
    [
        ("start", {"vị trí bắt đầu", "điểm bắt đầu", "bắt đầu", "khởi chạy"}),
        (
            "format_map",
            {"định dạng theo từ điển", "điền khuôn theo bảng", "định dạng theo bảng"},
        ),
    ],
)
def test_grammar_generator_does_not_lose_duplicate_target_aliases(
    target: str, expected_aliases: set[str]
) -> None:
    assert expected_aliases <= set(DOT_ENTRIES[target])


@pytest.mark.parametrize(
    ("factory", "source"),
    [(_nạp_hàm_kyn, "bỏ qua\n"), (_tạo_hàm_python, "pass\n")],
)
def test_benchmark_rejects_missing_callable_with_type_error(factory, source: str) -> None:
    with pytest.raises(TypeError):
        factory(source, "không_tồn_tại")


def test_model_json_with_wrong_root_type_raises_type_error(tmp_path) -> None:
    model_path = tmp_path / "model.json"
    model_path.write_text("[]", encoding="utf-8")

    with pytest.raises(TypeError):
        MạngNơRon([1, 1]).nạp_mô_hình(model_path)
