"""
Giao diện dòng lệnh (`kyn/cli.py`) và hàm thực thi mã nguồn `execute_kyn_source`.

Hợp đồng mã thoát CLI:
- `0`: Thành công (hoặc `--check` hợp lệ và không vi phạm `--strict`).
- `1`: Lỗi cú pháp, lỗi thời gian chạy, lỗi không tìm thấy tệp hoặc tham số CLI không hợp lệ.
- `2`: Chế độ `--check --strict` phát hiện ít nhất một cảnh báo tĩnh (AST hoặc chuyển đổi dunder mơ hồ).
"""

from __future__ import annotations

# Lazy-loading (Phase 2): module này chỉ import eager stdlib + `cache`
# (nhẹ). Mọi module nặng (transpiler/trie/lexicon, bench, doctor, linter,
# formatter, profiler, repl, runtime, shield, super_*, diagnostics,
# importer, optimizer...) được import trong thân hàm khi thực sự cần,
# nên `import kyn.cli` và `kyn --version/--help` chạy gần như tức thì
# và không kéo theo `ml`/`dataframe`/`gui`/`web_server`/`crypto`.
# Tương thích 100%: các tên từng import ở đây vẫn truy cập được qua
# `__getattr__` (PEP 562) ở cuối phần header.
import argparse
import ast
import importlib as _importlib
import importlib.util
import io
import os
import pathlib
import sys
import tempfile
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .diagnostics import VietnameseTracebackFormatter
    from .transpiler import KynTranspiler, SourceMap

    pass  # Giữ block hợp lệ khi build single-file strip import nội bộ.

from .cache import DEFAULT_CACHE_MANAGER

_LAZY_CLI_EXPORTS: dict[str, tuple[str, str]] = {
    "CYBERPUNK_BANNER": ("kyn.terminal", "CYBERPUNK_BANNER"),
    "DEFAULT_DOT_METHOD_TRIE": ("kyn.trie", "DEFAULT_DOT_METHOD_TRIE"),
    "DEFAULT_KEYWORD_TRIE": ("kyn.trie", "DEFAULT_KEYWORD_TRIE"),
    "DEFAULT_TRACEBACK_FORMATTER": ("kyn.diagnostics", "DEFAULT_TRACEBACK_FORMATTER"),
    "DEFAULT_TRANSPILER": ("kyn.transpiler", "DEFAULT_TRANSPILER"),
    "BASE_VIETNAMESE_DICTIONARY": ("kyn.lexicon", "BASE_VIETNAMESE_DICTIONARY"),
    "DOT_METHOD_DICTIONARY": ("kyn.lexicon", "DOT_METHOD_DICTIONARY"),
    "TOPIC_LEXICON_FILENAMES": ("kyn.lexicon", "TOPIC_LEXICON_FILENAMES"),
    "KynASTSanitizer": ("kyn.shield", "KynASTSanitizer"),
    "KynFormatter": ("kyn.formatter", "KynFormatter"),
    "KynLinter": ("kyn.linter", "KynLinter"),
    "KynProfiler": ("kyn.profiler", "KynProfiler"),
    "KynSmartREPL": ("kyn.repl", "KynSmartREPL"),
    "KynTranspiler": ("kyn.transpiler", "KynTranspiler"),
    "SourceMap": ("kyn.transpiler", "SourceMap"),
    "VietnameseTracebackFormatter": ("kyn.diagnostics", "VietnameseTracebackFormatter"),
    "apply_python_bug_fixes": ("kyn.fixes", "apply_python_bug_fixes"),
    "apply_super_ast_transforms": ("kyn.super_ast", "apply_super_ast_transforms"),
    "init_project": ("kyn.scaffold", "init_project"),
    "inject_runtime_helpers": ("kyn.runtime", "inject_runtime_helpers"),
    "install_kyn_import_hook": ("kyn.importer", "install_kyn_import_hook"),
    "optimize_ast": ("kyn.optimizer", "optimize_ast"),
    "preprocess_super_syntax": ("kyn.super_syntax", "preprocess_super_syntax"),
    "python_to_kyn": ("kyn.transpiler", "python_to_kyn"),
    "run_benchmark": ("kyn.bench", "run_benchmark"),
    "run_kyn_doctor": ("kyn.doctor", "run_kyn_doctor"),
}


def __getattr__(name: str):  # PEP 562: tương thích truy cập module-level
    loc = _LAZY_CLI_EXPORTS.get(name)
    if loc is None:
        raise AttributeError(f"module 'kyn.cli' has no attribute {name!r}")
    module_name, attr = loc
    mod = _importlib.import_module(module_name)
    value = getattr(mod, attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_CLI_EXPORTS))


def _resolve_lazy(name: str, module_name: str, attr: str):
    """Trả về tên lazy, ưu tiên giá trị đã có trong globals (monkeypatch/single-file).

    - Trong package mode: nếu test/monkeypatch đã đặt `cli.<name>`, dùng nó;
      ngược lại import module thật khi cần.
    - Trong single-file mode: tên đã nằm trong globals (module được ghép
      trước `cli`), nên không cần (và không thể) import lại package.
    """
    if name in globals():
        return globals()[name]
    mod = _importlib.import_module(module_name)
    value = getattr(mod, attr)
    globals()[name] = value
    return value


def _check_and_build_ast(
    source_code: str,
    filename: str = "<string>",
    transpiler: KynTranspiler | None = None,
    formatter: VietnameseTracebackFormatter | None = None,
    fix_python: bool = True,
) -> tuple[bool, str | None, SourceMap, list[str], str | None, ast.AST | None]:
    """
    Kiểm tra tĩnh một lượt duy nhất và trả về cả AST đã làm sạch/sửa lỗi
    để `execute_kyn_source` không phải parse & sanitize lại lần thứ hai.
    """
    from .diagnostics import DEFAULT_TRACEBACK_FORMATTER
    from .fixes import apply_python_bug_fixes
    from .shield import KynASTSanitizer
    from .super_ast import apply_super_ast_transforms
    from .super_syntax import preprocess_super_syntax
    from .transpiler import DEFAULT_TRANSPILER, SourceMap

    tr = transpiler or DEFAULT_TRANSPILER
    fmt = formatter or DEFAULT_TRACEBACK_FORMATTER

    preprocessed_code = preprocess_super_syntax(source_code)
    try:
        byte_stream = preprocessed_code.encode("utf-8")
        import tokenize

        list(tokenize.tokenize(io.BytesIO(byte_stream).readline))
    except IndentationError as ind_err:
        fmt.register_source(filename, source_code)
        return False, None, SourceMap(), [], fmt.format_syntax_error(ind_err, filename, source_code), None
    except Exception as tok_err:
        msg = str(tok_err)
        lno, col = (1, 1)
        if hasattr(tok_err, "args") and len(tok_err.args) >= 2 and isinstance(tok_err.args[1], tuple):
            lno, col = tok_err.args[1][:2]
        syn_err = SyntaxError(msg, (filename, lno, col, None))
        fmt.register_source(filename, source_code)
        return False, None, SourceMap(), [], fmt.format_syntax_error(syn_err, filename, source_code), None

    transpiled, smap = tr.transpile_with_map(source_code)
    fmt.register_source(filename, source_code, transpiled, smap)

    try:
        tree = ast.parse(transpiled, filename=filename, mode="exec")
    except SyntaxError as syn_err:
        err_report = fmt.format_syntax_error(syn_err, filename, source_code, smap)
        return False, transpiled, smap, list(smap.warnings), err_report, None

    sanitizer = KynASTSanitizer()
    san_res = sanitizer.sanitize_with_warnings(tree, source_code=transpiled)
    all_warnings = list(smap.warnings) + list(san_res.warnings)

    fixed_tree = san_res.tree
    if fix_python:
        fixed_tree, fix_warnings = apply_python_bug_fixes(fixed_tree)
        all_warnings.extend(fix_warnings)

    try:
        fixed_tree = apply_super_ast_transforms(fixed_tree, filename=filename)
        compile(fixed_tree, filename=filename, mode="exec")
    except SyntaxError as syn_err:
        err_report = fmt.format_syntax_error(syn_err, filename, source_code, smap)
        return False, transpiled, smap, all_warnings, err_report, None

    return True, transpiled, smap, all_warnings, None, fixed_tree


def check_kyn_source(
    source_code: str,
    filename: str = "<string>",
    transpiler: KynTranspiler | None = None,
    formatter: VietnameseTracebackFormatter | None = None,
    fix_python: bool = True,
) -> tuple[bool, str | None, SourceMap, list[str], str | None]:
    """
    Kiểm tra tĩnh toàn diện mã nguồn `.kyn` (độc lập với bộ nhớ đệm):
    Trả về `(is_valid_syntax, transpiled_code, source_map, all_warnings, formatted_error_or_None)`.
    """
    ok, transpiled, smap, all_warnings, err_report, _ = _check_and_build_ast(
        source_code,
        filename=filename,
        transpiler=transpiler,
        formatter=formatter,
        fix_python=fix_python,
    )
    return ok, transpiled, smap, all_warnings, err_report


def execute_kyn_source(
    source_code: str,
    filename: str = "<kyn_script>",
    custom_globals: dict[str, Any] | None = None,
    show_warnings: bool = True,
    transpiler: KynTranspiler | None = None,
    formatter: VietnameseTracebackFormatter | None = None,
    fix_python: bool = True,
    optimize: bool = False,
    use_cache: bool = True,
) -> bool:
    """
    Biên dịch, qua lá chắn AST, tối ưu hóa và thực thi mã nguồn Kyn bằng `exec()`.
    Hỗ trợ lưu và nạp mã bytecode từ bộ nhớ đệm (.kyn_cache) để tăng tốc thực thi.
    """
    from .diagnostics import DEFAULT_TRACEBACK_FORMATTER
    from .importer import install_kyn_import_hook
    from .optimizer import optimize_ast
    from .runtime import inject_runtime_helpers
    from .transpiler import DEFAULT_TRANSPILER

    tr = transpiler or DEFAULT_TRANSPILER
    fmt = formatter or DEFAULT_TRACEBACK_FORMATTER
    install_kyn_import_hook(transpiler=tr, registry=fmt.registry)

    # Thử nạp từ bộ nhớ đệm nếu filename là tệp thực tế.
    # Khóa cache đã bao gồm optimize/fix_python/cache_tag nên không thể nạp nhầm.
    source_path = pathlib.Path(filename)
    if use_cache and source_path.is_file():
        cached_entry = DEFAULT_CACHE_MANAGER.get_cached_entry(
            source_path,
            source_code,
            optimize=optimize,
            fix_python=fix_python,
            transpiler=tr,
        )
        if cached_entry is not None:
            cached_code, cached_warnings = cached_entry
            if show_warnings and cached_warnings:
                for w in cached_warnings:
                    print(f"[CẢNH BÁO AST Kyn] {w}", file=sys.stderr)
            exec_globals = custom_globals if custom_globals is not None else {"__name__": "__main__"}
            exec_globals.setdefault("__file__", filename)
            inject_runtime_helpers(exec_globals)
            try:
                exec(cached_code, exec_globals)
                return True
            except BaseException as exc:  # kyn: noqa E002
                print(fmt.format_runtime_exception(exc, filename, exec_globals), file=sys.stderr)
                return False

    ok, transpiled, _smap, warnings_list, err_report, fixed_tree = _check_and_build_ast(
        source_code, filename=filename, transpiler=tr, formatter=fmt, fix_python=fix_python
    )
    if not ok or transpiled is None or fixed_tree is None:
        if err_report:
            print(err_report, file=sys.stderr)
        return False

    if show_warnings and warnings_list:
        for w in warnings_list:
            print(f"[CẢNH BÁO AST Kyn] {w}", file=sys.stderr)

    exec_globals = custom_globals if custom_globals is not None else {"__name__": "__main__"}
    exec_globals.setdefault("__file__", filename)
    inject_runtime_helpers(exec_globals)
    try:
        sanitized_tree = fixed_tree
        if optimize:
            sanitized_tree, _ = optimize_ast(sanitized_tree)

        code_obj = compile(sanitized_tree, filename=filename, mode="exec")

        if use_cache and source_path.is_file():
            DEFAULT_CACHE_MANAGER.save_cached_code(
                source_path,
                source_code,
                code_obj,
                warnings_list,
                optimize=optimize,
                fix_python=fix_python,
                transpiler=tr,
            )

        exec(code_obj, exec_globals)
        return True
    except BaseException as exc:  # kyn: noqa E002
        print(fmt.format_runtime_exception(exc, filename, exec_globals), file=sys.stderr)
        return False


def _atomic_write_file(target_path: pathlib.Path, content: str) -> None:
    """Ghi nội dung ra tệp đích một cách nguyên tử (atomic write) để không làm hỏng tệp cũ khi lỗi."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".kyn_out_", suffix=".tmp", dir=str(target_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kyn",
        description=(
            "Kyn — Ngôn ngữ lập trình Python tiếng Việt song ngữ, "
            "từ điển siêu dày 27.000+ từ, tự sửa toàn bộ lỗi ngớ ngẩn của Python và bộ siêu công cụ."
        ),
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="Đường dẫn tập tin mã nguồn .kyn cần chạy hoặc lệnh con (fmt, profile, to-py, to-vn, test, info, repl).",
    )
    parser.add_argument(
        "extra_args",
        nargs="*",
        help="Các tham số bổ sung cho chương trình hoặc lệnh con.",
    )
    parser.add_argument(
        "-c",
        "--command",
        metavar="CMD",
        help="Thực thi chuỗi mã nguồn Kyn trực tiếp từ dòng lệnh (tương tự python -c).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Chỉ kiểm tra cú pháp và cảnh báo tĩnh (không thực thi mã nguồn).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Khi dùng kèm --check, trả mã thoát 2 nếu có bất kỳ cảnh báo tĩnh nào.",
    )
    parser.add_argument(
        "--compile-out",
        metavar="OUTPUT_PY",
        help="Biên dịch tập tin .kyn sang tập tin mã nguồn Python (.py) và lưu nguyên tử.",
    )
    parser.add_argument(
        "--show-python",
        action="store_true",
        help="In mã nguồn Python đã dịch ra màn hình trước khi chạy.",
    )
    parser.add_argument(
        "--no-python-fixes",
        action="store_true",
        help="Tắt bộ tự sửa lỗi ngớ ngẩn của Python (except trần, == None, late-binding closure...).",
    )
    parser.add_argument(
        "-p",
        "--profile",
        action="store_true",
        help="Thực thi với bộ phân tích hiệu suất và bộ nhớ (Kyn Profiler).",
    )
    parser.add_argument(
        "-f",
        "--fmt",
        action="store_true",
        help="Định dạng tệp mã nguồn theo chuẩn Kyn Style Guide.",
    )
    parser.add_argument(
        "--to-vn",
        action="store_true",
        help="Chuyển đổi tệp Python (.py) sang mã nguồn Kyn tiếng Việt.",
    )
    parser.add_argument(
        "-O",
        "--opt",
        "--optimize",
        action="store_true",
        dest="optimize",
        help="Bật bộ tối ưu hóa cây AST (Constant Folding, Dead Code Elimination).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Tắt bộ nhớ đệm bytecode (.kyn_cache), buộc biên dịch lại từ đầu.",
    )
    parser.add_argument(
        "-s",
        "--sandbox",
        action="store_true",
        help="Chạy mã nguồn trong chế độ sandbox hạn chế I/O và module hệ thống",
    )
    parser.add_argument(
        "--cache-strict",
        action="store_true",
        help="Biến lỗi đọc/ghi cache thành CacheError thay vì chỉ cảnh báo.",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="store_true",
        help="Hiển thị phiên bản Kyn và thoát.",
    )
    return parser


def _cmd_info(json_output: bool = False) -> int:
    """Hiển thị thông số kỹ thuật Kyn."""
    from ._version import BRIDGE_VERSION, ENGINE_VERSION, ML_VERSION
    from .lexicon import BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY, TOPIC_LEXICON_FILENAMES
    from .terminal import CYBERPUNK_BANNER
    from .transpiler import KynTranspiler
    from .trie import DEFAULT_DOT_METHOD_TRIE, DEFAULT_KEYWORD_TRIE

    if json_output:
        import json as _json
        import platform as _platform

        print(_json.dumps({
            "kyn": BRIDGE_VERSION,
            "bridge": BRIDGE_VERSION,
            "engine": ENGINE_VERSION,
            "ml": ML_VERSION,
            "python": _platform.python_version(),
            "platform": _platform.platform(),
            "lexicon_base": len(BASE_VIETNAMESE_DICTIONARY),
            "lexicon_dot": len(DOT_METHOD_DICTIONARY),
            "trie_phrases": DEFAULT_KEYWORD_TRIE.total_phrases + DEFAULT_DOT_METHOD_TRIE.total_phrases,
        }, ensure_ascii=False, indent=2))
        return 0
    print(CYBERPUNK_BANNER)
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║      THÔNG SỐ KỸ THUẬT Kyn v1.0.0                                     ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(f"  • Phiên bản Kyn         : {KynTranspiler.VERSION} (bridge {BRIDGE_VERSION} / engine {ENGINE_VERSION} / ml {ML_VERSION})")
    print(f"  • Nền tảng Python        : {sys.version.split()[0]}")
    print(f"  • Số tệp từ điển chủ đề  : {len(TOPIC_LEXICON_FILENAMES)}")
    print(f"  • Tổng từ khóa cơ sở     : {len(BASE_VIETNAMESE_DICTIONARY):,} từ")
    print(f"  • Phương thức sau dấu '.' : {len(DOT_METHOD_DICTIONARY):,} cụm")
    print(f"  • Nhánh cây Trie từ khóa : {DEFAULT_KEYWORD_TRIE.total_phrases:,} nhánh")
    print(f"  • Nhánh cây Trie phương thức : {DEFAULT_DOT_METHOD_TRIE.total_phrases:,} nhánh")
    print("  • Các tính năng & Công cụ tối thượng :")
    print("      ✓ Cú pháp tiếng Việt tự nhiên 100% (hàm, lớp, lặp với, nếu, thử, với...)")
    print("      ✓ Lập trình bất đồng bộ (async/await), đa luồng, cơ sở dữ liệu SQLite")
    print("      ✓ Tự động sửa lỗi ngớ ngẩn Python (late-binding, mutable default, except:...)")
    print("      ✓ Bộ công cụ tích hợp: Formatter, Profiler, Reverse Transpiler, Smart REPL")
    print("      ✓ AST Optimizer & Constant Folding: Gấp hằng số, loại trừ nhánh chết")
    print("      ✓ Bytecode Cache Engine (.kync): Giảm chi phí biên dịch lại nhờ cache nguyên tử")
    print("      ✓ Cỗ máy Mảng & Ma trận (Tensor Engine): Tính toán ma trận, Sigmoid, ReLU thuần")
    print("      ✓ Giao diện Đồ Họa Cửa Sổ Desktop (GUI): ỨngDụngCửaSổ, Nhãn, NútBấm, ÔNhập")
    print("      ✓ Trí tuệ Nhân tạo & Mạng Nơ-ron (AI NeuralNet): Huấn luyện & Dự đoán MLP thuần")
    print("      ✓ Khung Dữ Liệu Bảng Biểu (KhungDữLiệu): Xử lý Data Science CSV/JSON")
    print("      ✓ Bảo mật & An ninh (Crypto): Băm SHA, Mã hóa đối xứng, JWT Token, Mật khẩu")
    print("      ✓ Micro Web Framework (MáyChủWeb): Viết REST API hoàn toàn bằng tiếng Việt")
    print("      ✓ Web IDE Đồ họa tương tác (kyn ide): Soạn thảo và chạy code trên trình duyệt")
    print("      ✓ Xuất ứng dụng Web Standalone (kyn to-html): Chạy offline trên trình duyệt")
    print("      ✓ Linter tĩnh chuyên sâu (kyn lint): bẫy ngữ nghĩa, an ninh, import thừa, độ phức tạp")
    print("      ✓ Bác sĩ chẩn đoán (kyn doctor) & Bộ đo điểm chuẩn (kyn bench)")
    print("      ✓ Khởi tạo dự án mẫu siêu tốc (kyn init <tên_dự_án>)")
    print("──────────────────────────────────────────────────────────────────────")
    return 0


def _cmd_format(target_file: str, write_in_place: bool = False, check_only: bool = False) -> int:
    """Định dạng hoặc kiểm tra style tệp mã nguồn."""
    from .formatter import KynFormatter

    path = pathlib.Path(target_file)
    if not path.is_file():
        print(f"[LỖI] Không tìm thấy tập tin: '{target_file}'", file=sys.stderr)
        return 1
    content = path.read_text(encoding="utf-8")
    formatter = KynFormatter()
    if check_only:
        warnings = formatter.check_format(content)
        if warnings:
            print(f"⚠️ Phát hiện {len(warnings)} vấn đề định dạng trong '{target_file}':")
            for w in warnings:
                print(f"  - {w}")
            return 1
        print(f"✅ Định dạng tệp '{target_file}' hoàn toàn chuẩn xác!")
        return 0

    formatted = formatter.format_source(content)
    if write_in_place:
        if formatted != content:
            path.write_text(formatted, encoding="utf-8")
            print(f"✨ Đã định dạng lại và lưu tệp: '{target_file}'")
        else:
            print(f"✅ Tệp '{target_file}' đã chuẩn, không cần thay đổi.")
    else:
        print(formatted)
    return 0


def _cmd_reverse_transpile(src_py_file: str, out_file: str | None = None) -> int:
    """Dịch mã Python sang Kyn."""
    from .transpiler import python_to_kyn

    path = pathlib.Path(src_py_file)
    if not path.is_file():
        print(f"[LỖI] Không tìm thấy tập tin: '{src_py_file}'", file=sys.stderr)
        return 1
    src = path.read_text(encoding="utf-8")
    vn_code = python_to_kyn(src)
    if out_file:
        out_path = pathlib.Path(out_file)
        _atomic_write_file(out_path, vn_code)
        print(f"🎉 Đã chuyển đổi thành công sang mã nguồn Kyn: '{out_path}'")
    else:
        print(vn_code)
    return 0


def _cmd_test(test_path_str: str | None = None) -> int:
    """Bộ chạy kiểm thử tự động cho Kyn."""
    start_dir = pathlib.Path(test_path_str) if test_path_str else pathlib.Path.cwd()
    if start_dir.is_file():
        test_files = [start_dir]
    elif start_dir.is_dir():
        test_files = sorted(
            list(start_dir.glob("**/test_*.kyn"))
            + list(start_dir.glob("**/test_*.kyn"))
            + list(start_dir.glob("**/kiem_thu*.kyn"))
            + list(start_dir.glob("**/kiem_thu*.kyn"))
            + list(start_dir.glob("**/kiểm_thử*.kyn"))
            + list(start_dir.glob("**/kiểm_thử*.kyn"))
            + list(start_dir.glob("tests/test_*.py"))
        )
    else:
        print(f"[LỖI] Đường dẫn kiểm thử không hợp lệ: '{test_path_str}'", file=sys.stderr)
        return 1

    if not test_files:
        print(f"ℹ️ Không tìm thấy tệp kiểm thử nào trong '{start_dir}'.")
        return 0

    print(f"🔍 Tìm thấy {len(test_files)} tệp kiểm thử. Bắt đầu chạy...\n")
    passed = 0
    failed = 0
    t0 = time.perf_counter()

    for tf in test_files:
        tf_str = str(tf)
        print(f"▶️ Đang kiểm thử: {tf.name}...")
        if tf.suffix in (".kyn", ".kyn"):
            env: dict = {}
            ok = execute_kyn_source(tf.read_text(encoding="utf-8"), filename=tf_str, custom_globals=env)
            if ok:
                passed += 1
                print(f"  ✅ Đạt: {tf.name}")
            else:
                failed += 1
                print(f"  ❌ Hỏng: {tf.name}")
        else:
            # Chạy file kiểm thử Python: ưu tiên pytest, fallback runner thuần stdlib.
            import subprocess

            if importlib.util.find_spec("pytest") is not None:
                lệnh = [sys.executable, "-m", "pytest", tf_str]
            else:
                runner = pathlib.Path(__file__).resolve().parent.parent / "tests" / "run_pytest_compat.py"
                if runner.is_file():
                    lệnh = [sys.executable, str(runner), tf_str]
                else:
                    print("  ❌ Không có pytest và cũng không tìm thấy tests/run_pytest_compat.py", file=sys.stderr)
                    failed += 1
                    continue
            try:
                res = subprocess.run(lệnh, capture_output=True, text=True, encoding="utf-8", timeout=120)
            except subprocess.TimeoutExpired:
                failed += 1
                print(f"  ❌ Hỏng (timeout 120s): {tf.name}", file=sys.stderr)
                continue
            if res.returncode == 0:
                passed += 1
                print(f"  ✅ Đạt: {tf.name}")
            else:
                failed += 1
                print(f"  ❌ Hỏng: {tf.name}")
                if res.stdout:
                    print(res.stdout[-2000:])
                if res.stderr:
                    print(res.stderr[-2000:], file=sys.stderr)

    total_time = time.perf_counter() - t0
    print(f"\n{'═' * 60}")
    print(f"📊 KẾT QUẢ KIỂM THỬ: {passed} đạt, {failed} thất bại trong {total_time:.2f}s")
    print(f"{'═' * 60}\n")
    return 1 if failed > 0 else 0


def _cmd_cache(action: str, args: Sequence[str]) -> int:
    """Thống kê hoặc dọn dẹp cache bytecode."""
    thư_mục = pathlib.Path.cwd()
    for a in args:
        if not a.startswith("-"):
            thư_mục = pathlib.Path(a)
            break
    if action == "stats":
        stats = DEFAULT_CACHE_MANAGER.cache_stats(thư_mục)
        print(f"[Kyn Cache] Thư mục: {thư_mục}")
        print(f"  • Số tệp cache : {stats['số_tệp']:,}")
        print(f"  • Tổng dung lượng: {stats['tổng_byte']:,} byte")
        print(f"  • Tuổi lớn nhất  : {stats['tuổi_lớn_nhất_giây'] / 86400:.2f} ngày")
        return 0

    max_age = None
    max_size = None
    if "--max-age-days" in args:
        try:
            max_age = float(args[args.index("--max-age-days") + 1])
        except (IndexError, ValueError):
            print("[LỖI] --max-age-days cần một số.", file=sys.stderr)
            return 1
    if "--max-size-mb" in args:
        try:
            max_size = float(args[args.index("--max-size-mb") + 1])
        except (IndexError, ValueError):
            print("[LỖI] --max-size-mb cần một số.", file=sys.stderr)
            return 1
    if max_age is None and max_size is None:
        print("[LỖI] Cần --max-age-days và/hoặc --max-size-mb.", file=sys.stderr)
        return 1
    đã_xóa = DEFAULT_CACHE_MANAGER.prune_cache(
        thư_mục, max_age_days=max_age, max_size_mb=max_size
    )
    print(f"[Kyn Cache] Đã xóa {đã_xóa} tệp cache trong {thư_mục}.")
    return 0


def _cmd_lint(
    targets: Sequence[str],
    *,
    strict: bool = False,
    json_output: bool = False,
    fix: bool = False,
    select: Sequence[str] | None = None,
    ignore: Sequence[str] | None = None,
) -> int:
    """Lint một hoặc nhiều tệp/thư mục `.kyn`/`.py`, in báo cáo và trả mã thoát chuẩn."""
    import json

    from .linter import KynLinter, fix_source

    linter = KynLinter()
    files: list[pathlib.Path] = []
    for target in targets:
        p = pathlib.Path(target)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(
                f for f in list(p.rglob("*.kyn")) + list(p.rglob("*.pvn")) + list(p.rglob("*.py"))
                if "__pycache__" not in f.parts
                and ".kyn_cache" not in f.parts
                and f.name != "kyn_single.py"
            ))
        else:
            print(f"[LỖI] Không tìm thấy đường dẫn: '{target}'", file=sys.stderr)
            return 1

    if not files:
        print("ℹ️ Không tìm thấy tệp `.kyn`/`.kyn`/`.py` nào để lint.")
        return 0

    tất_cả = []
    tổng_lỗi = tổng_cảnh_báo = tổng_gợi_ý = 0
    tổng_fixed = 0
    sel = set(select) if select else None
    ign = set(ignore) if ignore else set()
    def _giữ_lại(diag) -> bool:
        m = getattr(diag, "mã", "")
        if m in ign:
            return False
        if sel is not None and m not in sel:
            return False
        return True
    for f in files:
        try:
            if fix:
                src0 = f.read_text(encoding="utf-8")
                src_fixed = fix_source(src0)
                if src_fixed != src0:
                    _atomic_write_file(f, src_fixed)
                    tổng_fixed += 1
            kết_quả = linter.lint_file(f)
            if sel is not None or ign:
                import dataclasses as _dc
                filtered = tuple(c for c in kết_quả.chẩn_đoán if _giữ_lại(c))
                kết_quả = _dc.replace(kết_quả, chẩn_đoán=filtered)
        except (OSError, UnicodeDecodeError) as exc:
            print(f"[LỖI] Không đọc được '{f}': {exc}", file=sys.stderr)
            return 1
        tất_cả.append(kết_quả)
        tổng_lỗi += kết_quả.số_lỗi
        tổng_cảnh_báo += kết_quả.số_cảnh_báo
        tổng_gợi_ý += kết_quả.số_gợi_ý
        if not json_output:
            print()
            print(f"🔍 {f}")
            if not kết_quả.chẩn_đoán:
                print("  ✅ Không phát hiện vấn đề.")
            for c in kết_quả.chẩn_đoán:
                print(f"  {c}")

    if json_output:
        dữ_liệu = [
            {
                "tệp": kq.tệp,
                "số_lỗi": kq.số_lỗi,
                "số_cảnh_báo": kq.số_cảnh_báo,
                "số_gợi_ý": kq.số_gợi_ý,
                "chẩn_đoán": [c.__dict__ for c in kq.chẩn_đoán],
            }
            for kq in tất_cả
        ]
        print(json.dumps(dữ_liệu, ensure_ascii=False, indent=2))

    dòng_tổng_kết = [
        "",
        "═" * 64,
        (f"📊 KẾT QUẢ LINT: {len(files)} tệp | {tổng_lỗi} lỗi | "
        f"{tổng_cảnh_báo} cảnh báo | {tổng_gợi_ý} gợi ý" + (f" | fixed {tổng_fixed} tệp" if fix else "")),
        "═" * 64,
    ]
    for dòng in dòng_tổng_kết:
        print(dòng, file=sys.stderr if json_output else sys.stdout)
    if fix and tổng_fixed and not json_output:
        print(f"✨ Đã tự sửa {tổng_fixed} tệp (W009/W010/E003).", file=sys.stderr)
    if tổng_lỗi:
        return 1
    if strict and tổng_cảnh_báo:
        return 1
    return 0


def _cmd_test_dispatch(raw_args: Sequence[str]) -> int:
    target_path = raw_args[1] if len(raw_args) > 1 else None
    return _cmd_test(target_path)


def _cmd_to_py(raw_args: Sequence[str]) -> int:
    # `kyn to-py <tệp.kyn> [-o <tệp.py>]` hoặc `kyn compile <tệp.kyn> -o <tệp.py>`
    if len(raw_args) < 2:
        print("Cách dùng: kyn to-py <tệp.kyn> [-o <tệp_ra.py>]", file=sys.stderr)
        return 1
    src_p = pathlib.Path(raw_args[1])
    if not src_p.is_file():
        print(f"[LỖI] Không tìm thấy tập tin: '{raw_args[1]}'", file=sys.stderr)
        return 1
    out_f = None
    if "-o" in raw_args and raw_args.index("-o") + 1 < len(raw_args):
        out_f = raw_args[raw_args.index("-o") + 1]
    src_code = src_p.read_text(encoding="utf-8")
    ok_c, transpiled_c, _sm, warns_c, err_c = check_kyn_source(src_code, filename=str(src_p))
    if not ok_c or transpiled_c is None:
        print(err_c or "[LỖI] Biên dịch thất bại", file=sys.stderr)
        return 1
    if out_f:
        pathlib.Path(out_f).write_text(transpiled_c, encoding="utf-8")
        print(f"[Kyn] Đã biên dịch sang: '{out_f}'")
    else:
        print(transpiled_c)
    return 0


def _cmd_fmt(raw_args: Sequence[str]) -> int:
    if len(raw_args) < 2:
        print("Cách dùng: kyn fmt <tệp.kyn> [--write] [--check]", file=sys.stderr)
        return 1
    target = raw_args[1]
    write = "--write" in raw_args or "-w" in raw_args
    check = "--check" in raw_args or "-c" in raw_args
    return _cmd_format(target, write_in_place=write, check_only=check)


def _parse_codes(raw_args: Sequence[str], flag: str) -> list[str] | None:
    if flag not in raw_args:
        return None
    idx = raw_args.index(flag)
    if idx + 1 >= len(raw_args):
        return []
    return [c.strip() for c in raw_args[idx + 1].split(",") if c.strip()]


def _cmd_lint_args(raw_args: Sequence[str]) -> int:
    if len(raw_args) < 2:
        print("Cách dùng: kyn lint <tệp|thư_mục>... [--strict] [--json] [--fix] [--select S001,...] [--ignore W009,...]", file=sys.stderr)
        return 1
    # Targets = args không phải flag, loại cả giá trị của --select/--ignore
    lint_targets = []
    skip_next = False
    for a in raw_args[1:]:
        if skip_next:
            skip_next = False
            continue
        if a in ("--select", "--ignore"):
            skip_next = True
            continue
        if not a.startswith("-"):
            lint_targets.append(a)
    return _cmd_lint(
        lint_targets,
        strict=("--strict" in raw_args),
        json_output=("--json" in raw_args or "-j" in raw_args),
        fix=("--fix" in raw_args),
        select=_parse_codes(raw_args, "--select"),
        ignore=_parse_codes(raw_args, "--ignore"),
    )



def _cmd_translate(raw_args: Sequence[str]) -> int:
    """Dịch mã nguồn giữa các Language Pack (`kyn translate <file.kyn> --from vi --to en`)."""
    from .transpiler import translate_source

    if len(raw_args) < 2 or raw_args[1] in ("-h", "--help"):
        print("Cách dùng: kyn translate <tệp.kyn> --from <vi|en> --to <vi|en> [-o <tệp_ra>]", file=sys.stderr)
        return 0 if (len(raw_args) >= 2 and raw_args[1] in ("-h", "--help")) else 1

    src_file = raw_args[1]
    src_lang = "vi"
    dst_lang = "en"
    out_file = None
    i = 2
    while i < len(raw_args):
        arg = raw_args[i]
        if arg == "--from" and i + 1 < len(raw_args):
            src_lang = raw_args[i + 1]
            i += 2
        elif arg == "--to" and i + 1 < len(raw_args):
            dst_lang = raw_args[i + 1]
            i += 2
        elif arg in ("-o", "--output") and i + 1 < len(raw_args):
            out_file = raw_args[i + 1]
            i += 2
        else:
            print(f"[LỖI] Tham số không hợp lệ cho translate: '{arg}'", file=sys.stderr)
            return 1

    path = pathlib.Path(src_file)
    if not path.is_file():
        print(f"[LỖI] Không tìm thấy tập tin: '{src_file}'", file=sys.stderr)
        return 1

    try:
        translated = translate_source(path.read_text(encoding="utf-8"), src_lang=src_lang, dst_lang=dst_lang)
    except ValueError as err:
        print(f"[LỖI] {err}", file=sys.stderr)
        return 1

    if out_file:
        _atomic_write_file(pathlib.Path(out_file), translated)
        print(f"[Kyn] Đã dịch ({src_lang} -> {dst_lang}): '{out_file}'")
    else:
        print(translated)
    return 0


def _cmd_to_vn(raw_args: Sequence[str]) -> int:
    if len(raw_args) < 2:
        print("Cách dùng: kyn to-vn <tệp.py> [-o <tệp_ra.kyn>]", file=sys.stderr)
        return 1
    src_file = raw_args[1]
    out_file = None
    if "-o" in raw_args:
        idx = raw_args.index("-o")
        if idx + 1 < len(raw_args):
            out_file = raw_args[idx + 1]
    return _cmd_reverse_transpile(src_file, out_file)


def _cmd_repl(raw_args: Sequence[str]) -> int:
    repl_cls = _resolve_lazy("KynSmartREPL", "kyn.repl", "KynSmartREPL")
    repl = repl_cls()
    return repl.run_interactive()


def _cmd_lsp(raw_args: Sequence[str]) -> int:
    from .lsp import start_lsp_server

    return start_lsp_server()


def _cmd_doctor(raw_args: Sequence[str]) -> int:
    from .doctor import run_kyn_doctor

    return run_kyn_doctor(json_output=("--json" in raw_args))


def _cmd_bench(raw_args: Sequence[str]) -> int:
    from .bench import run_benchmark

    return run_benchmark(json_output=("--json" in raw_args))


def _cmd_init(raw_args: Sequence[str]) -> int:
    init_project = _resolve_lazy("init_project", "kyn.scaffold", "init_project")
    target_name = raw_args[1] if len(raw_args) > 1 else None
    return init_project(target_name)


def _cmd_ide(raw_args: Sequence[str]) -> int:
    from .web_server import start_web_ide

    port = int(raw_args[1]) if len(raw_args) > 1 and raw_args[1].isdigit() else 7890
    srv = start_web_ide(port=port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ Kyn Web IDE.")
    return 0


def _cmd_clear_cache(raw_args: Sequence[str]) -> int:
    n = DEFAULT_CACHE_MANAGER.clear_cache()
    print(f"[Kyn Cache] Đã xóa {n} tệp bộ nhớ đệm bytecode.")
    return 0


def _cmd_cache_stats(raw_args: Sequence[str]) -> int:
    return _cmd_cache("stats", raw_args[1:])


def _cmd_cache_prune(raw_args: Sequence[str]) -> int:
    return _cmd_cache("prune", raw_args[1:])


def _cmd_to_html(raw_args: Sequence[str]) -> int:
    if len(raw_args) < 2:
        print("Cách dùng: kyn to-html <tệp.kyn> [-o <tệp_ra.html>]", file=sys.stderr)
        return 1
    src_path = pathlib.Path(raw_args[1])
    out_p = None
    if "-o" in raw_args:
        idx = raw_args.index("-o")
        if idx + 1 < len(raw_args):
            out_p = pathlib.Path(raw_args[idx + 1])
    from .html_exporter import export_to_html

    res_p = export_to_html(src_path, out_p)
    print(f"[Kyn Web App] Đã xuất bản ứng dụng Web HTML độc lập tại: {res_p}")
    return 0


def _cmd_info_dispatch(raw_args: Sequence[str]) -> int:
    return _cmd_info(json_output=("--json" in raw_args or "-j" in raw_args))


# Bảng điều hướng lệnh con: tên (thường hoá) → handler(raw_args) -> mã thoát.
_SUBCOMMAND_HANDLERS: dict[str, Any] = {
    "info": _cmd_info_dispatch,
    "thông_tin": _cmd_info_dispatch,
    "to-py": _cmd_to_py,
    "sang-py": _cmd_to_py,
    "dich-py": _cmd_to_py,
    "compile": _cmd_to_py,
    "repl": _cmd_repl,
    "tương_tác": _cmd_repl,
    "lsp": _cmd_lsp,
    "language-server": _cmd_lsp,
    "máy_chủ_ngôn_ngữ": _cmd_lsp,
    "fmt": _cmd_fmt,
    "format": _cmd_fmt,
    "định_dạng": _cmd_fmt,
    "lint": _cmd_lint_args,
    "kiểm_tra": _cmd_lint_args,
    "soi": _cmd_lint_args,
    "to-vn": _cmd_to_vn,
    "translate": _cmd_translate,
    "sang-vn": _cmd_to_vn,
    "test": _cmd_test_dispatch,
    "kiểm_thử": _cmd_test_dispatch,
    "doctor": _cmd_doctor,
    "bác_sĩ": _cmd_doctor,
    "chẩn_đoán": _cmd_doctor,
    "bench": _cmd_bench,
    "benchmark": _cmd_bench,
    "đo_hiệu_năng": _cmd_bench,
    "init": _cmd_init,
    "khởi_tạo": _cmd_init,
    "ide": _cmd_ide,
    "web": _cmd_ide,
    "clear-cache": _cmd_clear_cache,
    "xóa_cache": _cmd_clear_cache,
    "cache-stats": _cmd_cache_stats,
    "thống_kê_cache": _cmd_cache_stats,
    "cache-prune": _cmd_cache_prune,
    "dọn_cache": _cmd_cache_prune,
    "to-html": _cmd_to_html,
    "sang-html": _cmd_to_html,
    "f": _cmd_fmt,
    "l": _cmd_lint_args,
    "t": _cmd_test_dispatch,
    "d": _cmd_doctor,
    "b": _cmd_bench,
    "i": _cmd_init,
    "c": _cmd_to_py,
    "h": _cmd_to_html,
}


def _dispatch_subcommand(raw_args: Sequence[str]) -> int | None:
    """Điều hướng lệnh con; trả `None` nếu không khớp (rơi xuống argparse)."""
    if not raw_args:
        return None
    sub = raw_args[0].lower()
    # `kyn <subcommand> --help` -> usage của subcommand, không coi là tệp.
    if len(raw_args) >= 2 and raw_args[1] in ("--help", "-h", "help"):
        print(f"Cách dùng: kyn {sub} ...", file=sys.stderr)
        print("Dùng `kyn --help` để xem hướng dẫn tổng.", file=sys.stderr)
        return 0
    handler = _SUBCOMMAND_HANDLERS.get(sub)
    return handler(raw_args) if handler is not None else None


def _dispatch_help_or_version(raw_args: Sequence[str]) -> int | None:
    """Trả mã thoát nếu là --help/--version ở đầu, ngược lại `None`."""
    if raw_args and raw_args[0] in ("--help", "-h", "help"):
        build_cli_parser().print_help()
        print("\nLệnh con: info, repl, lsp, fmt, lint, to-py, to-vn, translate, to-html, test, doctor, bench, init, ide, cache-stats, clear-cache")
        return 0
    if raw_args and raw_args[0] in ("-v",
        "--version", "-V", "version", "phien_ban"):
        from ._version import BRIDGE_VERSION, ENGINE_VERSION, ML_VERSION

        print(f"Kyn v{BRIDGE_VERSION} (bridge {BRIDGE_VERSION} / engine {ENGINE_VERSION} / ml {ML_VERSION})")
        return 0
    return None


def _configure_streams() -> None:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                continue


def main(argv: Sequence[str] | None = None) -> int:
    _configure_streams()
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    if raw_args and raw_args[0] in ("s", "sb"):
        raw_args = ["--sandbox", *raw_args[1:]]
    elif raw_args and raw_args[0] in ("r", "run"):
        raw_args = raw_args[1:]
    elif raw_args == ["v"]:
        raw_args = ["--version"]

    # --help / -h / help ở đầu: in trợ giúp tổng (tương thích `kyn --help`).
    early = _dispatch_help_or_version(raw_args)
    if early is not None:
        return early

    # Xử lý các lệnh con trực tiếp (subcommands)
    dispatched = _dispatch_subcommand(raw_args)
    if dispatched is not None:
        return dispatched

    return _run_with_parser(raw_args)


def _run_with_parser(raw_args: Sequence[str]) -> int:
    """Đường argparse: `-c` hoặc tệp với --check/--compile-out/--show-python/--profile..."""
    parser = build_cli_parser()
    try:
        if hasattr(parser, "parse_intermixed_args"):
            args = parser.parse_intermixed_args(raw_args)
        else:
            args = parser.parse_args(raw_args)
    except SystemExit as sys_exit:
        return int(sys_exit.code) if isinstance(sys_exit.code, int) else 1

    if getattr(args, "cache_strict", False):
        DEFAULT_CACHE_MANAGER.strict = True

    if args.version:
        from ._version import BRIDGE_VERSION

        print(f"Kyn v{BRIDGE_VERSION}")
        return 0

    source_path = None
    if args.command is not None:
        source_code = args.command
        file_str = "<string>"
    else:
        if not args.file:
            if args.check or args.compile_out:
                print("[LỖI CLI Kyn] Tùy chọn --check / --compile-out yêu cầu chỉ định đường dẫn tập tin .kyn.", file=sys.stderr)
                return 1
            repl_cls = _resolve_lazy("KynSmartREPL", "kyn.repl", "KynSmartREPL")
            repl = repl_cls()
            return repl.run_interactive()

        if args.fmt:
            return _cmd_format(args.file, write_in_place=True)

        if args.to_vn:
            return _cmd_reverse_transpile(args.file, args.compile_out)

        source_path = pathlib.Path(args.file)
        if not source_path.is_file():
            print(f"[LỖI HỆ THỐNG Kyn] Không tìm thấy tập tin: '{args.file}'.", file=sys.stderr)
            return 1

        try:
            source_code = source_path.read_text(encoding="utf-8")
        except OSError as os_err:
            print(f"[LỖI HỆ THỐNG Kyn] Không thể đọc tập tin '{args.file}': {os_err}", file=sys.stderr)
            return 1

        file_str = str(source_path)
    fix_python = not args.no_python_fixes
    ok, transpiled, _, warnings_list, err_report = check_kyn_source(
        source_code, filename=file_str, fix_python=fix_python
    )

    if not ok or transpiled is None:
        if err_report:
            print(err_report, file=sys.stderr)
        return 1

    if args.show_python:
        print(transpiled)

    if args.compile_out:
        out_path = pathlib.Path(args.compile_out)
        try:
            _atomic_write_file(out_path, transpiled)
            print(f"[Kyn] Đã biên dịch thành công sang: '{out_path}'")
        except OSError as os_err:
            print(f"[LỖI HỆ THỐNG Kyn] Không thể ghi tập tin '{out_path}': {os_err}", file=sys.stderr)
            return 1
        if not args.check:
            return 0

    if args.check:
        for w in warnings_list:
            print(f"[CẢNH BÁO KIỂM TRA Kyn] {w}", file=sys.stderr)
        if args.strict and warnings_list:
            print(
                f"[KIỂM TRA NGHIÊM NGẶT THẤT BẠI] Tập tin '{file_str}' có {len(warnings_list)} cảnh báo.",
                file=sys.stderr,
            )
            return 2
        print(f"[OK] Tập tin '{file_str}' hợp lệ cú pháp.")
        return 0

    if source_path is not None:
        parent_dir = str(source_path.resolve().parent)
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)

    if args.profile:
        profiler_cls = _resolve_lazy("KynProfiler", "kyn.profiler", "KynProfiler")
        profiler = profiler_cls()
        profiler.bắt_đầu()
        try:
            run_ok = execute_kyn_source(
                source_code,
                filename=file_str,
                show_warnings=True,
                fix_python=fix_python,
                optimize=args.optimize,
                use_cache=not args.no_cache,
            )
        finally:
            report = profiler.dừng()
            print(report)
        return 0 if run_ok else 1

    if getattr(args, "sandbox", False):
        from .sandbox import execute_sandboxed
        try:
            execute_sandboxed(source_code, filename=file_str)
            return 0
        except Exception as exc:
            print(f"[Kyn Sandbox] {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    run_ok = execute_kyn_source(
        source_code,
        filename=file_str,
        show_warnings=True,
        fix_python=fix_python,
        optimize=args.optimize,
        use_cache=not args.no_cache,
    )
    return 0 if run_ok else 1


if __name__ == "__main__":
    sys.exit(main())
