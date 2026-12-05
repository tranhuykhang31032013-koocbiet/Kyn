#!/usr/bin/env python3
"""
Công cụ đóng gói toàn bộ package `kyn/` thành một tập tin độc lập `kyn_single.py`
không phụ thuộc tập tin ngoài (`scripts/build_single.py`).
"""

import argparse
import os
import pathlib
import re
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

PKG_DIR = ROOT_DIR / "kyn"
DEFAULT_OUT = ROOT_DIR / "kyn_single.py"

MODULE_ORDER = [
    "_version.py",
    "terminal.py",
    "tensor.py",
    "gui.py",
    "ai.py",
    "dataframe.py",
    "crypto.py",
    "optimizer.py",
    "cache.py",
    "web_framework.py",
    "super_runtime.py",
    "super_syntax.py",
    "super_ast.py",
    "fixes.py",
    "runtime.py",
    "formatter.py",
    "profiler.py",
    "lexicon.py",
    "trie.py",
    "scope.py",
    "rules.py",
    "transpiler.py",
    "html_exporter.py",
    "shield.py",
    "diagnostics.py",
    "importer.py",
    "repl.py",
    "doctor.py",
    "bench.py",
    "scaffold.py",
    "linter.py",
    "web_server.py",
    "lsp.py",
    "cli.py",
]


def _build_embedded_lexicon_snippet() -> str:
    """Tạo đoạn mã nhúng trực tiếp dữ liệu từ điển và cờ ngữ cảnh vào `kyn_single.py`."""
    from kyn.lexicon import load_topic_lexicon_files

    _, base_d, dot_d, base_flags, dot_flags, meta_sets = load_topic_lexicon_files()
    base_flags_tuples = {
        k: (f.dot_only, f.call_only, f.annotation_only, f.infix_only)
        for k, f in base_flags.items()
    }
    dot_flags_tuples = {
        k: (f.dot_only, f.call_only, f.annotation_only, f.infix_only)
        for k, f in dot_flags.items()
    }
    return (
        "LEXICON_ENTRIES = []\n"
        f"RAW_BASE_VIETNAMESE_DICTIONARY = {base_d!r}\n"
        f"RAW_DOT_METHOD_DICTIONARY = {dot_d!r}\n"
        f"_RAW_BASE_FLAGS = {base_flags_tuples!r}\n"
        f"_RAW_DOT_FLAGS = {dot_flags_tuples!r}\n"
        "BASE_PHRASE_FLAGS = {k: ContextFlags(*v) for k, v in _RAW_BASE_FLAGS.items()}\n"
        "DOT_PHRASE_FLAGS = {k: ContextFlags(*v) for k, v in _RAW_DOT_FLAGS.items()}\n"
        f"_METADATA_SETS = {meta_sets!r}"
    )


def _strip_internal_imports_and_header(code: str, mod_name: str) -> str:
    """Loại bỏ các dòng `from .xxx import (...)` nội bộ khi ghép thành 1 file."""
    lines = code.splitlines()
    out: list[str] = []
    skip_multiline_import = False

    for line in lines:
        if skip_multiline_import:
            if ")" in line:
                skip_multiline_import = False
            continue
        if re.match(r"^\s*from\s+\.[a-zA-Z0-9_]+\s+import\s+\(", line):
            if ")" not in line:
                skip_multiline_import = True
            continue
        if re.match(r"^\s*from\s+\.[a-zA-Z0-9_]+\s+import\s+", line):
            continue
        if line.startswith(("# -*- coding:", "#!/usr/bin/env")):
            continue
        if line.strip() == "from __future__ import annotations":
            continue
        out.append(line)

    body = "\n".join(out)
    if mod_name == "lexicon.py":
        target_block = (
            "(\n"
            "    LEXICON_ENTRIES,\n"
            "    RAW_BASE_VIETNAMESE_DICTIONARY,\n"
            "    RAW_DOT_METHOD_DICTIONARY,\n"
            "    BASE_PHRASE_FLAGS,\n"
            "    DOT_PHRASE_FLAGS,\n"
            "    _METADATA_SETS,\n"
            ") = load_topic_lexicon_files()"
        )
        body = body.replace(target_block, _build_embedded_lexicon_snippet())
    return body


def build_single_source() -> str:
    """Sinh toàn bộ nội dung `kyn_single.py` trong bộ nhớ (không ghi đĩa)."""
    chunks = [
        "#!/usr/bin/env python3",
        "# -*- coding: utf-8 -*-",
        "from __future__ import annotations",
        '"""',
        "Tập tin đơn độc lập `kyn_single.py` được đóng gói tự động từ package `kyn/`.",
        "Lưu ý bảo mật: `execute_kyn_source` sử dụng `exec()` trực tiếp (không có sandbox).",
        '"""',
        "",
    ]

    for mod_name in MODULE_ORDER:
        mod_path = PKG_DIR / mod_name
        raw_code = mod_path.read_text(encoding="utf-8")
        cleaned = _strip_internal_imports_and_header(raw_code, mod_name)
        chunks.append(f"# {'=' * 76}")
        chunks.append(f"# MODULE: kyn/{mod_name}")
        chunks.append("# " + "=" * 76 + "\n")
        chunks.append(cleaned.strip())
        chunks.append("\n")

    return "\n".join(chunks)


def build_single_file(
    output_path: pathlib.Path = DEFAULT_OUT,
    *,
    check: bool = False,
) -> pathlib.Path:
    """
    Đóng gói package thành một tệp.

    - `check=True`: chỉ so sánh nội dung sinh ra với tệp hiện có, KHÔNG ghi đĩa.
      Ném `ValueError` nếu khác, `FileNotFoundError` nếu tệp chưa tồn tại.
    - Luôn ghi bằng newline `
` để tránh phình kích thước do CRLF trên Windows.
    """
    full_source = build_single_source()
    output_path = pathlib.Path(output_path)
    if check:
        if not output_path.is_file():
            raise FileNotFoundError(f"Chưa có tệp để kiểm tra: {output_path}")
        existing = output_path.read_text(encoding="utf-8")
        if existing != full_source:
            raise ValueError(
                f"{output_path} KHÔNG khớp nội dung sinh ra; hãy chạy lại build_single.py."
            )
        return output_path

    output_path.write_text(full_source, encoding="utf-8", newline="\n")
    os.chmod(output_path, 0o755)
    return output_path


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = argparse.ArgumentParser(
        description="Đóng gói package kyn/ thành một tệp kyn_single.py độc lập.",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default=str(DEFAULT_OUT),
        help=f"Tệp đầu ra (mặc định: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Chỉ kiểm tra tệp hiện có có khớp nội dung sinh ra hay không; không ghi đĩa.",
    )
    args = parser.parse_args(argv)

    try:
        built = build_single_file(pathlib.Path(args.output), check=args.check)
    except (OSError, ValueError) as exc:
        print(f"[build_single] LỖI: {exc}", file=sys.stderr)
        return 1

    if args.check:
        print(f"[build_single] OK: {built} khớp nội dung sinh ra.")
    else:
        print(f"[build_single] Đã đóng gói thành công: {built} ({built.stat().st_size} bytes)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
