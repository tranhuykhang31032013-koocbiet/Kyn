#!/usr/bin/env python3
"""
Công cụ kiểm toán tính toàn vẹn của từ điển Kyn v1.0.0 (`scripts/check_lexicon.py`).
"""

import json
import pathlib
import sys

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kyn.lexicon import (  # noqa: E402
    BASE_PHRASE_FLAGS,
    BASE_VIETNAMESE_DICTIONARY,
    DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS,
    DOT_METHOD_DICTIONARY,
    DOT_PHRASE_FLAGS,
    PROTECTED_SINGLE_IDENTIFIERS,
    RAW_BASE_VIETNAMESE_DICTIONARY,
    RAW_DOT_METHOD_DICTIONARY,
    TOPIC_LEXICON_FILENAMES,
    audit_lexicon,
)
from kyn.trie import DEFAULT_DOT_METHOD_TRIE, DEFAULT_KEYWORD_TRIE  # noqa: E402


def validate_topic_files_and_test_cases() -> tuple[bool, list[str]]:
    """Kiểm tra cấu trúc các file từ điển chủ đề và đối chiếu với `tests/data/lexicon_cases.json`."""
    errors: list[str] = []
    lex_dir = ROOT_DIR / "kyn" / "lexicon_files"
    cases_path = ROOT_DIR / "tests" / "data" / "lexicon_cases.json"

    if not lex_dir.is_dir():
        errors.append(f"Không tìm thấy thư mục từ điển: {lex_dir}")
        return False, errors

    seen_base_keys: dict[str, tuple[str, str]] = {}
    seen_dot_keys: dict[str, tuple[str, str]] = {}
    new_v52_entries: list[tuple[str, str, str]] = []
    found_dangerous_words: set[str] = set()

    for fname in TOPIC_LEXICON_FILENAMES:
        fpath = lex_dir / fname
        if not fpath.is_file():
            errors.append(f"Thiếu file từ điển chủ đề bắt buộc: {fname}")
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        meta = data.get("_meta")
        if not isinstance(meta, dict) or not meta.get("version"):
            errors.append(f"File {fname} thiếu `_meta.version`.")

        entries = data.get("entries")
        if not isinstance(entries, list) or not entries:
            errors.append(f"File {fname} không có danh sách `entries` hợp lệ.")
            continue

        for idx, ent in enumerate(entries):
            target = str(ent.get("target", "")).strip()
            variants = ent.get("variants", [])
            flags = ent.get("flags", {})
            ent_ver = str(ent.get("version", ""))

            if not target or not isinstance(variants, list) or not variants:
                errors.append(f"{fname}[{idx}]: Mục rỗng hoặc thiếu `target`/`variants`.")
                continue

            is_dot = bool(flags.get("dot_only", False))
            has_guard = bool(
                flags.get("dot_only")
                or flags.get("call_only")
                or flags.get("annotation_only")
                or flags.get("infix_only")
            )
            store = seen_dot_keys if is_dot else seen_base_keys
            ns_label = "dot" if is_dot else "base"

            if ent_ver == "5.2.0":
                new_v52_entries.append((fname, target, variants[0]))
                if len(variants) < 2 and not (
                    len(variants[0].split()) == 1
                    and variants[0].lower() in DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS
                ):
                    errors.append(
                        f"{fname}: Mục mới {target!r} có ít hơn 2 biến thể tiếng Việt: {variants}"
                    )

            for v in variants:
                clean_v = " ".join(str(v).strip().split())
                if not clean_v:
                    errors.append(f"{fname}: Biến thể rỗng trong mục {target!r}.")
                    continue
                lower_v = clean_v.lower()
                if lower_v in DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS:
                    found_dangerous_words.add(lower_v)
                    if not has_guard:
                        errors.append(
                            f"{fname}: Từ đơn nguy hiểm {clean_v!r} (-> {target!r}) thiếu cờ ngữ cảnh bảo vệ."
                        )
                    if is_dot and not flags.get("call_only", False):
                        errors.append(
                            f"{fname}: Từ đơn sau dấu chấm {clean_v!r} (-> {target!r}) phải bật cả `call_only=true`."
                        )

                if lower_v in store:
                    prev_target, prev_file = store[lower_v]
                    if prev_target != target:
                        errors.append(
                            f"Trùng khóa ({ns_label}) {clean_v!r}: {fname} (-> {target}) đụng độ với {prev_file} (-> {prev_target})."
                        )
                else:
                    store[lower_v] = (target, fname)

    missing_dangerous = DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS - found_dangerous_words
    if missing_dangerous:
        errors.append(
            f"Thiếu khai báo có cờ ngữ cảnh cho các từ đơn nguy hiểm: {sorted(missing_dangerous)}"
        )

    if not cases_path.is_file():
        errors.append(f"Thiếu file kiểm thử từ điển: {cases_path}")
    else:
        cases_data = json.loads(cases_path.read_text(encoding="utf-8"))
        tested_pairs = {
            (c.get("target"), c.get("variant_tested"))
            for c in cases_data.get("cases", [])
        }
        for fname, target, first_var in new_v52_entries:
            if (target, first_var) not in tested_pairs:
                errors.append(
                    f"Mục mới v5.2.0 ({fname}: {target!r} / {first_var!r}) chưa có test case trong lexicon_cases.json."
                )

    return len(errors) == 0, errors


def main() -> int:
    raw_report = audit_lexicon(
        RAW_BASE_VIETNAMESE_DICTIONARY,
        RAW_DOT_METHOD_DICTIONARY,
        PROTECTED_SINGLE_IDENTIFIERS,
        base_flags=BASE_PHRASE_FLAGS,
        dot_flags=DOT_PHRASE_FLAGS,
    )
    expanded_report = audit_lexicon(
        BASE_VIETNAMESE_DICTIONARY,
        DOT_METHOD_DICTIONARY,
        PROTECTED_SINGLE_IDENTIFIERS,
        base_flags=BASE_PHRASE_FLAGS,
        dot_flags=DOT_PHRASE_FLAGS,
    )
    files_ok, file_errors = validate_topic_files_and_test_cases()

    print("=== BÁO CÁO KIỂM TOÁN TỪ ĐIỂN Kyn v1.0.0 ===")
    print(f"- Số file từ điển chủ đề (`kyn/lexicon_files/*.json`): {len(TOPIC_LEXICON_FILENAMES)}")
    print(f"- Từ điển gốc (RAW):      base={raw_report.base_count}, dot={raw_report.dot_count}")
    print(f"- Từ điển mở rộng:        base={expanded_report.base_count}, dot={expanded_report.dot_count}")
    print(
        f"- Tổng nhánh trong Trie:  keyword_trie={DEFAULT_KEYWORD_TRIE.total_phrases} "
        f"(max_depth={DEFAULT_KEYWORD_TRIE.max_depth}), "
        f"dot_trie={DEFAULT_DOT_METHOD_TRIE.total_phrases} "
        f"(max_depth={DEFAULT_DOT_METHOD_TRIE.max_depth})"
    )
    print(f"- Chuỗi tiền tố chồng lấn (được xử lý bởi Greedy Longest-Match): {expanded_report.prefix_chains_count}")

    if not raw_report.is_valid or not expanded_report.is_valid or not files_ok:
        print("\n[LỖI] Phát hiện vi phạm tính toàn vẹn từ điển:", file=sys.stderr)
        for err in file_errors:
            print(f"  - {err}", file=sys.stderr)
        for item in raw_report.empty_entries + expanded_report.empty_entries:
            print(f"  - Mục rỗng: {item}", file=sys.stderr)
        for k_pair, t1, t2 in raw_report.normalized_conflicts + expanded_report.normalized_conflicts:
            print(f"  - Xung đột ánh xạ: {k_pair} -> {t1!r} vs {t2!r}", file=sys.stderr)
        for k_pair, t1, t2 in raw_report.unaccented_conflicts + expanded_report.unaccented_conflicts:
            print(f"  - Xung đột không dấu: {k_pair} -> {t1!r} vs {t2!r}", file=sys.stderr)
        for col in raw_report.protected_collisions + expanded_report.protected_collisions:
            print(f"  - Đụng độ định danh bảo vệ: {col!r}", file=sys.stderr)
        for uw in raw_report.unflagged_dangerous_words + expanded_report.unflagged_dangerous_words:
            print(f"  - Từ đơn nguy hiểm thiếu cờ: {uw}", file=sys.stderr)
        return 1

    print("\n[OK] Từ điển hợp lệ 100%: không trùng lặp, không xung đột, đủ cờ ngữ cảnh và đủ test cases.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
