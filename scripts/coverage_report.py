#!/usr/bin/env python3
"""
Công cụ đo độ phủ từ vựng tự động của Kyn trên môi trường Python hiện hành (`scripts/coverage_report.py`).
"""

import argparse
import builtins
import collections
import datetime
import functools
import itertools
import json
import math
import os.path
import pathlib
import random
import re
import statistics
import sys
from dataclasses import dataclass

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
import time  # noqa: E402

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kyn.lexicon import (  # noqa: E402
    BASE_VIETNAMESE_DICTIONARY,
    DOT_METHOD_DICTIONARY,
    expand_standard_vietnamese_grammar,
)

SITE_INTERACTIVE_EXCLUSIONS: set[str] = {"copyright", "credits", "license", "help", "exit"}
RANDOM_CLASS_EXCLUSIONS: set[str] = {"Random", "SystemRandom"}
RE_SHORT_FLAG_ALIAS_EXCLUSIONS: set[str] = {"A", "I", "L", "M", "S", "U", "X", "T", "TEMPLATE"}
FUNCTOOLS_NON_CALLABLE_EXCLUSIONS: set[str] = {"WRAPPER_ASSIGNMENTS", "WRAPPER_UPDATES"}
COLLECTION_VN_CLASS_MAP: dict[str, str] = {
    "Counter": "BộĐếm",
    "defaultdict": "TừĐiểnMặcĐịnh",
    "deque": "HàngĐợiHaiĐầu",
    "namedtuple": "BộGiáTrịĐặtTên",
}


@dataclass(frozen=True)
class GroupCoverageResult:
    """Kết quả đo độ phủ của một nhóm API."""

    group_name: str
    wave: str
    total_count: int
    covered_items: tuple[str, ...]
    missing_items: tuple[str, ...]

    @property
    def covered_count(self) -> int:
        return len(self.covered_items)

    @property
    def percentage(self) -> float:
        if self.total_count == 0:
            return 100.0
        return (self.covered_count / self.total_count) * 100.0


def get_fixed_api_denominators() -> list[tuple[str, str, str, list[str]]]:
    """
    Trả về danh sách cố định `(group_name, wave_label, lookup_space, sorted_api_items)`
    trích xuất trực tiếp từ runtime Python hiện hành.
    """
    builtin_non_exc: list[str] = []
    builtin_exc: list[str] = []
    for name in sorted(dir(builtins)):
        if name.startswith("_") or name in SITE_INTERACTIVE_EXCLUSIONS:
            continue
        obj = getattr(builtins, name)
        if isinstance(obj, type) and issubclass(obj, BaseException):
            builtin_exc.append(name)
        else:
            builtin_non_exc.append(name)

    def _public_methods(cls: type) -> list[str]:
        return sorted(m for m in dir(cls) if not m.startswith("_") and callable(getattr(cls, m)))

    math_apis = sorted(m for m in dir(math) if not m.startswith("_"))
    random_apis = sorted(m for m in random.__all__ if m not in RANDOM_CLASS_EXCLUSIONS)
    statistics_apis = sorted(statistics.__all__)
    json_apis = sorted(json.__all__)
    re_apis = sorted(m for m in re.__all__ if m not in RE_SHORT_FLAG_ALIAS_EXCLUSIONS)
    os_path_apis = sorted(
        m for m in os.path.__all__ if callable(getattr(os.path, m, None))
    )
    itertools_apis = sorted(m for m in dir(itertools) if not m.startswith("_"))
    functools_apis = sorted(
        m for m in functools.__all__ if m not in FUNCTOOLS_NON_CALLABLE_EXCLUSIONS
    )
    collections_apis = sorted(collections.__all__)
    datetime_apis = sorted(datetime.__all__)
    time_apis = sorted(
        m for m in dir(time) if not m.startswith("_") and callable(getattr(time, m))
    )

    return [
        ("str", "Wave 1 (Step 3)", "dot", _public_methods(str)),
        ("list", "Wave 1 (Step 3)", "dot", _public_methods(list)),
        ("dict", "Wave 1 (Step 3)", "dot", _public_methods(dict)),
        ("set", "Wave 1 (Step 3)", "dot", _public_methods(set)),
        ("tuple", "Wave 1 (Step 3)", "dot", _public_methods(tuple)),
        ("builtins", "Wave 2 (Step 4)", "base", builtin_non_exc),
        ("exceptions", "Wave 2 (Step 4)", "base", builtin_exc),
        ("math", "Wave 2 (Step 4)", "dot", math_apis),
        ("random", "Wave 2 (Step 4)", "dot", random_apis),
        ("statistics", "Wave 3 (Step 5)", "dot", statistics_apis),
        ("json", "Wave 3 (Step 5)", "dot", json_apis),
        ("re", "Wave 3 (Step 5)", "dot", re_apis),
        ("os.path", "Wave 3 (Step 5)", "dot", os_path_apis),
        ("itertools", "Wave 3 (Step 5)", "dot", itertools_apis),
        ("functools", "Wave 3 (Step 5)", "dot", functools_apis),
        ("collections", "Wave 3 (Step 5)", "both", collections_apis),
        ("datetime", "Wave 3 (Step 5)", "dot", datetime_apis),
        ("time", "Wave 3 (Step 5)", "dot", time_apis),
    ]


def load_baseline_v51_targets() -> tuple[set[str], set[str]]:
    """Nạp tập đích `base_targets` và `dot_targets` của phiên bản gốc Kyn v5.1.0."""
    baseline_path = ROOT_DIR / "scripts" / "baselines" / "lexicon_baseline.json"
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_d = dict(data["BASE"])
    dot_d = dict(data["DOT"])
    expand_standard_vietnamese_grammar(base_d, dot_d)
    return set(base_d.values()), set(dot_d.values())


def compute_coverage_report(use_baseline_v51: bool = False) -> list[GroupCoverageResult]:
    """Tính toán bảng độ phủ cho toàn bộ 18 nhóm API với mẫu số cố định."""
    if use_baseline_v51:
        base_targets, dot_targets = load_baseline_v51_targets()
    else:
        base_targets = set(BASE_VIETNAMESE_DICTIONARY.values())
        dot_targets = set(DOT_METHOD_DICTIONARY.values())
    both_targets = base_targets | dot_targets

    results: list[GroupCoverageResult] = []
    for group_name, wave_label, space, items in get_fixed_api_denominators():
        covered: list[str] = []
        missing: list[str] = []
        for item in items:
            if space == "base":
                is_cov = item in base_targets
            elif space == "dot":
                is_cov = item in dot_targets
            else:
                is_cov = (item in both_targets) or (
                    COLLECTION_VN_CLASS_MAP.get(item, "") in base_targets
                )
            if is_cov:
                covered.append(item)
            else:
                missing.append(item)
        results.append(
            GroupCoverageResult(
                group_name=group_name,
                wave=wave_label,
                total_count=len(items),
                covered_items=tuple(covered),
                missing_items=tuple(missing),
            )
        )
    return results


def format_comparison_table() -> str:
    """Định dạng bảng so sánh độ phủ Trước (v5.1.0) và Sau (v1.0.0)."""
    before_list = compute_coverage_report(use_baseline_v51=True)
    after_list = compute_coverage_report(use_baseline_v51=False)

    lines: list[str] = []
    py_ver = sys.version.split()[0]
    lines.append("=" * 86)
    lines.append(f"  BÁO CÁO ĐỘ PHỦ TỪ VỰNG Kyn: TRƯỚC (v5.1.0) vs SAU (v1.0.0) — Python {py_ver}")
    lines.append("=" * 86)
    lines.append(
        f"{'Nhóm API':<15} | {'Đợt nâng cấp':<16} | {'Trước (v5.1.0)':<18} | {'Sau (v1.0.0)':<18} | {'Thiếu (v1.0.0)'}"
    )
    lines.append("-" * 86)

    tot_denom = 0
    tot_before = 0
    tot_after = 0

    for b_res, a_res in zip(before_list, after_list):
        tot_denom += a_res.total_count
        tot_before += b_res.covered_count
        tot_after += a_res.covered_count
        b_str = f"{b_res.covered_count:>2}/{b_res.total_count:<2} ({b_res.percentage:>5.1f}%)"
        a_str = f"{a_res.covered_count:>2}/{a_res.total_count:<2} ({a_res.percentage:>5.1f}%)"
        miss_str = ", ".join(a_res.missing_items[:4]) if a_res.missing_items else "0 (Đạt 100%)"
        lines.append(
            f"{a_res.group_name:<15} | {a_res.wave:<16} | {b_str:<18} | {a_str:<18} | {miss_str}"
        )

    lines.append("-" * 86)
    b_pct = (tot_before / tot_denom * 100.0) if tot_denom else 100.0
    a_pct = (tot_after / tot_denom * 100.0) if tot_denom else 100.0
    lines.append(
        f"{'TỔNG CỘNG':<15} | {'18 nhóm API':<16} | "
        f"{f'{tot_before}/{tot_denom} ({b_pct:.1f}%)':<18} | "
        f"{f'{tot_after}/{tot_denom} ({a_pct:.1f}%)':<18} | "
        f"{tot_denom - tot_after} mục thiếu"
    )
    lines.append("=" * 86)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Báo cáo độ phủ từ vựng Kyn v1.0.0")
    parser.add_argument("--json", action="store_true", help="Xuất báo cáo dạng JSON")
    args = parser.parse_args()

    if args.json:
        before = {r.group_name: r for r in compute_coverage_report(use_baseline_v51=True)}
        after = {r.group_name: r for r in compute_coverage_report(use_baseline_v51=False)}
        payload = {
            "python_version": sys.version.split()[0],
            "groups": {
                g: {
                    "wave": after[g].wave,
                    "total": after[g].total_count,
                    "before_v51_covered": before[g].covered_count,
                    "before_v51_percent": round(before[g].percentage, 2),
                    "after_v52_covered": after[g].covered_count,
                    "after_v52_percent": round(after[g].percentage, 2),
                    "missing_v52": list(after[g].missing_items),
                }
                for g in after
            },
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(format_comparison_table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
