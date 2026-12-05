"""
Hệ thống chẩn đoán và định dạng thông báo lỗi tiếng Việt (`kyn/diagnostics.py`).

Tính năng:
- `SourceRegistry`: Lưu trữ ánh xạ dòng mã nguồn `.kyn` gốc, mã Python đã dịch và `SourceMap`
  theo từng phiên (không phụ thuộc biến toàn cục cấp lớp, an toàn đa luồng).
- `VietnameseTracebackFormatter`: Dịch các loại ngoại lệ phổ biến (`SyntaxError`, `IndentationError`,
  `NameError`, `TypeError`, `ValueError`, `ZeroDivisionError`, `IndexError`, `KeyError`, `AttributeError`,
  `FileNotFoundError`, `RecursionError`, `ImportError`...) sang tiếng Việt rõ ràng kèm gợi ý sửa lỗi.
"""

import difflib
import os
import re
import threading
import traceback
from typing import Any

from .lexicon import BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY
from .transpiler import SourceMap


def _normal_path(filename: str) -> str:
    return os.path.normcase(os.path.abspath(filename))


if os.path.basename(__file__) == "kyn_single.py":
    _INTERNAL_FRAME_PATHS = {_normal_path(__file__)}
else:
    _PACKAGE_DIR = os.path.dirname(__file__)
    _INTERNAL_FRAME_PATHS = {
        _normal_path(os.path.join(_PACKAGE_DIR, name))
        for name in ("cli.py", "repl.py", "importer.py")
    }


class SourceRegistry:
    """Bộ lưu trữ mã nguồn gốc `.kyn` và `SourceMap` an toàn đa luồng."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sources: dict[str, list[str]] = {}
        self._transpiled: dict[str, list[str]] = {}
        self._maps: dict[str, SourceMap] = {}

    def register(
        self,
        filename: str,
        original_code: str,
        transpiled_code: str | None = None,
        source_map: SourceMap | None = None,
    ) -> None:
        with self._lock:
            self._sources[filename] = original_code.splitlines()
            if transpiled_code is not None:
                self._transpiled[filename] = transpiled_code.splitlines()
            else:
                self._transpiled.pop(filename, None)
            if source_map is not None:
                self._maps[filename] = source_map
            else:
                self._maps.pop(filename, None)

    def get_original_line(self, filename: str, lineno_1based: int) -> str | None:
        with self._lock:
            lines = self._sources.get(filename)
            if lines and 1 <= lineno_1based <= len(lines):
                return lines[lineno_1based - 1]
            return None

    def get_source_map(self, filename: str) -> SourceMap | None:
        with self._lock:
            return self._maps.get(filename)

    def clear(self) -> None:
        with self._lock:
            self._sources.clear()
            self._transpiled.clear()
            self._maps.clear()


EXCEPTION_TITLES_VI: dict[str, str] = {
    "SyntaxError": "Lỗi Cú Pháp (SyntaxError)",
    "IndentationError": "Lỗi Thụt Đầu Dòng (IndentationError)",
    "TabError": "Lỗi Trộn Lẫn Tab Và Khoảng Trắng (TabError)",
    "NameError": "Lỗi Tên Định Danh Chưa Khai Báo (NameError)",
    "UnboundLocalError": "Lỗi Biến Cục Bộ Chưa Được Gán Giá Trị (UnboundLocalError)",
    "TypeError": "Lỗi Kiểu Dữ Liệu Không Tương Thích (TypeError)",
    "ValueError": "Lỗi Giá Trị Không Hợp Lệ (ValueError)",
    "ZeroDivisionError": "Lỗi Toán Học: Chia Cho Số Không (ZeroDivisionError)",
    "IndexError": "Lỗi Chỉ Số Vượt Quá Phạm Vi Danh Sách (IndexError)",
    "KeyError": "Lỗi Không Tìm Thấy Khóa Trong Từ Điển (KeyError)",
    "AttributeError": "Lỗi Thuộc Tính Không Tồn Tại (AttributeError)",
    "FileNotFoundError": "Lỗi Không Tìm Thấy Tập Tin (FileNotFoundError)",
    "PermissionError": "Lỗi Không Đủ Quyền Truy Cập Tập Tin (PermissionError)",
    "ImportError": "Lỗi Không Thể Nạp Thư Viện (ImportError)",
    "ModuleNotFoundError": "Lỗi Không Tìm Thấy Thư Viện/Module (ModuleNotFoundError)",
    "RecursionError": "Lỗi Đệ Quy Quá Sâu / Tràn Ngăn Xếp (RecursionError)",
    "AssertionError": "Lỗi Kiểm Chứng Điều Kiện Thất Bại (AssertionError)",
    "RuntimeError": "Lỗi Trong Quá Trình Thực Thi (RuntimeError)",
    "StopIteration": "Lỗi Kết Thúc Bộ Lặp (StopIteration)",
    "MemoryError": "Lỗi Tràn Bộ Nhớ (MemoryError)",
    "OverflowError": "Lỗi Tràn Giới Hạn Số Học (OverflowError)",
    "TimeoutError": "Lỗi Quá Thời Gian Chờ (TimeoutError)",
    "KeyboardInterrupt": "Chương Trình Bị Ngắt Bởi Người Dùng (KeyboardInterrupt)",
    "SystemExit": "Chương Trình Kết Thúc Có Chủ Đích (SystemExit)",
    "GeneratorExit": "Bộ Sinh Bị Đóng (GeneratorExit)",
    "BaseExceptionGroup": "Nhóm Ngoại Lệ (BaseExceptionGroup)",
    "ExceptionGroup": "Nhóm Ngoại Lệ (ExceptionGroup)",
}


class VietnameseTracebackFormatter:
    """Bộ định dạng lỗi cú pháp và ngoại lệ thời gian chạy sang tiếng Việt."""

    def __init__(self, registry: SourceRegistry | None = None) -> None:
        self.registry = registry if registry is not None else SourceRegistry()

    def register_source(
        self,
        filename: str,
        original_code: str,
        transpiled_code: str | None = None,
        source_map: SourceMap | None = None,
    ) -> None:
        self.registry.register(filename, original_code, transpiled_code, source_map)

    @staticmethod
    def _build_contextual_syntax_hint(orig_line: str) -> str | None:
        """Phân tích dòng mã gốc `.kyn` bị lỗi cú pháp để đưa ra gợi ý sửa lỗi cụ thể."""
        stripped = orig_line.strip()
        if not stripped:
            return None

        # 2. Phép gán `=` đơn lẻ trong điều kiện `nếu x = 5:`
        if re.match(r"^(nếu|nếu\s+như|còn\s+nếu|trong\s+khi|khi)\s+[^=!<>]+=(?!=)", stripped):
            return (
                "Gợi ý: Bạn đang dùng dấu `=` (gán giá trị) trong biểu thức điều kiện. "
                "Để so sánh bằng, hãy dùng `==` hoặc cụm từ `bằng` / `bằng với`."
            )

        # 2. Gọi `in "chuỗi"` thiếu dấu ngoặc tròn (kiểu Python 2)
        if re.match(r"^(in|in\s+ra|xuất|hiển\s+thị)\s+['\"fF]", stripped):
            return (
                "Gợi ý: Trong Kyn (Python 3), lệnh in ra màn hình là một hàm nên cần có dấu ngoặc tròn, "
                "ví dụ: `in(\"Xin chào\")` hoặc `in ra(\"Xin chào\")`."
            )

        # 3. Thiếu dấu hai chấm `:` ở cuối dòng mở khối
        if re.match(
            r"^(nếu|còn\s+nếu|ngược\s+lại|nếu\s+không|lặp\s+với|với\s+mỗi|trong\s+khi|hàm|định\s+nghĩa|lớp|thử|bắt\s+lỗi|cuối\s+cùng)\b",
            stripped,
        ) and not stripped.endswith(":"):
            return "Gợi ý: Dòng khai báo khối lệnh (`nếu`, `lặp với`, `hàm`, `lớp`, `thử`...) cần kết thúc bằng dấu hai chấm `:`."

        return None

    def format_syntax_error(
        self,
        exc: SyntaxError,
        filename: str,
        original_code: str | None = None,
        source_map: SourceMap | None = None,
    ) -> str:
        """Định dạng lỗi cú pháp / thụt lề sang tiếng Việt với con trỏ `^` khớp cột gốc."""
        exc_type = type(exc).__name__
        title = EXCEPTION_TITLES_VI.get(exc_type, f"Lỗi Cú Pháp ({exc_type})")
        lineno = exc.lineno or 1
        col_transpiled = exc.offset or 1

        orig_line = self.registry.get_original_line(filename, lineno)
        if orig_line is None and original_code is not None:
            src_lines = original_code.splitlines()
            if 1 <= lineno <= len(src_lines):
                orig_line = src_lines[lineno - 1]
        if orig_line is None:
            orig_line = (exc.text or "").rstrip("\r\n")

        smap = source_map or self.registry.get_source_map(filename)
        if smap is not None:
            orig_col = smap.map_transpiled_col_to_original_col(lineno, col_transpiled)
        else:
            orig_col = col_transpiled

        orig_col = max(1, min(orig_col, len(orig_line) + 1))
        caret_line = " " * (orig_col - 1) + "^"

        hint = self._build_contextual_syntax_hint(orig_line)
        lines = [
            "=" * 60,
            f"[THÔNG BÁO LỖI Kyn] {title}",
            "-" * 60,
            f"  -> Tập tin      : '{filename}', tại dòng {lineno}, cột {orig_col}",
            "  -> Dòng bị lỗi  :",
            f"      {orig_line}",
            f"      {caret_line}",
            f"  -> Chi tiết     : Cú pháp không hợp lệ ({exc.msg})",
        ]
        if hint:
            lines.append(f"  -> {hint}")
        lines.append("=" * 60)
        return "\n".join(lines)

    @staticmethod
    def _suggest_for_name_error(
        missing_name: str, active_globals: dict[str, Any] | None = None
    ) -> str | None:
        """Gợi ý tên biến hoặc từ khóa tiếng Việt gần giống khi gặp `NameError`."""
        candidates: list[str] = list(BASE_VIETNAMESE_DICTIONARY.keys())
        if active_globals:
            candidates.extend(
                k for k in active_globals if not k.startswith("_")
            )
        matches = difflib.get_close_matches(missing_name, candidates, n=3, cutoff=0.6)
        if matches:
            return f"Có phải bạn muốn viết: {', '.join(repr(m) for m in matches)}?"
        return None

    @staticmethod
    def _suggest_for_attribute_error(missing_attr: str) -> str | None:
        """Gợi ý tên phương thức tiếng Việt khi gặp `AttributeError`."""
        candidates = list(DOT_METHOD_DICTIONARY.keys()) + list(set(DOT_METHOD_DICTIONARY.values()))
        matches = difflib.get_close_matches(missing_attr, candidates, n=3, cutoff=0.6)
        if matches:
            return f"Gợi ý phương thức gần giống: {', '.join(repr(m) for m in matches)}."
        return None

    def format_runtime_exception(
        self,
        exc: BaseException,
        filename: str,
        active_globals: dict[str, Any] | None = None,
    ) -> str:
        """Định dạng ngoại lệ thời gian chạy sang tiếng Việt kèm Call Stack và gợi ý."""
        if isinstance(exc, SyntaxError):
            return self.format_syntax_error(exc, filename)

        exc_type = type(exc).__name__
        title = EXCEPTION_TITLES_VI.get(exc_type, f"Ngoại Lệ Thời Gian Chạy ({exc_type})")

        tb_frames = traceback.extract_tb(exc.__traceback__)
        user_frames = [
            f for f in tb_frames if _normal_path(f.filename) not in _INTERNAL_FRAME_PATHS
        ]
        if not user_frames:
            user_frames = tb_frames

        stack_lines: list[str] = []
        last_line_no = 1
        last_orig_code = ""
        last_file = filename

        for idx, frame in enumerate(user_frames, 1):
            f_name = frame.filename
            f_line = frame.lineno or 1
            scope_disp = "<chương trình chính>" if frame.name == "<module>" else f"hàm '{frame.name}'"
            orig_code = self.registry.get_original_line(f_name, f_line) or (frame.line or "")
            stack_lines.append(f"    [{idx}] Tập tin '{f_name}', tại dòng {f_line}, trong {scope_disp}:")
            if orig_code:
                stack_lines.append(f"        {orig_code.strip()}")
            last_line_no = f_line
            last_orig_code = orig_code.strip()
            last_file = f_name

        suggestion: str | None = None
        msg_str = str(exc)
        if isinstance(exc, NameError):
            m = re.search(r"name '([^']+)' is not defined", msg_str)
            if m:
                suggestion = self._suggest_for_name_error(m.group(1), active_globals)
        elif isinstance(exc, AttributeError):
            m = re.search(r"has no attribute '([^']+)'", msg_str)
            if m:
                suggestion = self._suggest_for_attribute_error(m.group(1))

        out = [
            "=" * 60,
            f"[THÔNG BÁO LỖI Kyn] {title}",
            "-" * 60,
            "  Dấu vết ngăn xếp lời gọi (Call Stack):",
            *stack_lines,
            "-" * 60,
            f"  -> Dòng bị lỗi : Dòng {last_line_no} (trong '{last_file}')",
        ]
        if last_orig_code:
            out.append(f"  -> Code gốc    : {last_orig_code}")
        out.append(f"  -> Nguyên nhân : {msg_str}")
        if suggestion:
            out.append(f"  -> Gợi ý       : {suggestion}")
        out.append("=" * 60)
        return "\n".join(out)


DEFAULT_SOURCE_REGISTRY = SourceRegistry()
DEFAULT_TRACEBACK_FORMATTER = VietnameseTracebackFormatter(DEFAULT_SOURCE_REGISTRY)
