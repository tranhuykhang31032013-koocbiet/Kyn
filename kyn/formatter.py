"""
Bộ định dạng mã nguồn Kyn (`kyn/formatter.py`) — Kyn 1.0.0.

Tương tự `black` cho Python nhưng dành cho mã Kyn tiếng Việt.
Chuẩn hóa định dạng mà không thay đổi hành vi chương trình.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from ._version import BRIDGE_VERSION

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)
__all__ = ["KynFormatter", "StyleReport", "check_kyn_style", "format_kyn_file"]

# ---------------------------------------------------------------------------
# Hằng số
# ---------------------------------------------------------------------------

_KEYWORDS_VN = frozenset([
    "hàm", "lớp", "nếu", "không_thì", "nếu_không", "trong", "khi",
    "trả_về", "nhập", "từ", "như", "vượt_qua", "tiếp_tục", "dừng",
    "thử", "bắt", "cuối_cùng", "với", "toàn_cục", "không_cục_bộ",
    "xóa", "khẳng_định", "lambda", "năng_suất", "không_đồng_bộ", "chờ",
    "đúng", "sai", "không", "và", "hoặc",
])

# Toán tử cần có khoảng trắng hai bên
_BINARY_OPS = r"(?<![=!<>])=(?!=)|[+\-*/%&|^]=|[+\-*/%]|[<>]=?|!=|==|//|[&|^~]"

# Biến 1 ký tự truyền thống được phép
_ALLOWED_SINGLE = frozenset("ijknxyz")


# ---------------------------------------------------------------------------
# StyleReport
# ---------------------------------------------------------------------------

@dataclass
class StyleReport:
    """Báo cáo style sau khi kiểm tra."""

    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    passed: bool = True

    def __str__(self) -> str:
        """In báo cáo đẹp bằng tiếng Việt."""
        lines_count = self.stats.get("lines", 0)
        issues = self.stats.get("issues", 0)
        longest = self.stats.get("longest_line", 0)

        sep = "─" * 60
        parts = [
            f"╔{'═' * 58}╗",
            f"║{'BÁO CÁO STYLE KYN':^58}║",
            f"╚{'═' * 58}╝",
            f"  Tổng số dòng  : {lines_count}",
            f"  Dòng dài nhất : {longest} ký tự",
            f"  Số vấn đề     : {issues}",
            sep,
        ]

        if self.errors:
            parts.append("❌ LỖI:")
            for e in self.errors:
                parts.append(f"   {e}")

        if self.warnings:
            parts.append("⚠️  CẢNH BÁO:")
            for w in self.warnings:
                parts.append(f"   {w}")

        kết_quả = "✅ ĐẠT" if self.passed else "❌ KHÔNG ĐẠT"
        parts.append(sep)
        parts.append(f"  Kết quả: {kết_quả}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Lớp chính KynFormatter
# ---------------------------------------------------------------------------

class KynFormatter:
    """Định dạng mã nguồn .kyn theo chuẩn Kyn Style Guide."""

    DEFAULT_MAX_LINE_LENGTH = 88  # giống black
    DEFAULT_INDENT = "    "  # 4 dấu cách

    def __init__(self, max_line_length: int = 88, indent: str = "    ") -> None:
        """Khởi tạo formatter với các tùy chọn."""
        self.max_line_length = max_line_length
        self.indent = indent

    # ------------------------------------------------------------------
    # API công khai
    # ------------------------------------------------------------------

    def format_source(self, source: str) -> str:
        """
        Định dạng mã nguồn, trả về chuỗi đã được định dạng.

        Pipeline: normalize → fix_indentation → fix_spacing →
                  fix_blank_lines → fix_trailing_whitespace
        """
        source = self._normalize_unicode(source)
        lines = source.splitlines()
        lines = self._fix_indentation(lines)
        lines = [self._fix_operator_spacing(ln) for ln in lines]
        lines = self._fix_blank_lines(lines)
        lines = self._fix_trailing_whitespace(lines)
        return "\n".join(lines) + "\n"

    def format_file(self, path: str) -> bool:
        """
        Định dạng tệp .kyn tại chỗ.

        Trả True nếu nội dung đã thay đổi, False nếu giữ nguyên.
        """
        p = Path(path)
        original = p.read_text(encoding="utf-8")
        formatted = self.format_source(original)
        if formatted != original:
            p.write_text(formatted, encoding="utf-8")
            return True
        return False

    def check_format(self, source: str) -> list[str]:
        """
        Kiểm tra định dạng, trả về list cảnh báo style.

        Không thay đổi mã nguồn.
        """
        warnings: list[str] = []
        lines = source.splitlines()
        warnings.extend(self._check_line_length(lines))
        warnings.extend(self._check_naming_convention(source))
        return warnings

    # ------------------------------------------------------------------
    # Bước 1: Chuẩn hóa Unicode
    # ------------------------------------------------------------------

    def _normalize_unicode(self, source: str) -> str:
        """
        Chuẩn hóa Unicode NFC cho toàn bộ file.
        Chuyển tab → 4 dấu cách.
        """
        source = unicodedata.normalize("NFC", source)
        source = source.replace("\t", self.indent)
        return source

    # ------------------------------------------------------------------
    # Bước 2: Chuẩn hóa thụt lề
    # ------------------------------------------------------------------

    def _fix_indentation(self, lines: list[str]) -> list[str]:
        """
        Phát hiện và chuẩn hóa indent không nhất quán (tab vs space).
        Tab còn sót (nếu có) được chuyển thành 4 dấu cách.
        """
        result: list[str] = []
        for ln in lines:
            if "\t" in ln:
                # Chuyển từng tab thành 4 khoảng trắng
                ln = ln.replace("\t", self.indent)
            result.append(ln)
        return result

    # ------------------------------------------------------------------
    # Bước 3: Chuẩn hóa khoảng trắng quanh toán tử
    # ------------------------------------------------------------------

    def _fix_operator_spacing(self, line: str) -> str:
        """
        Chuẩn hóa khoảng trắng quanh toán tử trên một dòng.

        - `a=b` → `a = b`
        - `a+b` → `a + b`
        - `a,b` → `a, b`
        - `f( x )` → `f(x)`
        Không thay đổi string literals và comments.
        """
        # Tách comment cuối dòng ra để bảo vệ
        code_part, comment_part = self._split_comment(line)

        # Bảo vệ string literals
        protected, placeholders = self._protect_strings(code_part)

        # Sửa khoảng trắng thừa trong ngoặc: f( x ) → f(x)
        protected = re.sub(r"\(\s+", "(", protected)
        protected = re.sub(r"\s+\)", ")", protected)

        # Sau dấu phẩy: a,b → a, b
        protected = re.sub(r",(?!\s)", ", ", protected)
        protected = re.sub(r",\s{2,}", ", ", protected)

        # Toán tử gán phức hợp trước (tránh xử lý hai lần)
        protected = re.sub(r"\s*([+\-*/%&|^]=|//=)\s*", r" \1 ", protected)

        # Toán tử so sánh / đẳng thức
        protected = re.sub(r"\s*(==|!=|<=|>=|<(?!=)|>(?!=))\s*", r" \1 ", protected)

        # Toán tử gán đơn (không phải ==, !=, <=, >=)
        protected = re.sub(r"(?<![=!<>+\-*/%&|^])=(?!=)", r" = ", protected)

        # Toán tử số học cơ bản: +, -, *, / (không phải **) nhưng bảo vệ dấu âm
        protected = re.sub(r"(?<=\w)\s*\+\s*(?=\w)", " + ", protected)
        protected = re.sub(r"(?<=\w)\s*-\s*(?=\w)", " - ", protected)
        protected = re.sub(r"(?<=\w)\s*\*(?!\*)\s*(?=\w)", " * ", protected)
        protected = re.sub(r"(?<=\w)\s*/(?!/)\s*(?=\w)", " / ", protected)

        # Dọn khoảng trắng thừa (nhiều space → một space), bảo toàn indent
        indent_m = re.match(r"^(\s*)", protected)
        indent_str = indent_m.group(1) if indent_m else ""
        rest = protected[len(indent_str):]
        rest = re.sub(r"  +", " ", rest)
        protected = indent_str + rest

        # Khôi phục string literals
        result = self._restore_strings(protected, placeholders)
        return result + comment_part

    # ------------------------------------------------------------------
    # Bước 4: Chuẩn hóa dòng trắng
    # ------------------------------------------------------------------

    def _fix_blank_lines(self, lines: list[str]) -> list[str]:
        """
        Chuẩn hóa số dòng trắng:
        - 2 dòng trắng trước/sau định nghĩa hàm/lớp top-level
        - 1 dòng trắng trước method trong class
        - Xóa dòng trắng thừa (>2 liên tiếp)
        """
        result: list[str] = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            stripped = ln.strip()

            is_toplevel_def = bool(re.match(r"^(hàm|lớp|def|class)\s", stripped))
            is_method_def = bool(re.match(r"^\s+(hàm|def)\s", ln)) and not is_toplevel_def

            if is_toplevel_def:
                # Đảm bảo 2 dòng trắng trước
                while result and result[-1].strip() == "":
                    result.pop()
                if result:
                    result.append("")
                    result.append("")
                result.append(ln)
            elif is_method_def:
                # Đảm bảo 1 dòng trắng trước method
                while result and result[-1].strip() == "":
                    result.pop()
                if result:
                    result.append("")
                result.append(ln)
            else:
                # Giới hạn số dòng trắng liên tiếp tối đa là 2
                if stripped == "" and len(result) >= 2:
                    if result[-1].strip() == "" and result[-2].strip() == "":
                        i += 1
                        continue
                result.append(ln)
            i += 1

        # Thêm 2 dòng trắng sau mỗi top-level def/class (nhìn phía sau)
        return result

    # ------------------------------------------------------------------
    # Bước 5: Xóa khoảng trắng cuối dòng
    # ------------------------------------------------------------------

    def _fix_trailing_whitespace(self, lines: list[str]) -> list[str]:
        """
        Xóa khoảng trắng cuối mỗi dòng.
        Đảm bảo file kết thúc bằng đúng 1 dòng trống (xử lý ở format_source).
        """
        result = [ln.rstrip() for ln in lines]
        # Xóa các dòng trắng thừa cuối file
        while result and result[-1] == "":
            result.pop()
        return result

    # ------------------------------------------------------------------
    # Bước 6: Kiểm tra độ dài dòng
    # ------------------------------------------------------------------

    def _check_line_length(self, lines: list[str]) -> list[str]:
        """
        Cảnh báo các dòng vượt quá max_line_length ký tự.
        Trả về list cảnh báo.
        """
        warnings: list[str] = []
        for no, ln in enumerate(lines, 1):
            if len(ln) > self.max_line_length:
                warnings.append(
                    f"Dòng {no}: dài {len(ln)} ký tự "
                    f"(tối đa {self.max_line_length})"
                )
        return warnings

    # ------------------------------------------------------------------
    # Bước 7: Kiểm tra quy ước đặt tên
    # ------------------------------------------------------------------

    def _check_naming_convention(self, source: str) -> list[str]:
        """
        Cảnh báo tên biến/hàm thuần ASCII (không ký tự Unicode) khi có thể
        dùng tiếng Việt, và cảnh báo tên biến 1 ký tự không phải truyền thống.
        """
        warnings: list[str] = []
        lines = source.splitlines()

        # Pattern tên biến/hàm sau def/hàm hoặc gán
        def_pattern = re.compile(
            r"^\s*(?:def|hàm)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
        )
        assign_pattern = re.compile(
            r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\+=|-=)"
        )

        for no, ln in enumerate(lines, 1):
            stripped = ln.strip()
            # Bỏ qua comment
            if stripped.startswith(("#", "//")):
                continue

            for pat, kind in [(def_pattern, "hàm"), (assign_pattern, "biến")]:
                m = pat.match(ln)
                if not m:
                    continue
                name = m.group(1)
                # Kiểm tra thuần ASCII (không có ký tự tiếng Việt)
                if name.isascii() and name not in ("self", "cls", "_"):
                    # Không cảnh báo các từ khóa Python phổ biến / dunder
                    if not (name.startswith("__") and name.endswith("__")):
                        warnings.append(
                            f"Dòng {no}: {kind} '{name}' dùng tên tiếng Anh "
                            "— cân nhắc dùng tên tiếng Việt"
                        )
                # Cảnh báo tên 1 ký tự không phải truyền thống
                if len(name) == 1 and name.lower() not in _ALLOWED_SINGLE:
                    warnings.append(
                        f"Dòng {no}: tên {kind} '{name}' quá ngắn "
                        "(1 ký tự không phải truyền thống)"
                    )

        return warnings

    # ------------------------------------------------------------------
    # Hàm nội bộ hỗ trợ
    # ------------------------------------------------------------------

    def _split_comment(self, line: str) -> tuple[str, str]:
        """
        Tách dòng thành (phần_code, phần_comment).
        Phần comment bao gồm dấu # và sau đó.
        """
        in_single = False
        in_double = False
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "'" and not in_double:
                in_single = not in_single
            elif ch == '"' and not in_single:
                in_double = not in_double
            elif ch == "#" and not in_single and not in_double:
                return line[:i], line[i:]
            i += 1
        return line, ""

    def _protect_strings(self, code: str) -> tuple[str, list[str]]:
        """
        Thay thế string literals bằng placeholder để tránh sửa nội dung chuỗi.
        Trả về (code đã thay thế, danh sách giá trị gốc).
        """
        placeholders: list[str] = []
        result = code

        def replacer(m: re.Match) -> str:
            idx = len(placeholders)
            placeholders.append(m.group(0))
            return f"\x00STR{idx}\x00"

        # Khớp chuỗi ba nháy trước, sau đó chuỗi đơn
        pattern = re.compile(
            r'""".*?"""|\'\'\'.*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
            re.DOTALL,
        )
        result = pattern.sub(replacer, result)
        return result, placeholders

    def _restore_strings(self, code: str, placeholders: list[str]) -> str:
        """Khôi phục string literals đã được bảo vệ."""
        for idx, original in enumerate(placeholders):
            code = code.replace(f"\x00STR{idx}\x00", original)
        return code


# ---------------------------------------------------------------------------
# Hàm tiện ích module-level
# ---------------------------------------------------------------------------

def format_kyn_file(path: str) -> bool:
    """
    Định dạng tệp .kyn tại chỗ.

    Trả True nếu nội dung đã thay đổi, False nếu không đổi.
    """
    return KynFormatter().format_file(path)


def check_kyn_style(path: str) -> StyleReport:
    """
    Kiểm tra style của tệp .kyn.

    Trả về StyleReport với danh sách cảnh báo và thống kê.
    """
    p = Path(path)
    source = p.read_text(encoding="utf-8")
    formatter = KynFormatter()
    lines = source.splitlines()

    warnings = formatter.check_format(source)
    formatted = formatter.format_source(source)
    errors: list[str] = []

    if formatted != source:
        errors.append("Tệp chưa được định dạng (chạy format_kyn_file để sửa)")

    longest = max((len(ln) for ln in lines), default=0)
    stats = {
        "lines": len(lines),
        "issues": len(warnings) + len(errors),
        "longest_line": longest,
    }
    passed = len(errors) == 0
    return StyleReport(
        warnings=warnings,
        errors=errors,
        stats=stats,
        passed=passed,
    )
