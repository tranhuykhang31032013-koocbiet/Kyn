"""
Môi trường tương tác thông minh (Smart REPL) của Kyn (`kyn/repl.py`).

Tính năng:
- Tự động canh lề thông minh cho các khối lệnh lồng nhau (`nếu`, `còn nếu`, `ngược lại`, `lặp với`, `hàm`, `lớp`).
- Tự động thu hồi thụt lề khi gặp `ngược lại:`, `còn nếu ...:`, `bắt lỗi ...:`, `cuối cùng:`.
- Bảo vệ định danh phiên làm việc: một dòng lỗi có chuỗi đa dòng chưa đóng không làm bẩn tập biến của phiên REPL.
- Tích hợp lệnh tiện ích `:code`, `:tim <từ>`, `:vars`, `:tu_dien`, `thoat`.
"""

import ast
import io
import tokenize
from typing import Any

from .diagnostics import DEFAULT_TRACEBACK_FORMATTER, VietnameseTracebackFormatter
from .importer import install_kyn_import_hook
from .lexicon import BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY
from .runtime import inject_runtime_helpers
from .shield import KynASTSanitizer
from .transpiler import DEFAULT_TRANSPILER, KynTranspiler

DEDENT_CLAUSE_PREFIXES = (
    "ngược lại",
    "nguoc lai",
    "nếu không",
    "neu khong",
    "còn nếu",
    "con neu",
    "hoặc nếu",
    "bắt lỗi",
    "bat loi",
    "ngoại lệ",
    "cuối cùng",
    "cuoi cung",
    "else",
    "elif",
    "except",
    "finally",
    "trường hợp",
    "truong hop",
    "case",
)


class KynSmartREPL:
    """Môi trường tương tác dòng lệnh thông minh cho ngôn ngữ lập trình tiếng Việt Kyn."""

    def __init__(
        self,
        transpiler: KynTranspiler | None = None,
        formatter: VietnameseTracebackFormatter | None = None,
    ) -> None:
        self.transpiler = transpiler or DEFAULT_TRANSPILER
        self.formatter = formatter or DEFAULT_TRACEBACK_FORMATTER
        self.show_transpiled_code: bool = False
        self.session_globals: dict[str, Any] = {"__name__": "__main__"}
        inject_runtime_helpers(self.session_globals)
        self.session_identifiers: set[str] = set()

    @staticmethod
    def compute_auto_indent_after_line(line: str, current_indent: int) -> int:
        """Tính toán độ thụt lề tự động (số khoảng trắng, bội số của 4) cho dòng kế tiếp."""
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            return current_indent

        code_no_comment = stripped.split("#", 1)[0].rstrip()
        if code_no_comment.endswith(":"):
            return current_indent + 4

        lower_code = code_no_comment.lower()
        for exit_kw in ("trả về", "tra ve", "return", "dừng vòng lặp", "break", "tiếp tục", "continue", "ném lỗi", "raise"):
            if lower_code == exit_kw or lower_code.startswith(exit_kw + " "):
                return max(0, current_indent - 4)

        return current_indent

    @staticmethod
    def should_dedent_current_line(stripped_line: str, current_indent: int) -> int:
        """Nếu người dùng nhập `ngược lại:` hoặc `bắt lỗi ...:` trong khối lồng nhau, tự lùi 1 bậc."""
        if current_indent < 4:
            return current_indent
        lower = stripped_line.lower()
        for prefix in DEDENT_CLAUSE_PREFIXES:
            if lower.startswith(prefix) and stripped_line.rstrip().endswith(":"):
                return max(0, current_indent - 4)
        return current_indent

    @staticmethod
    def is_incomplete_block(source_text: str, transpiled_text: str) -> bool:
        """Kiểm tra khối lệnh đang nhập trong REPL đã hoàn chỉnh hay còn thiếu dòng."""
        try:
            list(tokenize.tokenize(io.BytesIO(source_text.encode("utf-8")).readline))
        except tokenize.TokenError:
            return True
        except IndentationError:
            return False

        lines = [ln for ln in source_text.splitlines() if ln.strip()]
        if not lines:
            return False
        if len(lines) == 1 and lines[0].rstrip().endswith(":"):
            return True
        return bool(source_text.endswith("\n") and not source_text.endswith("\n\n") and len(lines) > 1)

    def execute_repl_buffer(self, raw_buffer: str) -> bool:
        """Biên dịch và thực thi một bộ đệm câu lệnh REPL một cách cô lập và an toàn."""
        if not raw_buffer.strip():
            return True

        trial_ids = set(self.session_identifiers)
        transpiled, smap = self.transpiler.transpile_with_map(
            raw_buffer, user_defined_identifiers=trial_ids
        )
        self.formatter.register_source("<repl>", raw_buffer, transpiled, smap)

        if self.show_transpiled_code:
            print(f"  [Python] -> {transpiled.strip()}")

        try:
            try:
                tree = ast.parse(transpiled, filename="<repl>", mode="eval")
                is_eval = True
            except SyntaxError:
                tree = ast.parse(transpiled, filename="<repl>", mode="exec")
                is_eval = False

            sanitizer = KynASTSanitizer()
            sanitized_tree = sanitizer.sanitize(tree, source_code=transpiled if not is_eval else None)
            code_obj = compile(
                sanitized_tree, filename="<repl>", mode="eval" if is_eval else "exec"
            )

            if is_eval:
                result = eval(code_obj, self.session_globals)
                if result is not None:
                    print(repr(result))
            else:
                exec(code_obj, self.session_globals)

            for k in self.session_globals:
                if not k.startswith("_") and k not in ("BộĐếm", "TừĐiểnMặcĐịnh", "HàngĐợiHaiĐầu", "BộGiáTrịĐặtTên"):
                    self.session_identifiers.add(k)
            return True
        except SyntaxError as syn_err:
            print(self.formatter.format_syntax_error(syn_err, "<repl>", raw_buffer, smap))
            return False
        except BaseException as run_err:  # kyn: noqa E002
            print(self.formatter.format_runtime_exception(run_err, "<repl>", self.session_globals))
            return False

    def _handle_meta_command(self, cmd: str) -> bool:
        """Xử lý các lệnh tiện ích bắt đầu bằng dấu `:` trong REPL."""
        if cmd == ":code":
            self.show_transpiled_code = not self.show_transpiled_code
            state = "BẬT" if self.show_transpiled_code else "TẮT"
            print(f"[REPL] Chế độ hiển thị mã Python: {state}")
            return True
        if cmd == ":vars":
            user_vars = {
                k: v
                for k, v in self.session_globals.items()
                if not k.startswith("_") and k not in ("làm_tròn_số_thực", "round_float", "tính_chuẩn")
            }
            print(f"[REPL] Các biến hiện có ({len(user_vars)}): {list(user_vars.keys())}")
            return True
        if cmd == ":tu_dien":
            print(
                f"[REPL] Từ điển cơ sở: {len(BASE_VIETNAMESE_DICTIONARY)} cụm | "
                f"Phương thức sau dấu chấm: {len(DOT_METHOD_DICTIONARY)} cụm."
            )
            return True
        if cmd.startswith(":tim "):
            q = cmd[5:].strip().lower()
            hits = [
                f"{k!r} -> {v!r}"
                for k, v in list(BASE_VIETNAMESE_DICTIONARY.items()) + list(DOT_METHOD_DICTIONARY.items())
                if q in k.lower() or q in v.lower()
            ][:15]
            for h in hits:
                print(f"  {h}")
            if not hits:
                print(f"  Không tìm thấy mục nào khớp {q!r}.")
            return True
        return False

    def run_interactive(self) -> int:
        """Khởi chạy vòng lặp tương tác REPL."""
        install_kyn_import_hook(transpiler=self.transpiler, registry=self.formatter.registry)
        total_phrases = (
            self.transpiler.keyword_trie.total_phrases
            + self.transpiler.dot_method_trie.total_phrases
        )
        print("=" * 74)
        print("  Môi trường tương tác Kyn (Trình biên dịch & thông dịch song ngữ Việt - Anh)")
        print(f"  - Đã nạp {total_phrases} cụm từ khóa, decorators, dunders, built-ins & methods.")
        print("  - Lưu ý bảo mật: Mã lệnh được thực thi trực tiếp qua Python exec() (không có sandbox).")
        print("  - Lệnh tiện ích: ':code' (bật/tắt xem mã Python), ':tim <từ>' (tra từ),")
        print("    ':vars' (xem biến hiện tại), ':tu_dien' (bảng từ khóa), 'thoat' (thoát).")
        print("=" * 74)

        buffer_lines: list[str] = []
        auto_indent = 0

        while True:
            prompt = "Kyn >>> " if not buffer_lines else f"Kyn ... {' ' * auto_indent}"
            try:
                line = input(prompt)
            except EOFError:
                print("\nTạm biệt! Hẹn gặp lại trong Kyn.")
                break
            except KeyboardInterrupt:
                print("\n[Đã hủy dòng lệnh hiện tại]")
                buffer_lines.clear()
                auto_indent = 0
                continue

            stripped = line.strip()
            if not buffer_lines and stripped.lower() in ("thoat", "thoát", "exit", "quit"):
                print("Tạm biệt! Hẹn gặp lại trong Kyn.")
                break

            if not buffer_lines and stripped.startswith(":"):
                self._handle_meta_command(stripped)
                continue

            if buffer_lines and not stripped:
                full_src = "\n".join(buffer_lines) + "\n"
                buffer_lines.clear()
                auto_indent = 0
                self.execute_repl_buffer(full_src)
                continue

            if buffer_lines:
                effective_indent = self.should_dedent_current_line(stripped, auto_indent)
                actual_line = (" " * effective_indent + stripped) if not line.startswith(" ") else line
                buffer_lines.append(actual_line)
                auto_indent = self.compute_auto_indent_after_line(stripped, effective_indent)
            else:
                buffer_lines.append(line)
                auto_indent = self.compute_auto_indent_after_line(stripped, 0)
                candidate_src = line + "\n"
                transpiled_cand = self.transpiler.transpile_single_line_safe(candidate_src)
                if not self.is_incomplete_block(candidate_src, transpiled_cand):
                    buffer_lines.clear()
                    auto_indent = 0
                    self.execute_repl_buffer(candidate_src)

        return 0
