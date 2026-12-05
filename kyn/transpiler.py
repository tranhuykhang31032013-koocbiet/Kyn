"""
Bộ biên dịch chuyển đổi mã nguồn Kyn sang Python (`KynTranspiler`).

Kiến trúc:
- Mọi trạng thái trong quá trình dịch được đóng gói vào `TranspileContext` (cục bộ theo từng
  lần gọi hàm, an toàn cho đa luồng và nhiều phiên REPL).
- Mỗi hàm/phương thức được chia nhỏ (≤ 60 dòng) theo đúng trách nhiệm đơn lẻ.
- Hỗ trợ cả cơ chế token hóa chuỗi f-string nguyên khối (Python 3.10–3.11) lẫn PEP 701
  `FSTRING_START`/`FSTRING_MIDDLE`/`FSTRING_END` (Python 3.12–3.14).
"""

import ast
import io
import keyword
import re
import threading
import tokenize
import unicodedata
from dataclasses import dataclass, field

from ._version import BRIDGE_VERSION
from .lexicon import (
    BLOCK_HEADER_TARGETS_BEFORE_COLON,
    INFIX_OPERATOR_TARGETS,
    MODULE_DOT_OVERRIDES,
    OS_PATH_MEMBER_OVERRIDES,
    STDLIB_MODULE_TARGETS,
    strip_vietnamese_accents,
)
from .rules import (
    apply_contextual_rules,
    is_followed_by_empty_parens,
    is_followed_by_open_paren,
    is_followed_immediately_by_colon,
    is_preceded_by_dot,
    prescan_dot_called_methods,
    resolve_from_import_target,
    resolve_function_or_method_after_def,
    resolve_keyword_argument_name,
)
from .scope import LexicalScopeManager
from .super_syntax import _mask_strings_and_comments, _unmask_literals, preprocess_super_syntax
from .trie import DEFAULT_DOT_METHOD_TRIE, DEFAULT_KEYWORD_TRIE, PhraseTrie

FSTRING_START_TYPE = getattr(tokenize, "FSTRING_START", None)
FSTRING_MIDDLE_TYPE = getattr(tokenize, "FSTRING_MIDDLE", None)
FSTRING_END_TYPE = getattr(tokenize, "FSTRING_END", None)

# Các đích từ khóa phải dừng quét tên thuộc tính nhiều âm tiết.
ATTRIBUTE_STOP_TARGETS: set[str] = {
    "for", "in", "is", "not", "and", "or", "async for", "async with", "await",
    "yield from", "from", "import", "as", "if", "elif", "else", "while", "with",
    "return", "raise", "assert", "del", "global", "nonlocal", "lambda", "match", "case",
}

NON_OPERAND_KEYWORDS: set[str] = {
    "if", "elif", "if not", "elif not", "else", "while", "return", "yield",
    "yield from", "assert", "raise", "del", "not", "await", "import", "from",
    "as", "with", "async with", "try", "except", "except*", "finally", "match", "case",
    "def", "async def", "class", "pass", "break", "continue",
}

SUITE_HEADER_TARGETS: set[str] = {
    "if", "elif", "else", "for", "async for", "while", "with", "async with",
    "try", "except", "except*", "finally", "def", "async def", "class", "match", "case",
}


@dataclass(frozen=True)
class SourceMap:
    """Bản đồ ánh xạ vị trí cột đã thay thế và cảnh báo tĩnh từ bộ dịch."""

    line_replacements: dict[int, list[tuple[int, int, str]]] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def map_transpiled_col_to_original_col(
        self, line_no_1based: int, transpiled_col_1based: int
    ) -> int:
        """Ánh xạ ngược cột từ dòng Python đã dịch về cột trên dòng `.kyn` gốc."""
        repls = self.line_replacements.get(line_no_1based - 1)
        if not repls:
            return transpiled_col_1based

        target_t_col_0 = max(0, transpiled_col_1based - 1)
        cumulative_delta = 0

        for orig_s, orig_e, rep_str in repls:
            orig_len = orig_e - orig_s
            rep_len = len(rep_str)
            trans_s = orig_s + cumulative_delta
            trans_e = trans_s + rep_len

            if target_t_col_0 < trans_s:
                return (target_t_col_0 - cumulative_delta) + 1
            if trans_s <= target_t_col_0 < trans_e:
                rel = target_t_col_0 - trans_s
                return orig_s + min(rel, orig_len) + 1

            cumulative_delta += rep_len - orig_len

        return (target_t_col_0 - cumulative_delta) + 1


def _normalize_name_tokens(tokens: list[tokenize.TokenInfo]) -> list[tokenize.TokenInfo]:
    """Chuẩn hóa token NAME sang NFC để mã gõ NFD/NFC đều khớp từ điển.

    Chỉ thay `string` của token NAME (giữ nguyên vị trí/cột và dòng gốc),
    không đụng chuỗi/comment. Định danh người dùng giữ nguyên văn trong
    output (Python tự chuẩn hóa identifier về NFD khi parse), chỉ việc
    tra cứu từ khóa/trie/scope dùng dạng NFC.
    """
    normalized: list[tokenize.TokenInfo] = []
    changed = False
    for tok in tokens:
        if tok.type == tokenize.NAME and not tok.string.isascii():
            nfc = unicodedata.normalize("NFC", tok.string)
            if nfc != tok.string:
                tok = tokenize.TokenInfo(tok.type, nfc, tok.start, tok.end, tok.line)
                changed = True
        normalized.append(tok)
    return normalized if changed else tokens


@dataclass
class TranspileContext:
    """Trạng thái cục bộ của một lượt dịch `transpile()`."""

    tokens: list[tokenize.TokenInfo]
    scope_mgr: LexicalScopeManager
    prescanned_comp_vars: dict[int, set[str]]
    prescanned_multiword_lhs: dict[int, tuple[int, str]] = field(default_factory=dict)
    dot_called_methods: set[tuple[str, ...]] = field(default_factory=set)
    user_defined_methods: set[str] = field(default_factory=set)
    replacements_per_line: dict[int, list[tuple[int, int, str]]] = field(default_factory=dict)
    multiline_replacements: list[tuple[tuple[int, int], tuple[int, int], str]] = field(
        default_factory=list
    )
    warnings: list[str] = field(default_factory=list)
    idx: int = 0
    prev_emitted_keyword: str | None = None
    last_emitted_ident: str | None = None
    last_token_was_operand: bool = False
    paren_depth: int = 0
    indent_depth: int = 0
    pending_scope_kind: str | None = None
    in_def_signature: bool = False
    in_lambda_signature: bool = False
    def_paren_depth: int | None = None
    expecting_param_name: bool = False
    in_type_annotation: bool = False
    type_annotation_paren_depth: int = 0
    pending_var_annotation: bool = False
    in_for_target: bool = False
    has_seen_for_target_var: bool = False
    for_target_base_paren_depth: int = 0
    for_target_subscript_depth: int = 0
    in_as_target: bool = False
    as_target_base_paren_depth: int = 0
    pending_import_phrase: tuple[str, ...] | None = None
    import_state: str | None = None
    from_has_seen_module: bool = False
    in_global_stmt: bool = False
    in_nonlocal_stmt: bool = False
    line_has_loop: bool = False
    lambda_paren_depths: list[int] = field(default_factory=list)
    fstring_debug_depths: set[int] = field(default_factory=set)
    fstring_stack: list[int] = field(default_factory=list)
    dot_chain_root: str | None = None
    module_prefix_start: tokenize.TokenInfo | None = None

    def add_replacement(
        self, start_tok: tokenize.TokenInfo, end_tok: tokenize.TokenInfo, rep: str
    ) -> None:
        line_idx = start_tok.start[0] - 1
        self.replacements_per_line.setdefault(line_idx, []).append(
            (start_tok.start[1], end_tok.end[1], rep)
        )

    def reset_line_state(self) -> None:
        self.prev_emitted_keyword = None
        self.last_emitted_ident = None
        self.last_token_was_operand = False
        self.in_def_signature = False
        self.in_lambda_signature = False
        self.def_paren_depth = None
        self.expecting_param_name = False
        self.in_type_annotation = False
        self.pending_var_annotation = False
        self.in_for_target = False
        self.has_seen_for_target_var = False
        self.for_target_subscript_depth = 0
        self.in_as_target = False
        self.pending_import_phrase = None
        self.import_state = None
        self.from_has_seen_module = False
        self.in_global_stmt = False
        self.in_nonlocal_stmt = False
        self.line_has_loop = False
        self.dot_chain_root = None
        self.module_prefix_start = None
        self.lambda_paren_depths.clear()


class KynTranspiler:
    """Bộ dịch mã nguồn Kyn sang Python dựa trên luồng token và cây Trie."""

    VERSION = BRIDGE_VERSION  # single source of truth (kyn/_version.py)

    def __init__(
        self,
        keyword_trie: PhraseTrie | None = None,
        dot_method_trie: PhraseTrie | None = None,
    ) -> None:
        self.keyword_trie = keyword_trie or DEFAULT_KEYWORD_TRIE
        self.dot_method_trie = dot_method_trie or DEFAULT_DOT_METHOD_TRIE
        self._lock = threading.RLock()
        self.last_line_replacements: dict[int, list[tuple[int, int, str]]] = {}
        self.last_warnings: list[str] = []

    _is_followed_by_open_paren = staticmethod(is_followed_by_open_paren)
    _is_followed_immediately_by_colon = staticmethod(is_followed_immediately_by_colon)
    _is_preceded_by_dot = staticmethod(is_preceded_by_dot)

    @staticmethod
    def _is_keyword_argument_name(
        tokens: list[tokenize.TokenInfo],
        idx: int,
        paren_depth: int,
        fstring_debug_depths: set[int],
    ) -> bool:
        """Kiểm tra token đơn tại `idx` trong `(...)` có phải là tên keyword argument hay không."""
        if paren_depth <= 0 or paren_depth in fstring_debug_depths or idx + 1 >= len(tokens):
            return False
        next_tok = tokens[idx + 1]
        if next_tok.type != tokenize.OP or next_tok.string != "=":
            return False
        if idx > 0:
            prev_tok = tokens[idx - 1]
            return prev_tok.type == tokenize.OP and prev_tok.string in ("(", ",")
        return False

    def _is_bracketed_unpacking_lhs(
        self, tokens: list[tokenize.TokenInfo], idx: int
    ) -> bool:
        """Kiểm tra phép gán giải nén có ngoặc ở đầu câu lệnh: `(a, trong) = ...` hoặc `[b, khi] = ...`."""
        n = len(tokens)
        stmt_start = idx
        while (
            stmt_start > 0
            and tokens[stmt_start - 1].type
            not in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING)
            and not (tokens[stmt_start - 1].type == tokenize.OP and tokens[stmt_start - 1].string == ";")
        ):
            stmt_start -= 1

        first_tok = tokens[stmt_start]
        if first_tok.type != tokenize.OP or first_tok.string not in ("(", "["):
            return False

        depth = 0
        scan = stmt_start
        while scan < n:
            t_s = tokens[scan]
            if t_s.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                return False
            if t_s.type == tokenize.OP:
                if t_s.string in ("(", "["):
                    depth += 1
                elif t_s.string in (")", "]"):
                    depth -= 1
                    if depth == 0:
                        after = scan + 1
                        while after < n and tokens[after].type in (tokenize.NL, tokenize.COMMENT):
                            after += 1
                        return (
                            after < n
                            and tokens[after].type == tokenize.OP
                            and tokens[after].string == "="
                            and stmt_start < idx < scan
                            and not is_preceded_by_dot(tokens, idx)
                        )
                elif t_s.string not in (",", "*", "."):
                    return False
            elif t_s.type not in (tokenize.NAME, tokenize.NL, tokenize.COMMENT):
                return False
            scan += 1
        return False

    def _is_type_annotated_assignment(
        self, tokens: list[tokenize.TokenInfo], idx: int
    ) -> bool:
        """Kiểm tra khai báo kiểu `ten_bien: kieu = ...` hoặc `ten_bien: kieu` ở đầu câu lệnh."""
        is_stmt_start = (
            idx == 0
            or tokens[idx - 1].type
            in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING)
            or (tokens[idx - 1].type == tokenize.OP and tokens[idx - 1].string == ";")
        )
        if not is_stmt_start or tokens[idx].string in BLOCK_HEADER_TARGETS_BEFORE_COLON:
            return False

        m_len, m_target = self.keyword_trie.match_longest_in_tokens(tokens, idx)
        if m_len == 1 and m_target in BLOCK_HEADER_TARGETS_BEFORE_COLON:
            return False

        n = len(tokens)
        line_no = tokens[idx].start[0]
        scan = idx + 2
        type_depth = 0
        prev_was_name_or_close = False

        while scan < n and tokens[scan].start[0] == line_no:
            t_scan = tokens[scan]
            if type_depth == 0 and (
                (t_scan.type == tokenize.OP and t_scan.string == "=")
                or t_scan.type in (tokenize.NEWLINE, tokenize.COMMENT)
            ):
                return prev_was_name_or_close
            if t_scan.type == tokenize.OP:
                if t_scan.string in ("[", "("):
                    type_depth += 1
                    prev_was_name_or_close = False
                elif t_scan.string in ("]", ")"):
                    type_depth = max(0, type_depth - 1)
                    prev_was_name_or_close = True
                elif t_scan.string in (".", "|", ","):
                    prev_was_name_or_close = False
                elif type_depth == 0:
                    return False
            elif t_scan.type == tokenize.NAME:
                # Cho phép tên kiểu tiếng Việt nhiều âm tiết: `giá: số nguyên = 100`.
                prev_was_name_or_close = True
            scan += 1
        return False

    @staticmethod
    def _is_valid_unparenthesized_lhs_prefix(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
        """Kiểm tra từ đầu câu lệnh đến `idx` chỉ chứa các thành phần hợp lệ của vế trái `a, b = ...`."""
        back = idx - 1
        while back >= 0:
            t_b = tokens[back]
            if t_b.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING):
                break
            if t_b.type == tokenize.OP and t_b.string == ";":
                break
            if t_b.type == tokenize.NAME or (
                t_b.type == tokenize.OP and t_b.string in (",", "*", ".")
            ):
                back -= 1
                continue
            return False
        return True

    def _is_assignment_target_single_name(
        self, tokens: list[tokenize.TokenInfo], idx: int, paren_depth: int
    ) -> bool:
        """Kiểm tra token `NAME` đơn tại `idx` có phải là biến đích ở vế trái phép gán hay không."""
        n = len(tokens)
        if idx + 1 >= n:
            return False

        curr_tok = tokens[idx]
        next_tok = tokens[idx + 1]
        if next_tok.type == tokenize.NAME and next_tok.start[0] == curr_tok.start[0]:
            return False
        if next_tok.type == tokenize.OP and next_tok.string == ":=":
            return True
        if paren_depth > 0:
            return self._is_bracketed_unpacking_lhs(tokens, idx)

        assign_ops = ("=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", "&=", "|=", "^=", ">>=", "<<=")
        if next_tok.type == tokenize.OP and next_tok.string in assign_ops:
            if idx == 0:
                return True
            prev_tok = tokens[idx - 1]
            if prev_tok.type == tokenize.OP and prev_tok.string == ",":
                return self._is_valid_unparenthesized_lhs_prefix(tokens, idx)
            return prev_tok.type in (
                tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING
            ) or (prev_tok.type == tokenize.OP and prev_tok.string in (";", ":", "="))

        if next_tok.type == tokenize.OP and next_tok.string == ":":
            return self._is_type_annotated_assignment(tokens, idx)

        if next_tok.type == tokenize.OP and next_tok.string == ",":
            if not self._is_valid_unparenthesized_lhs_prefix(tokens, idx):
                return False
            scan = idx + 1
            while scan < n and tokens[scan].start[0] == curr_tok.start[0]:
                t_s = tokens[scan]
                if t_s.type == tokenize.OP and t_s.string == "=":
                    return True
                if t_s.type == tokenize.NAME or (
                    t_s.type == tokenize.OP and t_s.string in (",", "*", "(", ")", "[", "]")
                ):
                    scan += 1
                    continue
                break
        return False

    @staticmethod
    def _is_fstring_literal(token_str: str) -> bool:
        """Kiểm tra token STRING nguyên khối (Python < 3.12) có tiền tố f-string hay không."""
        match = re.match(r"^([a-zA-Z]+)['\"]", token_str)
        return bool(match and "f" in match.group(1).lower())

    @staticmethod
    def _find_fstring_expr_end(body: str, expr_start: int) -> tuple[int, int | None]:
        """Tìm vị trí kết thúc biểu thức `{...}` và điểm tách format/debug spec trong f-string."""
        n = len(body)
        brace_depth = 1
        curr = expr_start
        in_quote: str | None = None
        split_pos: int | None = None

        while curr < n and brace_depth > 0:
            c = body[curr]
            if in_quote is not None:
                if c == "\\" and curr + 1 < n:
                    curr += 2
                elif body.startswith(in_quote, curr):
                    curr += len(in_quote)
                    in_quote = None
                else:
                    curr += 1
                continue

            if body.startswith(("'''", '"""'), curr):
                in_quote = body[curr : curr + 3]
                curr += 3
                continue
            if c in ("'", '"'):
                in_quote = c
                curr += 1
                continue
            if c in ("(", "[", "{"):
                brace_depth += 1
            elif c in (")", "]", "}"):
                brace_depth -= 1
                if brace_depth == 0:
                    break
            elif brace_depth == 1 and split_pos is None:
                prev_c = body[curr - 1] if curr > expr_start else ""
                next_c = body[curr + 1] if curr + 1 < n else ""
                if c == "=" and prev_c not in ("=", "!", "<", ">", ":") and next_c != "=":
                    if body[curr + 1 :].lstrip().startswith(("}", "!", ":")):
                        split_pos = curr
                elif c == ":" or (c == "!" and next_c in ("r", "s", "a")):
                    split_pos = curr
            curr += 1

        return (curr if brace_depth == 0 else -1), split_pos

    def _transpile_fstring_token(
        self,
        fstring_literal: str,
        user_defined_identifiers: set[str] | None = None,
    ) -> str:
        """Biên dịch nội suy bên trong token STRING f-string (dành cho Python 3.10–3.11)."""
        match = re.match(r"^([a-zA-Z]*)('''|\"\"\"|'|\")(.*)\2$", fstring_literal, re.DOTALL)
        if not match:
            return fstring_literal

        prefix, quote, body = match.group(1), match.group(2), match.group(3)
        out_chars: list[str] = [prefix, quote]
        i = 0
        n = len(body)

        while i < n:
            if body[i] == "{":
                if i + 1 < n and body[i + 1] == "{":
                    out_chars.append("{{")
                    i += 2
                    continue
                close_pos, split_pos = self._find_fstring_expr_end(body, i + 1)
                if close_pos != -1:
                    expr_end = split_pos if split_pos is not None else close_pos
                    raw_expr = body[i + 1 : expr_end]
                    suffix_spec = body[expr_end:close_pos]
                    copied_ids = set(user_defined_identifiers) if user_defined_identifiers else set()
                    wrapped_out = self.transpile(
                        f"({raw_expr})",
                        user_defined_identifiers=copied_ids,
                        _preserve_last_replacements=False,
                    ).strip(" \t\r\n")
                    transpiled_expr = wrapped_out[1:-1] if wrapped_out.startswith("(") and wrapped_out.endswith(")") else wrapped_out
                    if "{" in suffix_spec:
                        wrapped_spec = self._transpile_fstring_token(
                            f'f"{suffix_spec}"', user_defined_identifiers=copied_ids
                        )
                        suffix_spec = wrapped_spec[2:-1]
                    out_chars.extend(("{", transpiled_expr, suffix_spec, "}"))
                    i = close_pos + 1
                    continue
            out_chars.append(body[i])
            i += 1

        out_chars.append(quote)
        return "".join(out_chars)

    def _extract_comp_vars_after_for(
        self, tokens: list[tokenize.TokenInfo], start_idx: int, open_line: int, out_map: dict[int, set[str]]
    ) -> None:
        """Trích xuất các biến mục tiêu của Comprehension sau từ khóa `for`."""
        n = len(tokens)
        curr = start_idx
        extracted: set[str] = set()
        sub_depth = 0
        while curr < n:
            t_c = tokens[curr]
            if t_c.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                break
            if t_c.type == tokenize.OP:
                if t_c.string == "[":
                    sub_depth += 1
                elif t_c.string == "]" and sub_depth > 0:
                    sub_depth -= 1
                curr += 1
                continue
            if t_c.type == tokenize.NAME and sub_depth == 0:
                in_len, in_rep = self.keyword_trie.match_longest_in_tokens(tokens, curr)
                if extracted and ((in_len > 0 and in_rep in ("in", "not in")) or t_c.string == "in"):
                    for ln_no in range(open_line, t_c.start[0] + 1):
                        out_map.setdefault(ln_no, set()).update(extracted)
                    break
                if not (in_len > 0 and in_rep in ("self", "cls")):
                    extracted.add(t_c.string)
            curr += 1

    _ASSIGN_OPS = (
        "=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", "&=", "|=", "^=", ">>=", "<<=",
    )

    @staticmethod
    def _scan_name_run(tokens: list[tokenize.TokenInfo], start: int) -> tuple[list[str], int]:
        """Thu thập dãy token NAME liên tiếp trên cùng một dòng bắt đầu từ `start`."""
        line_no = tokens[start].start[0]
        j = start
        words: list[str] = []
        while j < len(tokens) and tokens[j].type == tokenize.NAME and tokens[j].start[0] == line_no:
            words.append(tokens[j].string)
            j += 1
        return words, j

    def _scan_attribute_name_run(
        self, tokens: list[tokenize.TokenInfo], start: int
    ) -> list[str]:
        """Thu thập tên thuộc tính nhiều âm tiết, dừng trước từ khóa/toán tử (`và`, `hoặc`, `trong`...)."""
        line_no = tokens[start].start[0]
        words: list[str] = []
        j = start
        while j < len(tokens) and tokens[j].type == tokenize.NAME and tokens[j].start[0] == line_no:
            if words:
                # Từ khóa Python thuần (in/is/not/and/or/if/...) luôn kết thúc tên thuộc tính,
                # kể cả khi chúng không còn ánh xạ trong từ điển Kyn.
                if keyword.iskeyword(tokens[j].string) or tokens[j].string in ("match", "case"):
                    break
                m_len, m_rep = self.keyword_trie.match_longest_in_tokens(tokens, j)
                if m_len > 0 and (
                    m_rep in NON_OPERAND_KEYWORDS
                    or m_rep in INFIX_OPERATOR_TARGETS
                    or m_rep in ATTRIBUTE_STOP_TARGETS
                ):
                    break
            words.append(tokens[j].string)
            j += 1
        return words

    def _prescan_multiword_assignments(
        self, tokens: list[tokenize.TokenInfo]
    ) -> dict[int, tuple[int, str]]:
        """Tìm tên đa âm tiết ở vế trái phép gán/chú thích, không nuốt từ khóa mở khối."""
        n = len(tokens)
        result: dict[int, tuple[int, str]] = {}
        i = 0
        at_stmt_start = True
        block_candidate = False
        bracket_depth = 0
        while i < n:
            tok = tokens[i]
            if tok.type in (
                tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING,
            ):
                at_stmt_start, block_candidate = True, False
                i += 1
                continue
            if tok.type in (tokenize.NL, tokenize.COMMENT):
                i += 1
                continue
            if tok.type == tokenize.OP:
                if tok.string in ("(", "[", "{"):
                    bracket_depth += 1
                elif tok.string in (")", "]", "}"):
                    bracket_depth = max(0, bracket_depth - 1)
                if bracket_depth == 0 and tok.string == ";" or bracket_depth == 0 and tok.string == ":" and block_candidate:
                    at_stmt_start, block_candidate = True, False
                i += 1
                continue
            if not at_stmt_start:
                i += 1
                continue
            at_stmt_start = False
            if tok.type != tokenize.NAME:
                i += 1
                continue
            m_len, m_rep = self.keyword_trie.match_longest_in_tokens(tokens, i)
            is_block_header = (
                m_rep in SUITE_HEADER_TARGETS
                or tok.string in SUITE_HEADER_TARGETS
                or tok.string == "async"
            )
            block_candidate = is_block_header
            words, j = self._scan_name_run(tokens, i)
            if len(words) < 2 or j >= n or is_block_header:
                i = max(i + 1, j)
                continue
            is_assignment = tokens[j].type == tokenize.OP and (
                tokens[j].string in self._ASSIGN_OPS or tokens[j].string == ":"
            )
            if not is_assignment or (m_len > 0 and m_rep in NON_OPERAND_KEYWORDS):
                i = max(i + 1, j)
                continue

            result[i] = (len(words), "_".join(words))
            i = j
        return result

    def _prescan_comprehension_and_case_vars(
        self, tokens: list[tokenize.TokenInfo]
    ) -> dict[int, set[str]]:
        """Quét trước các biến mục tiêu trong Comprehension và mệnh đề `case <biến>:`."""
        line_comp_vars: dict[int, set[str]] = {}
        n = len(tokens)
        i = 0
        bracket_stack: list[int] = []

        while i < n:
            tok = tokens[i]
            if tok.type == tokenize.OP:
                if tok.string in ("(", "[", "{"):
                    bracket_stack.append(tok.start[0])
                elif tok.string in (")", "]", "}") and bracket_stack:
                    bracket_stack.pop()
                i += 1
                continue

            if tok.type == tokenize.NAME:
                m_len, m_rep = self.keyword_trie.match_longest_in_tokens(tokens, i)
                eff_rep = m_rep if m_len > 0 else (tok.string if tok.string in ("for", "case") else None)
                step = m_len if m_len > 0 else 1

                if eff_rep in ("for", "async for") and bracket_stack:
                    self._extract_comp_vars_after_for(tokens, i + step, bracket_stack[-1], line_comp_vars)
                elif eff_rep == "case" and i + step + 1 < n and tokens[i + step].type == tokenize.NAME:
                    cand_tok = tokens[i + step]
                    after_cand = tokens[i + step + 1]
                    _, c_rep = self.keyword_trie.match_longest_in_tokens(tokens, i + step)
                    if c_rep not in ("True", "False", "None", "_") and after_cand.type == tokenize.OP and after_cand.string == ":":
                        line_comp_vars.setdefault(cand_tok.start[0], set()).add(cand_tok.string)

                i += step
                continue
            i += 1

        return line_comp_vars

    @staticmethod
    def _update_type_annotation_on_op(ctx: TranspileContext, op_str: str) -> None:
        """Cập nhật trạng thái chú thích kiểu (`in_type_annotation`) khi gặp toán tử `:`, `->`, `=`, `,`."""
        if op_str == "->":
            ctx.in_type_annotation = True
            ctx.type_annotation_paren_depth = ctx.paren_depth
        elif op_str == ":":
            if ctx.pending_var_annotation:
                ctx.pending_var_annotation = False
                ctx.in_type_annotation = True
                ctx.type_annotation_paren_depth = ctx.paren_depth
            elif ctx.in_def_signature and not ctx.in_lambda_signature and ctx.def_paren_depth == ctx.paren_depth:
                ctx.in_type_annotation = True
                ctx.type_annotation_paren_depth = ctx.paren_depth
            elif ctx.in_type_annotation and ctx.paren_depth == ctx.type_annotation_paren_depth:
                ctx.in_type_annotation = False
        elif ctx.in_type_annotation and ctx.paren_depth == ctx.type_annotation_paren_depth:
            if op_str in ("=", ",", ";"):
                ctx.in_type_annotation = False

    def _handle_op_token(self, ctx: TranspileContext, tok: tokenize.TokenInfo) -> None:
        """Xử lý token toán tử và dấu ngoặc `OP`."""
        op_str = tok.string
        if op_str in ("(", "[", "{"):
            if ctx.in_for_target and op_str == "[" and ctx.last_token_was_operand:
                ctx.for_target_subscript_depth += 1
            ctx.paren_depth += 1
            if ctx.in_def_signature and ctx.def_paren_depth is None and op_str == "(":
                ctx.def_paren_depth = ctx.paren_depth
                ctx.expecting_param_name = True
            if (FSTRING_START_TYPE is not None or ctx.fstring_stack) and op_str == "{":
                ctx.fstring_debug_depths.add(ctx.paren_depth)
            ctx.last_token_was_operand = False
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = None
        elif op_str in (")", "]", "}"):
            if ctx.in_def_signature and not ctx.in_lambda_signature and ctx.def_paren_depth == ctx.paren_depth and op_str == ")":
                ctx.in_def_signature = False
                ctx.def_paren_depth = None
                ctx.expecting_param_name = False
                ctx.in_type_annotation = False
            if ctx.in_for_target and op_str == "]" and ctx.for_target_subscript_depth > 0:
                ctx.for_target_subscript_depth -= 1
            if ctx.paren_depth in ctx.fstring_debug_depths and op_str == "}":
                ctx.fstring_debug_depths.discard(ctx.paren_depth)
            ctx.paren_depth = max(0, ctx.paren_depth - 1)
            while ctx.lambda_paren_depths and ctx.paren_depth < ctx.lambda_paren_depths[-1]:
                ctx.lambda_paren_depths.pop()
            if ctx.in_as_target and ctx.paren_depth == ctx.as_target_base_paren_depth and op_str in (")", "]"):
                ctx.in_as_target = False
            ctx.last_token_was_operand = True
            ctx.prev_emitted_keyword = ctx.last_emitted_ident = None
            ctx.dot_chain_root = None
        else:
            if ctx.in_lambda_signature and ctx.def_paren_depth == ctx.paren_depth and op_str == ":":
                ctx.in_def_signature = False
                ctx.in_lambda_signature = False
                ctx.def_paren_depth = None
                ctx.expecting_param_name = False
            elif ctx.in_def_signature and ctx.def_paren_depth == ctx.paren_depth:
                if op_str == ",":
                    ctx.expecting_param_name = True
                elif op_str in (":", "="):
                    ctx.expecting_param_name = False
                elif op_str in ("*", "**") and ctx.expecting_param_name:
                    ctx.last_token_was_operand = False
                    ctx.prev_emitted_keyword = None
                    return
            self._update_type_annotation_on_op(ctx, op_str)
            if ctx.in_for_target and op_str == "," and ctx.for_target_subscript_depth == 0:
                ctx.has_seen_for_target_var = False
            if ctx.in_as_target and ctx.paren_depth == ctx.as_target_base_paren_depth and op_str in (":", ",", ";"):
                ctx.in_as_target = False
            if op_str == ";":
                ctx.reset_line_state()
            if op_str != ".":
                ctx.prev_emitted_keyword = None
                ctx.last_emitted_ident = None
                ctx.dot_chain_root = None
            ctx.last_token_was_operand = False

    def _handle_from_module_clause(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo, m_len: int, m_rep: str | None
    ) -> None:
        """Xử lý phần `<module> import` bên trong câu lệnh `from <module> import ...`."""
        is_import_kw = (m_len > 0 and m_rep == "import") or (
            ctx.from_has_seen_module
            and tok.string.lower() in ("nhập", "nhap", "lấy", "lay", "mượn", "muon", "import")
        )
        if is_import_kw:
            step = m_len if (m_len > 0 and m_rep == "import") else 1
            ctx.add_replacement(tok, ctx.tokens[ctx.idx + step - 1], "import")
            ctx.import_state = "from_targets"
            ctx.prev_emitted_keyword = "import"
            ctx.last_token_was_operand = False
            ctx.idx += step
            return

        if (
            not ctx.from_has_seen_module
            and tok.string.lower() in ("thư", "module")
            and not (m_len > 0 and m_rep in STDLIB_MODULE_TARGETS)
        ):
            self._take_module_prefix(ctx, tok)
            ctx.last_token_was_operand = False
            return

        ctx.from_has_seen_module = True
        start_tok = ctx.module_prefix_start or tok
        if m_len > 0 and m_rep in STDLIB_MODULE_TARGETS and m_rep is not None:
            tail = self._module_tail_len(ctx, ctx.idx + m_len)
            ctx.add_replacement(start_tok, ctx.tokens[ctx.idx + m_len + tail - 1], m_rep)
            ctx.last_emitted_ident = m_rep
            ctx.idx += m_len + tail
        else:
            if ctx.module_prefix_start is not None:
                ctx.add_replacement(start_tok, tok, tok.string)
            ctx.last_emitted_ident = tok.string
            ctx.idx += 1
        ctx.module_prefix_start = None
        ctx.last_token_was_operand = False

    _MODULE_TAIL_STOP_WORDS: set[str] = {
        "nhập", "nhap", "nạp", "nap", "lấy", "lay", "mượn", "muon",
        "import", "từ", "tu", "from", "như", "nhu", "là", "la", "as",
        "và", "va", "hoặc", "hoac",
    }

    def _module_tail_len(self, ctx: TranspileContext, start_idx: int) -> int:
        """
        Đếm các âm tiết còn lại của tên module tiếng Việt sau khớp ngắn nhất.

        Ví dụ `thư viện toán học`: Trie khớp `thư viện toán` (math), còn `học` là
        phần đuôi của cùng tên module và phải được tiêu thụ cùng, tránh sinh ra
        `import math học`.
        """
        n = len(ctx.tokens)
        if start_idx <= 0 or start_idx >= n:
            return 0
        line_no = ctx.tokens[start_idx - 1].start[0]
        count = 0
        scan = start_idx
        while scan < n:
            tok = ctx.tokens[scan]
            if tok.type != tokenize.NAME or tok.start[0] != line_no:
                break
            if tok.string.lower() in self._MODULE_TAIL_STOP_WORDS:
                break
            m_len, m_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, scan)
            if m_len > 0 and m_rep in ("as", "import", "from"):
                break
            count += 1
            scan += 1
        return count

    def _is_followed_by_as_keyword(self, tokens: list[tokenize.TokenInfo], after_idx: int) -> bool:
        """Kiểm tra ngay sau mục import tại `after_idx` có phải là từ khóa `as` (`như là`...) hay không."""
        if after_idx >= len(tokens) or tokens[after_idx].type != tokenize.NAME:
            return False
        if tokens[after_idx].string == "as":
            return True
        m_len, m_rep = self.keyword_trie.match_longest_in_tokens(tokens, after_idx)
        return m_len > 0 and m_rep == "as"

    def _handle_import_context_name(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Xử lý các định danh trong câu lệnh `import ...` và `from ... import ...`."""
        if ctx.import_state is None:
            return False

        m_len, m_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, ctx.idx)
        if m_len > 0 and m_rep == "as":
            ctx.add_replacement(tok, ctx.tokens[ctx.idx + m_len - 1], "as")
            ctx.in_as_target = True
            ctx.as_target_base_paren_depth = ctx.paren_depth
            ctx.prev_emitted_keyword = "as"
            ctx.last_token_was_operand = False
            ctx.idx += m_len
            return True

        if ctx.import_state == "from_module":
            self._handle_from_module_clause(ctx, tok, m_len, m_rep)
            return True

        if ctx.import_state == "import_modules":
            self._handle_import_modules_name(ctx, tok, m_len, m_rep)
            return True

        if ctx.import_state == "from_targets":
            t_len, t_rep, orig_words = resolve_from_import_target(
                self.keyword_trie, self.dot_method_trie, ctx.tokens, ctx.idx
            )
            if t_len > 0 and t_rep is not None:
                ctx.add_replacement(tok, ctx.tokens[ctx.idx + t_len - 1], t_rep)
                if not self._is_followed_by_as_keyword(ctx.tokens, ctx.idx + t_len):
                    ctx.scope_mgr.add_identifier(t_rep)
                    if orig_words is not None:
                        ctx.scope_mgr.add_phrase_alias(orig_words, t_rep)
                ctx.last_emitted_ident = t_rep
                ctx.idx += t_len
            else:
                if not self._is_followed_by_as_keyword(ctx.tokens, ctx.idx + 1):
                    ctx.scope_mgr.add_identifier(tok.string)
                ctx.last_emitted_ident = tok.string
                ctx.idx += 1
            ctx.last_token_was_operand = True
            return True

        return False

    def _take_module_prefix(self, ctx: TranspileContext, tok: tokenize.TokenInfo) -> int:
        """Ghi nhận và bỏ qua tiền tố `thư viện`/`module` trước tên module thật."""
        skip = 1
        nxt = ctx.tokens[ctx.idx + 1] if ctx.idx + 1 < len(ctx.tokens) else None
        if (
            tok.string.lower() == "thư"
            and nxt is not None
            and nxt.type == tokenize.NAME
            and nxt.string.lower() == "viện"
        ):
            skip = 2
        if ctx.module_prefix_start is None:
            ctx.module_prefix_start = tok
        ctx.idx += skip
        return skip

    def _handle_import_modules_name(
        self,
        ctx: TranspileContext,
        tok: tokenize.TokenInfo,
        m_len: int,
        m_rep: str | None,
    ) -> None:
        """Xử lý từng tên module trong câu `import ...` (kể cả tiền tố `thư viện`)."""
        if m_len == 0 and tok.string.lower() in ("thư", "module"):
            self._take_module_prefix(ctx, tok)
            ctx.last_token_was_operand = False
            return

        start_tok = ctx.module_prefix_start or tok
        if m_len > 0 and m_rep in STDLIB_MODULE_TARGETS and m_rep is not None:
            tail = self._module_tail_len(ctx, ctx.idx + m_len)
            orig_w = tuple(ctx.tokens[ctx.idx + k].string for k in range(m_len + tail))
            ctx.add_replacement(start_tok, ctx.tokens[ctx.idx + m_len + tail - 1], m_rep)
            if not self._is_followed_by_as_keyword(ctx.tokens, ctx.idx + m_len + tail):
                ctx.scope_mgr.add_identifier(m_rep)
                ctx.scope_mgr.add_phrase_alias(orig_w, m_rep)
            ctx.last_emitted_ident = m_rep
            ctx.idx += m_len + tail
        else:
            if ctx.module_prefix_start is not None:
                ctx.add_replacement(start_tok, tok, tok.string)
            if not self._is_followed_by_as_keyword(ctx.tokens, ctx.idx + 1):
                ctx.scope_mgr.add_identifier(tok.string)
            ctx.last_emitted_ident = tok.string
            ctx.idx += 1
        ctx.module_prefix_start = None
        ctx.last_token_was_operand = False

    def _match_module_dot_override(
        self, ctx: TranspileContext, module_name: str | None
    ) -> tuple[int, str | None]:
        """Khớp tên phương thức riêng cho từng module (`re.tìm` → `re.search`, `json.nạp` → `json.loads`)."""
        if not module_name:
            return 0, None
        table = MODULE_DOT_OVERRIDES.get(module_name)
        if not table:
            return 0, None
        words, _ = self._scan_name_run(ctx.tokens, ctx.idx)
        for take in range(len(words), 0, -1):
            candidate_words = words[:take]
            for candidate in (
                " ".join(candidate_words),
                "_".join(candidate_words),
            ):
                for variant in (
                    candidate,
                    candidate.lower(),
                    candidate.replace("_", " "),
                    strip_vietnamese_accents(candidate),
                ):
                    target = table.get(variant)
                    if target is not None:
                        return take, target
        return 0, None

    def _match_custom_dot_method(
        self, ctx: TranspileContext
    ) -> tuple[int, str | None]:
        """Khớp tên phương thức đa âm tiết của người dùng sau dấu chấm (ví dụ `.độ dài(` -> `.độ_dài(`)."""
        n = len(ctx.tokens)
        line_no = ctx.tokens[ctx.idx].start[0]
        prev_col = ctx.tokens[ctx.idx].start[1] - 1
        curr = ctx.idx
        words: list[str] = []
        while curr < n:
            t_c = ctx.tokens[curr]
            if t_c.type == tokenize.NAME and t_c.start[0] == line_no and t_c.start[1] > prev_col:
                if words and (keyword.iskeyword(t_c.string) or t_c.string in ("match", "case")):
                    break
                words.append(t_c.string)
                prev_col = t_c.end[1]
                curr += 1
            else:
                break
        if len(words) >= 2 and curr < n and ctx.tokens[curr].type == tokenize.OP and ctx.tokens[curr].string == "(":
            w_tuple = tuple(words)
            if w_tuple in ctx.dot_called_methods or tuple(w.lower() for w in words) in ctx.dot_called_methods:
                return len(words), "_".join(words)
        return 0, None

    def _emit_dot_member(
        self,
        ctx: TranspileContext,
        tok: tokenize.TokenInfo,
        m_len: int,
        m_rep: str,
    ) -> bool:
        """Phát ra tên thuộc tính/phương thức đã dịch và cập nhật trạng thái token."""
        ctx.add_replacement(tok, ctx.tokens[ctx.idx + m_len - 1], m_rep)
        ctx.prev_emitted_keyword = None
        ctx.last_emitted_ident = m_rep
        ctx.last_token_was_operand = True
        ctx.idx += m_len
        return True

    @staticmethod
    def _is_dot_assign_lhs(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
        nxt_idx = idx + 1
        while nxt_idx < len(tokens) and tokens[nxt_idx].type in (tokenize.NL, tokenize.COMMENT):
            nxt_idx += 1
        return (
            nxt_idx < len(tokens)
            and tokens[nxt_idx].type == tokenize.OP
            and tokens[nxt_idx].string in ("=", ":=", "+=", "-=", "*=", "/=", "//=", "%=", "**=", "&=", "|=", "^=", ">>=", "<<=")
        )

    def _handle_dot_member_name(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Xử lý thành phần tên thuộc tính/phương thức ngay sau dấu chấm `.` (kèm cờ `call_only` và `os.path`)."""
        if tok.string in ctx.user_defined_methods:
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = tok.string
            ctx.last_token_was_operand = True
            ctx.idx += 1
            return True

        if ctx.dot_chain_root is None and ctx.last_emitted_ident in STDLIB_MODULE_TARGETS:
            ctx.dot_chain_root = ctx.last_emitted_ident

        if self._is_dot_assign_lhs(ctx.tokens, ctx.idx):
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = tok.string
            ctx.last_token_was_operand = True
            ctx.idx += 1
            return True

        m_len, m_rep = self.dot_method_trie.match_longest_in_tokens(ctx.tokens, ctx.idx)
        ov_len, ov_rep = self._match_module_dot_override(ctx, ctx.last_emitted_ident)
        # Khớp riêng của module chỉ thắng khi không ngắn hơn khớp chung,
        # để các cụm dài như `lấy mẫu không lặp` vẫn được bảo toàn.
        if ov_len > 0 and ov_rep is not None and ov_len >= m_len:
            return self._emit_dot_member(ctx, tok, ov_len, ov_rep)

        if m_len > 0 and m_rep is not None:
            if m_rep == "Path" and ctx.last_emitted_ident == "os":
                m_rep = "path"
            elif m_rep == "remove" and m_len == 1 and is_followed_by_empty_parens(ctx.tokens, ctx.idx):
                m_rep = "clear"
            elif self._try_special_dot_property(ctx, tok, m_len, m_rep):
                return True
            if (
                ctx.dot_chain_root == "os"
                and ctx.last_emitted_ident == "path"
                and m_rep in OS_PATH_MEMBER_OVERRIDES
            ):
                m_rep = OS_PATH_MEMBER_OVERRIDES[m_rep]
            dflags = self.dot_method_trie.get_flags_for_tokens(ctx.tokens, ctx.idx, m_len)
            if not dflags.call_only or is_followed_by_open_paren(ctx.tokens, ctx.idx + m_len - 1):
                return self._emit_dot_member(ctx, tok, m_len, m_rep)

        c_len, c_rep = self._match_custom_dot_method(ctx)
        if c_len > 0 and c_rep is not None:
            return self._emit_dot_member(ctx, tok, c_len, c_rep)

        # Thuộc tính nhiều âm tiết: `self.điểm trung bình` -> `self.điểm_trung_bình`.
        words = self._scan_attribute_name_run(ctx.tokens, ctx.idx)
        if len(words) >= 2:
            return self._emit_dot_member(ctx, tok, len(words), "_".join(words))

        if ctx.in_for_target:
            ctx.has_seen_for_target_var = True
        ctx.prev_emitted_keyword, ctx.last_emitted_ident = None, tok.string
        ctx.last_token_was_operand = True
        ctx.idx += 1
        return True

    _SPECIAL_DOT_PROPERTIES: dict[str, str] = {
        "values": "value",
    }

    def _try_special_dot_property(
        self,
        ctx: TranspileContext,
        tok: tokenize.TokenInfo,
        m_len: int,
        m_rep: str,
    ) -> bool:
        """Phát thuộc tính không gọi: `.giá_trị`→`.value`, `.ngày`→`.day`, `.giờ`→`.hour`, `.tên`→`.name`."""
        target = self._SPECIAL_DOT_PROPERTIES.get(m_rep)
        if target is None or is_followed_by_open_paren(ctx.tokens, ctx.idx + m_len - 1):
            return False
        # Chỉ coi `giá_trị` là `.value` khi đối tượng là thành viên Enum (CHỮ HOA),
        # tránh đổi thuộc tính người dùng `nút.giá_trị` thành `nút.value`.
        prev_idx = ctx.idx - 2
        if prev_idx >= 0:
            prev_tok = ctx.tokens[prev_idx]
            if not (prev_tok.type == tokenize.NAME and prev_tok.string.isupper()):
                return False
        return self._emit_dot_member(ctx, tok, m_len, target)

    def _handle_declaration_context_name(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Xử lý token NAME trong ngữ cảnh sau dấu chấm, global/nonlocal, class, as, import."""
        if ctx.import_state is not None:
            return self._handle_import_context_name(ctx, tok)

        if is_preceded_by_dot(ctx.tokens, ctx.idx):
            return self._handle_dot_member_name(ctx, tok)

        if ctx.in_as_target:
            ctx.scope_mgr.add_identifier(tok.string)
            if ctx.paren_depth == ctx.as_target_base_paren_depth:
                ctx.in_as_target = False
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = tok.string
            ctx.last_token_was_operand = True
            ctx.idx += 1
            return True

        if ctx.in_global_stmt or ctx.in_nonlocal_stmt:
            if ctx.in_global_stmt:
                ctx.scope_mgr.declare_global(tok.string)
            else:
                ctx.scope_mgr.declare_nonlocal(tok.string)
            ctx.last_token_was_operand = False
            ctx.idx += 1
            return True

        if ctx.prev_emitted_keyword == "class":
            ctx.scope_mgr.add_identifier(tok.string)
            ctx.pending_scope_kind = "class"
            ctx.line_has_loop = False
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = tok.string
            ctx.last_token_was_operand = False
            ctx.idx += 1
            return True

        return self._handle_import_context_name(ctx, tok)

    def _try_multiword_parameter(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Nối tên tham số nhiều âm tiết: `hàm f(điểm trung bình, họ tên)`."""
        words, _ = self._scan_name_run(ctx.tokens, ctx.idx)
        w_len, w_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, ctx.idx)
        if len(words) < 2 or (w_len > 0 and w_rep in ("self", "cls")):
            return False
        joined = "_".join(words)
        ctx.add_replacement(tok, ctx.tokens[ctx.idx + len(words) - 1], joined)
        ctx.scope_mgr.add_identifier(joined)
        ctx.scope_mgr.add_phrase_alias(tuple(words), joined)
        ctx.last_emitted_ident = joined
        ctx.last_token_was_operand = True
        ctx.idx += len(words)
        return True

    def _handle_def_signature_name(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Xử lý tên hàm ngay sau `def` (quy tắc A1) và tên tham số trong chữ ký `def(...)` / `lambda`."""
        if ctx.prev_emitted_keyword in ("def", "async def"):
            in_class = ctx.scope_mgr.is_inside_class_body() or ctx.pending_scope_kind == "class"
            if ctx.pending_scope_kind == "class":
                ctx.scope_mgr.push_scope("class", ctx.indent_depth)
                ctx.pending_scope_kind = None

            step_len, rep_str, alias_words, bound_name, warn_msg = resolve_function_or_method_after_def(
                self.keyword_trie, ctx.tokens, ctx.idx, in_class, ctx.dot_called_methods
            )
            if warn_msg is not None:
                ctx.warnings.append(warn_msg)

            ctx.scope_mgr.add_identifier(bound_name)
            if in_class:
                ctx.user_defined_methods.add(bound_name)
            if alias_words is not None:
                ctx.scope_mgr.add_phrase_alias(alias_words, bound_name)

            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = bound_name
            ctx.in_def_signature = True
            ctx.in_lambda_signature = False
            ctx.def_paren_depth = None
            ctx.expecting_param_name = False
            ctx.line_has_loop = False
            ctx.scope_mgr.push_scope("function", ctx.indent_depth + 1)
            ctx.pending_scope_kind = None
            ctx.last_token_was_operand = False
            if rep_str is not None:
                ctx.add_replacement(tok, ctx.tokens[ctx.idx + step_len - 1], rep_str)
            ctx.idx += step_len
            return True

        if ctx.in_def_signature and ctx.def_paren_depth == ctx.paren_depth and ctx.expecting_param_name:
            ctx.expecting_param_name = False
            if self._try_multiword_parameter(ctx, tok):
                return True

            m_len, self_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, ctx.idx)
            if m_len > 0 and self_rep in ("self", "cls") and self_rep is not None:
                ctx.add_replacement(tok, ctx.tokens[ctx.idx + m_len - 1], self_rep)
                ctx.last_emitted_ident = self_rep
                ctx.last_token_was_operand = True
                ctx.idx += m_len
            else:
                ctx.scope_mgr.add_identifier(tok.string)
                ctx.last_emitted_ident = tok.string
                ctx.last_token_was_operand = True
                ctx.idx += 1
            return True

        return False

    def _try_multiword_for_target(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Nối vế trái vòng lặp nhiều âm tiết: `lặp với mỗi điểm trung bình trong ds`."""
        if ctx.has_seen_for_target_var:
            return False
        words: list[str] = []
        scan = ctx.idx
        kn = len(ctx.tokens)
        while scan < kn and ctx.tokens[scan].type == tokenize.NAME:
            if words:
                s_len, s_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, scan)
                if (s_len > 0 and s_rep in ("in", "not in")) or ctx.tokens[scan].string == "in":
                    break
            words.append(ctx.tokens[scan].string)
            scan += 1
        w_len, w_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, ctx.idx)
        if len(words) < 2 or (w_len > 0 and w_rep in ("self", "cls")):
            return False
        joined = "_".join(words)
        ctx.add_replacement(tok, ctx.tokens[ctx.idx + len(words) - 1], joined)
        ctx.scope_mgr.add_identifier(joined)
        ctx.scope_mgr.add_phrase_alias(tuple(words), joined)
        ctx.has_seen_for_target_var = True
        ctx.prev_emitted_keyword = None
        ctx.last_emitted_ident = joined
        ctx.last_token_was_operand = True
        ctx.idx += len(words)
        return True

    def _handle_for_target_name(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Xử lý biến mục tiêu trong mệnh đề `for <target> in ...`."""
        if not (ctx.in_for_target and ctx.for_target_subscript_depth == 0):
            return False
        if self._try_multiword_for_target(ctx, tok):
            return True

        m_len, cand_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, ctx.idx)
        if (
            ctx.has_seen_for_target_var
            and ctx.paren_depth == ctx.for_target_base_paren_depth
            and ((m_len > 0 and cand_rep in ("in", "not in")) or tok.string == "in")
        ):
            ctx.in_for_target = False
            ctx.last_token_was_operand = False
            if m_len > 0 and cand_rep is not None:
                ctx.add_replacement(tok, ctx.tokens[ctx.idx + m_len - 1], cand_rep)
                ctx.prev_emitted_keyword = cand_rep
                ctx.idx += m_len
            else:
                ctx.prev_emitted_keyword = "in"
                ctx.idx += 1
            return True

        if m_len > 0 and cand_rep in ("self", "cls") and cand_rep is not None:
            ctx.add_replacement(tok, ctx.tokens[ctx.idx + m_len - 1], cand_rep)
            ctx.last_emitted_ident = cand_rep
            ctx.last_token_was_operand = True
            ctx.idx += m_len
            return True

        ctx.scope_mgr.add_identifier(tok.string)
        ctx.has_seen_for_target_var = True
        ctx.prev_emitted_keyword = None
        ctx.last_emitted_ident = tok.string
        ctx.last_token_was_operand = True
        ctx.idx += 1
        return True

    def _update_state_after_keyword_emission(
        self, ctx: TranspileContext, emitted_kw: str
    ) -> None:
        """Cập nhật các cờ ngữ cảnh trong `TranspileContext` sau khi phát ra một từ khóa Python."""
        ctx.prev_emitted_keyword = emitted_kw
        ctx.last_emitted_ident = emitted_kw
        if emitted_kw in ("for", "async for"):
            ctx.in_for_target = True
            ctx.has_seen_for_target_var = False
            ctx.for_target_base_paren_depth = ctx.paren_depth
            ctx.for_target_subscript_depth = 0
            if ctx.paren_depth == 0:
                ctx.scope_mgr.push_loop(ctx.indent_depth)
                ctx.line_has_loop = True
            ctx.last_token_was_operand = False
        elif emitted_kw == "while":
            if ctx.paren_depth == 0:
                ctx.scope_mgr.push_loop(ctx.indent_depth)
                ctx.line_has_loop = True
            ctx.last_token_was_operand = False
        elif emitted_kw == "import":
            ctx.import_state = "import_modules"
            ctx.last_token_was_operand = False
        elif emitted_kw == "from":
            ctx.import_state = "from_module"
            ctx.from_has_seen_module = False
            ctx.last_token_was_operand = False
        elif emitted_kw == "as":
            ctx.in_as_target = True
            ctx.as_target_base_paren_depth = ctx.paren_depth
            ctx.last_token_was_operand = False
        elif emitted_kw == "global":
            ctx.in_global_stmt = True
            ctx.last_token_was_operand = False
        elif emitted_kw == "nonlocal":
            ctx.in_nonlocal_stmt = True
            ctx.last_token_was_operand = False
        elif emitted_kw == "lambda":
            ctx.in_def_signature = True
            ctx.in_lambda_signature = True
            ctx.def_paren_depth = ctx.paren_depth
            ctx.expecting_param_name = True
            ctx.lambda_paren_depths.append(ctx.paren_depth)
            ctx.line_has_loop = False
            ctx.last_token_was_operand = False
        elif emitted_kw in INFIX_OPERATOR_TARGETS or emitted_kw in NON_OPERAND_KEYWORDS:
            ctx.last_token_was_operand = False
        else:
            ctx.last_token_was_operand = True

    def _try_resolve_scoped_phrase_alias(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Kiểm tra và áp dụng `phrase_aliases` trong phạm vi hiện hành (A1, A5)."""
        alias_len, alias_rep = ctx.scope_mgr.resolve_phrase_alias(ctx.tokens, ctx.idx)
        if alias_len > 0 and alias_rep is not None:
            if not (alias_len == 1 and alias_rep == tok.string):
                ctx.add_replacement(tok, ctx.tokens[ctx.idx + alias_len - 1], alias_rep)
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = alias_rep
            ctx.last_token_was_operand = True
            ctx.idx += alias_len
            return True
        return False

    @staticmethod
    def _emit_plain_identifier(ctx: TranspileContext, name: str | None) -> None:
        """Đánh dấu token định danh vừa được phát ra nguyên trạng (không dịch từ điển)."""
        ctx.prev_emitted_keyword = None
        ctx.last_emitted_ident = name
        ctx.last_token_was_operand = True

    def _try_handle_declaration_like_name(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """Xử lý NAME là đích gán đơn hoặc tên tham số từ khóa; trả về True nếu đã xử lý xong."""
        if not ctx.in_def_signature and not ctx.in_type_annotation and self._is_assignment_target_single_name(
            ctx.tokens, ctx.idx, ctx.paren_depth
        ):
            if ctx.idx + 1 < len(ctx.tokens) and ctx.tokens[ctx.idx + 1].string == ":":
                ctx.pending_var_annotation = True
            ctx.scope_mgr.add_identifier(tok.string)
            self._emit_plain_identifier(ctx, tok.string)
            ctx.idx += 1
            return True

        if self._is_keyword_argument_name(
            ctx.tokens, ctx.idx, ctx.paren_depth, ctx.fstring_debug_depths
        ):
            if not ctx.in_def_signature:
                alias = resolve_keyword_argument_name((tok.string,))
                if alias is not None:
                    ctx.add_replacement(tok, tok, alias)
                    self._emit_plain_identifier(ctx, alias)
                    ctx.idx += 1
                    return True
            self._emit_plain_identifier(ctx, tok.string)
            ctx.idx += 1
            return True
        return False

    def _try_handle_multiword_keyword_argument(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> bool:
        """
        Dịch tham số từ khóa nhiều âm tiết trong lời gọi hàm:
        `sắp xếp(ds, đảo ngược=Đúng)` → `sorted(ds, reverse=True)`.
        """
        if ctx.in_def_signature or ctx.paren_depth <= 0 or ctx.idx == 0:
            return False
        prev_tok = ctx.tokens[ctx.idx - 1]
        if not (prev_tok.type == tokenize.OP and prev_tok.string in ("(", ",")):
            return False
        words, end_idx = self._scan_name_run(ctx.tokens, ctx.idx)
        if len(words) < 2 or end_idx >= len(ctx.tokens):
            return False
        eq_tok = ctx.tokens[end_idx]
        if not (eq_tok.type == tokenize.OP and eq_tok.string == "="):
            return False
        words_tuple = tuple(words)
        alias = resolve_keyword_argument_name(words_tuple)
        target = alias if alias is not None else "_".join(words)
        ctx.add_replacement(tok, ctx.tokens[end_idx - 1], target)
        self._emit_plain_identifier(ctx, target)
        ctx.idx = end_idx
        return True

    def _handle_general_name_token(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> None:
        """Xử lý token NAME thông thường qua `phrase_aliases`, bảng quy tắc ngữ cảnh và cây Trie."""
        if self._try_handle_declaration_like_name(ctx, tok):
            return

        if self._try_resolve_scoped_phrase_alias(ctx, tok):
            return

        in_loop = (
            (ctx.scope_mgr.in_current_scope_loop() or ctx.line_has_loop)
            and not ctx.lambda_paren_depths
            and ctx.pending_scope_kind != "class"
        )
        raw_len, raw_rep = self.keyword_trie.match_longest_in_tokens(ctx.tokens, ctx.idx)
        m_len, rep_str = apply_contextual_rules(
            ctx.tokens, ctx.idx, raw_len, raw_rep, ctx.scope_mgr, ctx.last_token_was_operand,
            in_loop=in_loop, keyword_trie=self.keyword_trie, in_type_annotation=ctx.in_type_annotation,
        )

        if m_len > 0 and rep_str is not None:
            # `từ thư viện ...` / `nhập thư viện ...`: chỉ tiêu thụ từ khóa đầu,
            # nhường phần `thư viện <tên module>` cho bộ xử lý module phía sau.
            if (
                m_len > 1
                and rep_str in ("import", "from")
                and tok.string.lower() in ("từ", "tu", "nhập", "nhap", "nạp", "nap", "dùng", "dung", "gọi", "goi")
            ):
                m_len = 1
            ctx.add_replacement(tok, ctx.tokens[ctx.idx + m_len - 1], rep_str)
            self._update_state_after_keyword_emission(ctx, rep_str)
            ctx.idx += m_len
            return

        if tok.string in ("def", "class", "import", "from", "as", "for", "global", "nonlocal") or (
            tok.string in NON_OPERAND_KEYWORDS or tok.string in INFIX_OPERATOR_TARGETS
        ):
            if tok.string == "def":
                ctx.in_def_signature = True
                ctx.in_lambda_signature = False
                ctx.def_paren_depth = None
                ctx.expecting_param_name = False
            self._update_state_after_keyword_emission(ctx, tok.string)
        else:
            self._emit_plain_identifier(ctx, tok.string)
        ctx.idx += 1

    def _handle_string_or_name_token(
        self, ctx: TranspileContext, tok: tokenize.TokenInfo
    ) -> None:
        """Xử lý token `STRING` hoặc `NAME`."""
        if tok.type == tokenize.STRING:
            if "{" in tok.string and self._is_fstring_literal(tok.string):
                active_ids = ctx.scope_mgr.snapshot_active_identifiers()
                new_fstr = self._transpile_fstring_token(tok.string, active_ids)
                if new_fstr != tok.string:
                    if tok.start[0] == tok.end[0]:
                        ctx.add_replacement(tok, tok, new_fstr)
                    else:
                        ctx.multiline_replacements.append((tok.start, tok.end, new_fstr))
            ctx.last_token_was_operand = True
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = None
            ctx.idx += 1
            return

        if tok.start[0] in ctx.prescanned_comp_vars:
            for cv in ctx.prescanned_comp_vars[tok.start[0]]:
                ctx.scope_mgr.add_identifier(cv)

        multiword = ctx.prescanned_multiword_lhs.get(ctx.idx)
        if multiword is not None:
            count, joined_name = multiword
            words = tuple(ctx.tokens[ctx.idx + k].string for k in range(count))
            ctx.add_replacement(tok, ctx.tokens[ctx.idx + count - 1], joined_name)
            ctx.scope_mgr.add_identifier(joined_name)
            ctx.scope_mgr.add_phrase_alias(words, joined_name)
            self._emit_plain_identifier(ctx, joined_name)
            ctx.idx += count
            return

        if self._handle_declaration_context_name(ctx, tok):
            return
        if self._handle_def_signature_name(ctx, tok):
            return
        if self._handle_for_target_name(ctx, tok):
            return
        if self._try_handle_multiword_keyword_argument(ctx, tok):
            return
        self._handle_general_name_token(ctx, tok)

    def _process_single_token(self, ctx: TranspileContext) -> None:
        """Điều phối xử lý một token tại `ctx.idx`."""
        tok = ctx.tokens[ctx.idx]

        if tok.type == tokenize.INDENT:
            ctx.indent_depth += 1
            if ctx.pending_scope_kind is not None:
                ctx.scope_mgr.push_scope(ctx.pending_scope_kind, ctx.indent_depth)
                ctx.pending_scope_kind = None
            ctx.prev_emitted_keyword = None
            ctx.last_token_was_operand = False
            ctx.idx += 1
        elif tok.type == tokenize.DEDENT:
            ctx.indent_depth = max(0, ctx.indent_depth - 1)
            ctx.scope_mgr.pop_exited_block_scopes(ctx.indent_depth)
            ctx.prev_emitted_keyword = None
            ctx.last_token_was_operand = False
            ctx.idx += 1
        elif tok.type == tokenize.NEWLINE:
            ctx.reset_line_state()
            ctx.idx += 1
        elif tok.type in (tokenize.NL, tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER):
            ctx.idx += 1
        elif FSTRING_START_TYPE is not None and tok.type in (
            FSTRING_START_TYPE, FSTRING_MIDDLE_TYPE, FSTRING_END_TYPE
        ):
            if tok.type == FSTRING_START_TYPE:
                ctx.fstring_stack.append(ctx.paren_depth)
            elif tok.type == FSTRING_END_TYPE and ctx.fstring_stack:
                ctx.fstring_stack.pop()
            ctx.prev_emitted_keyword = None
            ctx.last_token_was_operand = tok.type == FSTRING_END_TYPE
            ctx.idx += 1
        elif tok.type == tokenize.OP:
            self._handle_op_token(ctx, tok)
            ctx.idx += 1
        elif tok.type == tokenize.NUMBER:
            ctx.last_token_was_operand = True
            ctx.prev_emitted_keyword = None
            ctx.last_emitted_ident = None
            ctx.idx += 1
        elif tok.type in (tokenize.STRING, tokenize.NAME):
            self._handle_string_or_name_token(ctx, tok)
        else:
            ctx.idx += 1

    @staticmethod
    def _apply_replacements_to_lines(
        lines: list[str],
        replacements_per_line: dict[int, list[tuple[int, int, str]]],
        multiline_replacements: list[tuple[tuple[int, int], tuple[int, int], str]],
    ) -> str:
        """Áp dụng các bản vá thay thế token lên từng dòng và chuỗi f-string đa dòng."""
        col_shift: dict[tuple[int, int], int] = {}
        for (s_row, s_col), (e_row, e_col), _ in multiline_replacements:
            col_shift[(s_row, s_col)] = sum(
                len(rep) - (ec - sc)
                for sc, ec, rep in replacements_per_line.get(s_row - 1, [])
                if ec <= s_col
            )
            col_shift[(e_row, e_col)] = sum(
                len(rep) - (ec - sc)
                for sc, ec, rep in replacements_per_line.get(e_row - 1, [])
                if ec <= e_col
            )

        output_lines: list[str] = []
        for line_idx, original_line in enumerate(lines):
            if line_idx not in replacements_per_line:
                output_lines.append(original_line)
                continue
            modified = original_line
            for start_col, end_col, rep in sorted(
                replacements_per_line[line_idx], key=lambda x: x[0], reverse=True
            ):
                modified = modified[:start_col] + rep + modified[end_col:]
            output_lines.append(modified)

        for (s_row, s_col), (e_row, e_col), new_fstr in reversed(multiline_replacements):
            s_idx, e_idx = s_row - 1, e_row - 1
            adj_s = s_col + col_shift.get((s_row, s_col), 0)
            adj_e = e_col + col_shift.get((e_row, e_col), 0)
            combined = (
                output_lines[s_idx][:adj_s] + new_fstr + output_lines[e_idx][adj_e:]
            ).splitlines(keepends=True)
            output_lines[s_idx : e_idx + 1] = combined

        return "".join(output_lines)

    @staticmethod
    def _prescan_module_globals(tokens: list[tokenize.TokenInfo]) -> set[str]:
        """Quét trước định danh gán/định nghĩa ở cấp module để dùng trước dòng khai báo không bị dịch nhầm."""
        reserved = {
            "nếu", "neu", "khi", "cho", "hàm", "ham", "lớp", "lop", "trả", "tra",
            "nhập", "nhap", "từ", "tu", "với", "voi", "thử", "thu", "nâng", "nang",
            "xóa", "xoa", "in", "if", "elif", "else", "for", "while", "def", "class",
            "return", "import", "from", "with", "try", "except", "finally", "raise",
            "del", "assert", "pass", "break", "continue", "global", "nonlocal", "async",
        }
        found: set[str] = set()
        indent_depth = 0
        paren_depth = 0
        n = len(tokens)
        i = 0
        while i < n:
            tok = tokens[i]
            if tok.type == tokenize.INDENT:
                indent_depth += 1
            elif tok.type == tokenize.DEDENT:
                indent_depth = max(0, indent_depth - 1)
            elif tok.type == tokenize.OP:
                if tok.string in ("(", "[", "{"):
                    paren_depth += 1
                elif tok.string in (")", "]", "}"):
                    paren_depth = max(0, paren_depth - 1)
            elif tok.type == tokenize.NAME and indent_depth == 0 and paren_depth == 0:
                at_stmt = i == 0 or tokens[i - 1].type in (tokenize.ENCODING, tokenize.NEWLINE, tokenize.NL, tokenize.DEDENT) or (tokens[i - 1].type == tokenize.OP and tokens[i - 1].string == ";")
                if at_stmt and i + 1 < n and tokens[i + 1].type == tokenize.OP and tokens[i + 1].string == "=":
                    if tok.string.lower() not in reserved:
                        found.add(tok.string)
                # Module-level `def name` / `class name` / `hàm name` / `lớp name`
                elif tok.string.lower() in ("def", "class", "hàm", "ham", "lớp", "lop"):
                    if i + 1 < n and tokens[i + 1].type == tokenize.NAME:
                        if tokens[i + 1].string.lower() not in reserved:
                            found.add(tokens[i + 1].string)
            i += 1
        return found

    def transpile_with_map(
        self,
        source_code: str,
        user_defined_identifiers: set[str] | None = None,
        _preserve_last_replacements: bool = True,
    ) -> tuple[str, SourceMap]:
        """Biên dịch mã nguồn Kyn và trả về `(transpiled_code, SourceMap)`."""
        if not source_code:
            return "", SourceMap()
        if not source_code.isascii() and not unicodedata.is_normalized("NFC", source_code):
            _masked, _lits = _mask_strings_and_comments(source_code)
            source_code = _unmask_literals(unicodedata.normalize("NFC", _masked), _lits)
        source_code = preprocess_super_syntax(source_code)

        byte_stream = io.BytesIO(source_code.encode("utf-8"))

        try:
            raw_tokens = list(tokenize.tokenize(byte_stream.readline))
        except tokenize.TokenError:
            fallback = self._fallback_line_transpile(source_code, user_defined_identifiers)
            return fallback, SourceMap()
        raw_tokens = _normalize_name_tokens(raw_tokens)

        merged_initial = set(user_defined_identifiers) if user_defined_identifiers else set()
        merged_initial.update(self._prescan_module_globals(raw_tokens))
        scope_mgr = LexicalScopeManager(initial_module_vars=merged_initial)

        lines = source_code.splitlines(keepends=True)
        if not lines:
            return source_code, SourceMap()

        ctx = TranspileContext(
            tokens=raw_tokens,
            scope_mgr=scope_mgr,
            prescanned_comp_vars=self._prescan_comprehension_and_case_vars(raw_tokens),
            prescanned_multiword_lhs=self._prescan_multiword_assignments(raw_tokens),
            dot_called_methods=prescan_dot_called_methods(raw_tokens),
        )
        while ctx.idx < len(raw_tokens):
            self._process_single_token(ctx)

        sorted_map = {
            l_idx: sorted(r_list, key=lambda x: x[0])
            for l_idx, r_list in ctx.replacements_per_line.items()
        }
        source_map = SourceMap(line_replacements=sorted_map, warnings=tuple(ctx.warnings))
        if _preserve_last_replacements:
            with self._lock:
                self.last_line_replacements = sorted_map
                self.last_warnings = list(ctx.warnings)

        transpiled = self._apply_replacements_to_lines(
            lines, ctx.replacements_per_line, ctx.multiline_replacements
        )
        return transpiled, source_map

    def transpile(
        self,
        source_code: str,
        user_defined_identifiers: set[str] | None = None,
        _preserve_last_replacements: bool = True,
    ) -> str:
        """Biên dịch chuỗi mã nguồn Kyn sang mã nguồn Python hợp lệ."""
        transpiled, _ = self.transpile_with_map(
            source_code,
            user_defined_identifiers=user_defined_identifiers,
            _preserve_last_replacements=_preserve_last_replacements,
        )
        return transpiled

    def map_transpiled_col_to_original_col(
        self, line_no_1based: int, transpiled_col_1based: int
    ) -> int:
        """Ánh xạ ngược cột từ dòng Python đã dịch về cột trên dòng `.kyn` gốc."""
        with self._lock:
            smap = SourceMap(line_replacements=dict(self.last_line_replacements))
        return smap.map_transpiled_col_to_original_col(line_no_1based, transpiled_col_1based)

    @staticmethod
    def _scan_triple_quote_state_on_line(
        line: str, in_triple_quote: str | None
    ) -> str | None:
        """Theo dõi trạng thái chuỗi nháy ba `'''` / `\"\"\"` trên một dòng đơn."""
        i = 0
        n = len(line)
        single_quote: str | None = None

        while i < n:
            ch = line[i]
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if in_triple_quote is not None:
                if line.startswith(in_triple_quote, i):
                    in_triple_quote = None
                    i += 3
                else:
                    i += 1
                continue
            if single_quote is not None:
                if ch == single_quote:
                    single_quote = None
                i += 1
                continue
            if ch == "#":
                break
            if line.startswith(("'''", '"""'), i):
                in_triple_quote = line[i : i + 3]
                i += 3
                continue
            if ch in ("'", '"'):
                single_quote = ch
            i += 1

        return in_triple_quote

    def _fallback_line_transpile(
        self,
        source_code: str,
        user_defined_identifiers: set[str] | None = None,
    ) -> str:
        """Dịch từng dòng an toàn khi mã nguồn có chuỗi đa dòng hoặc ngoặc chưa đóng."""
        isolated_ids = set(user_defined_identifiers) if user_defined_identifiers else set()
        result_lines: list[str] = []
        in_triple: str | None = None

        for line in source_code.splitlines(keepends=True):
            if in_triple is not None:
                result_lines.append(line)
                in_triple = self._scan_triple_quote_state_on_line(line, in_triple)
                continue

            new_triple = self._scan_triple_quote_state_on_line(line, None)
            if new_triple is not None:
                q_idx = line.find(new_triple)
                prefix_pos = q_idx
                while prefix_pos > 0 and line[prefix_pos - 1].isalpha():
                    prefix_pos -= 1
                head = self.transpile_single_line_safe(
                    line[:prefix_pos], user_defined_identifiers=isolated_ids
                )
                result_lines.append(head + line[prefix_pos:])
                in_triple = new_triple
            else:
                result_lines.append(
                    self.transpile_single_line_safe(line, user_defined_identifiers=isolated_ids)
                )

        return "".join(result_lines)

    def transpile_single_line_safe(
        self,
        line: str,
        user_defined_identifiers: set[str] | None = None,
    ) -> str:
        """Biên dịch một dòng đơn lẻ (kể cả khi dòng đang mở ngoặc chưa đóng trong REPL)."""
        if not line:
            return line

        try:
            list(tokenize.tokenize(io.BytesIO(line.encode("utf-8")).readline))
        except (tokenize.TokenError, IndentationError, TabError):
            incomplete = True
        else:
            return self.transpile(
                line,
                user_defined_identifiers=user_defined_identifiers,
                _preserve_last_replacements=False,
            )
        if not incomplete:  # pragma: no cover - defensive invariant
            return line

        sentinel = " #__KYN_EOS__"
        for pad in (")", "]", "}", ")))", "]]]", "}}}"):
            padded = line.rstrip("\r\n") + pad + sentinel + "\n"
            try:
                list(tokenize.tokenize(io.BytesIO(padded.encode("utf-8")).readline))
                transpiled = self.transpile(
                    padded,
                    user_defined_identifiers=user_defined_identifiers,
                    _preserve_last_replacements=False,
                )
                pos = transpiled.rfind(pad + sentinel)
                if pos != -1:
                    return transpiled[:pos] + ("\n" if line.endswith("\n") else "")
            except (tokenize.TokenError, IndentationError, TabError):
                continue

        return line


DEFAULT_TRANSPILER = KynTranspiler()
GLOBAL_TRANSPILER = DEFAULT_TRANSPILER


REVERSE_KW_MAP: dict[str, str] = {
    "def": "hàm",
    "class": "lớp",
    "if": "nếu",
    "elif": "còn nếu",
    "else": "nếu không thì",
    "for": "lặp với",
    "while": "trong khi",
    "return": "trả về",
    "yield": "sinh ra",
    "import": "nhập",
    "from": "từ",
    "as": "như",
    "pass": "không làm gì",
    "break": "dừng vòng lặp",
    "continue": "tiếp tục",
    "try": "thử",
    "except": "ngoại trừ",
    "finally": "cuối cùng",
    "with": "với",
    "async": "bất đồng bộ",
    "await": "chờ",
    "and": "và",
    "or": "hoặc",
    "not": "không phải",
    "in": "trong",
    "is": "là",
    "lambda": "hàm ẩn danh",
    "raise": "ném lỗi",
    "global": "toàn cục",
    "nonlocal": "phi cục bộ",
    "assert": "khẳng định",
    "match": "so khớp mẫu",
    "case": "trường hợp",
    "True": "đúng",
    "False": "sai",
    "None": "không có",
}

REVERSE_BUILTIN_MAP: dict[str, str] = {
    "print": "in_ra",
    "len": "độ_dài",
    "range": "dãy_số",
    "sorted": "sắp_xếp",
    "sum": "tổng",
    "min": "nhỏ_nhất",
    "max": "lớn_nhất",
    "abs": "giá_trị_tuyệt_đối",
    "all": "tất_cả",
    "any": "bất_kỳ",
    "open": "mở_tệp",
    "isinstance": "là_thể_hiện",
    "enumerate": "liệt_kê",
    "zip": "ghép_đôi",
    "map": "ánh_xạ",
    "filter": "lọc",
    "input": "nhập_liệu",
    "int": "số_nguyên",
    "float": "số_thực",
    "str": "chuỗi",
    "bool": "đúng_sai",
    "list": "danh_sách",
    "dict": "từ_điển",
    "set": "tập_hợp",
    "tuple": "bộ",
    "reversed": "đảo_ngược",
    "__init__": "khởi_tạo",
    "__str__": "thành_chuỗi",
    "__repr__": "biểu_diễn",
    "__len__": "độ_dài",
    "__getitem__": "lấy_mục",
    "__setitem__": "gán_mục",
    "__iter__": "bộ_lặp",
    "__next__": "tiếp_theo",
    "__enter__": "bắt_đầu",
    "__exit__": "kết_thúc",
}


def _collect_python_defined_names(source_code: str) -> set[str]:
    """
    Thu thập mọi định danh do người dùng định nghĩa trong mã Python.

    Mục đích: `python_to_kyn` không được dịch tên biến/hàm/lớp của người dùng,
    kể cả khi họ cố tình đặt tên trùng builtin như `list`, `str`, `print`.
    """
    names: set[str] = set()
    try:
        tree = ast.parse(source_code)
    except (SyntaxError, ValueError, TypeError):
        return names

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            if node.asname:
                names.add(node.asname)
            else:
                names.add(node.name.split(".")[0])
        elif isinstance(node, ast.MatchAs) and node.name or isinstance(node, ast.MatchStar) and node.name:
            names.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
    return names


def _reverse_token_replacements(
    tokens: list[tokenize.TokenInfo],
    protected: set[str],
) -> list[tuple[tuple[int, int], tuple[int, int], str]]:
    """Tạo danh sách thay thế token Python -> Kyn, bảo vệ định danh người dùng."""
    replacements: list[tuple[tuple[int, int], tuple[int, int], str]] = []
    handled: set[int] = set()
    significant_indices = [
        i for i, tok in enumerate(tokens)
        if tok.type not in (
            tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENCODING,
        )
    ]

    for pos, i in enumerate(significant_indices):
        if i in handled:
            continue
        tok = tokens[i]
        if tok.type != tokenize.NAME:
            continue
        val = tok.string
        prev_tok = tokens[significant_indices[pos - 1]] if pos > 0 else None
        is_dot = prev_tok is not None and prev_tok.string == "."

        nxt = tokens[significant_indices[pos + 1]] if pos + 1 < len(significant_indices) else None
        if not is_dot and nxt is not None and nxt.type == tokenize.NAME:
            if (val, nxt.string) == ("not", "in"):
                replacements.append((tok.start, nxt.end, "không nằm trong"))
                handled.update({i, significant_indices[pos + 1]})
                continue
            if (val, nxt.string) == ("is", "not"):
                replacements.append((tok.start, nxt.end, "không là"))
                handled.update({i, significant_indices[pos + 1]})
                continue

        if not is_dot and val in protected:
            continue

        rep = None
        if not is_dot and val in REVERSE_KW_MAP:
            rep = REVERSE_KW_MAP[val]
        elif not is_dot and val in REVERSE_BUILTIN_MAP or is_dot and val.startswith("__") and val in REVERSE_BUILTIN_MAP:
            rep = REVERSE_BUILTIN_MAP[val]
        if rep:
            replacements.append((tok.start, tok.end, rep))
    return replacements


def _apply_reverse_replacements(
    source_code: str,
    replacements: list[tuple[tuple[int, int], tuple[int, int], str]],
) -> str:
    """Áp dụng các thay thế theo tọa độ token, từ cuối về đầu để không lệch cột."""
    lines = source_code.splitlines(keepends=True)
    replacements.sort(key=lambda r: (r[0][0], r[0][1]), reverse=True)
    for (s_row, s_col), (e_row, e_col), rep in replacements:
        if s_row != e_row:
            continue  # token Python không thể trải nhiều dòng.
        line = lines[s_row - 1]
        lines[s_row - 1] = line[:s_col] + rep + line[e_col:]
    return "".join(lines)


def python_to_kyn(source_code: str) -> str:
    """
    Chuyển đổi ngược mã nguồn Python chuẩn sang mã nguồn Kyn tiếng Việt tự nhiên.

    Đặc điểm:
    - Bảo toàn thụt lề, comment, chuỗi ký tự nguyên văn.
    - Bảo toàn tên biến/hàm/lớp/thuộc tính do người dùng định nghĩa (kể cả trùng builtin).
    - Xử lý đúng các cụm `not in`, `is not` và toán tử `in` của Python.
    - Chỉ dịch khi token thực sự là từ khóa/builtin, không dịch trong chuỗi/comment.
    """
    if not source_code.strip():
        return source_code
    try:
        tokens = list(tokenize.tokenize(io.BytesIO(source_code.encode("utf-8")).readline))
    except (tokenize.TokenError, IndentationError, TabError):
        return source_code
    tokens = _normalize_name_tokens(tokens)

    protected = {
        name if name.isascii() else unicodedata.normalize("NFC", name)
        for name in _collect_python_defined_names(source_code)
    }
    replacements = _reverse_token_replacements(tokens, protected)
    return _apply_reverse_replacements(source_code, replacements)


def translate_source(
    source_code: str,
    src_lang: str = "vi",
    dst_lang: str = "en",
) -> str:
    """Dịch mã nguồn Kyn giữa các Language Pack (`vi` <-> `en`), giữ nguyên comment và chuỗi."""
    src_code = (src_lang or "vi").strip().lower()
    dst_code = (dst_lang or "en").strip().lower()
    if src_code not in ("vi", "en"):
        raise ValueError(f"Ngôn ngữ nguồn không hợp lệ: {src_lang!r}. Chỉ hỗ trợ 'vi' hoặc 'en'.")
    if dst_code not in ("vi", "en"):
        raise ValueError(f"Ngôn ngữ đích không hợp lệ: {dst_lang!r}. Chỉ hỗ trợ 'vi' hoặc 'en'.")
    if src_code == dst_code:
        return source_code
    if src_code == "vi" and dst_code == "en":
        return DEFAULT_TRANSPILER.transpile(source_code)
    return python_to_kyn(source_code)
