"""
Bảng quy tắc ngữ cảnh (`ContextualRuleTable`) giải quyết các từ khóa nhập nhằng trong Kyn.

Tập trung toàn bộ logic phân giải nhập nhằng vào một nơi duy nhất:
1. A1 — Phân biệt tên hàm/phương thức tự nhiên (`cộng`, `trừ`, `nhân`, `chia`, `bằng`, `lặp`, `độ dài`)
   với phương thức ma thuật dunder (`__add__`, `__len__`, ...).
2. A4 — Phân giải `bỏ qua`: chỉ dịch thành `continue` khi nằm trong vòng lặp của CHÍNH scope hiện tại
   (không kế thừa qua ranh giới `def`, `async def`, `class`, `lambda`). Ngoài vòng lặp dịch thành `pass`.
3. A5 — Phân giải tên tiếng Việt được nạp sau `from <module> import <tên>` và lưu vào phạm vi.
4. A6 — Toán tử bằng lời ở chế độ INFIX ONLY (`cộng`, `trừ`, `nhân`, `chia`, `chia cho`, `mũ`,
   `lũy thừa`, `bằng`, `khác`, và toán tử gán kết hợp `cộng bằng`, `trừ bằng`, `nhân bằng`, `chia bằng`).
5. Bước 2 — Cờ ngữ cảnh (`ContextFlags`: `call_only`, `annotation_only`, `infix_only`, `dot_only`)
   bảo vệ các từ đơn dễ trùng tên biến (`tổng`, `chuỗi`, `mảng`, `logic`, `đếm`, `tìm`, `lấy`, `thêm`, `xóa`),
   đồng thời hỗ trợ `xóa <biến>` ở đầu câu lệnh (`del <biến>`).
"""

import keyword
import tokenize
from collections.abc import Callable
from dataclasses import dataclass

from .lexicon import INFIX_OPERATOR_TARGETS, STDLIB_MODULE_TARGETS
from .scope import LexicalScopeManager
from .trie import PhraseTrie

FSTRING_START_TYPE = getattr(tokenize, "FSTRING_START", None)

STDLIB_FROM_IMPORT_CLASS_ALIASES: dict[tuple[str, ...], str] = {
    ("bộ", "đếm"): "Counter",
    ("bo", "dem"): "Counter",
    ("bộđếm",): "Counter",
    ("từ", "điển", "mặc", "định"): "defaultdict",
    ("tu", "dien", "mac", "dinh"): "defaultdict",
    ("từđiểnmặcđịnh",): "defaultdict",
    ("hàng", "đợi", "hai", "đầu"): "deque",
    ("hang", "doi", "hai", "dau"): "deque",
    ("hàngđợihaiđầu",): "deque",
    ("bộ", "giá", "trị", "đặt", "tên"): "namedtuple",
    ("bo", "gia", "tri", "dat", "ten"): "namedtuple",
    ("bộgiátrịđặttên",): "namedtuple",
    ("lớp_dữ_liệu",): "dataclass",
    ("lớp", "dữ", "liệu"): "dataclass",
    ("bộ_nhớ_đệm_lru",): "lru_cache",
    ("bộ", "nhớ", "đệm", "lru"): "lru_cache",
    ("lớp_cơ_sở_trừu_tượng",): "ABC",
    ("phương_thức_trừu_tượng",): "abstractmethod",
    ("từ_điển_mặc_định",): "defaultdict",
    ("hàng_đợi_hai_đầu",): "deque",
    ("bộ_giá_trị_đặt_tên",): "namedtuple",
    ("bộ_đếm",): "Counter",
}


def _scan_same_line_names(
    tokens: list[tokenize.TokenInfo], start: int
) -> tuple[list[str], int]:
    """Thu thập dãy token NAME liên tiếp trên cùng dòng bắt đầu từ `start`."""
    line_no = tokens[start].start[0]
    j = start
    words: list[str] = []
    while j < len(tokens) and tokens[j].type == tokenize.NAME and tokens[j].start[0] == line_no:
        words.append(tokens[j].string)
        j += 1
    return words, j

UNAMBIGUOUS_DUNDER_TARGETS: set[str] = {
    "__init__",
    "__post_init__",
    "__new__",
    "__str__",
    "__repr__",
    "__enter__",
    "__exit__",
    "__aenter__",
    "__aexit__",
    "__prepare__",
    "__init_subclass__",
    "__slots__",
    "__name__",
    "__file__",
    "__doc__",
    "__dict__",
    "__class__",
}

INFIX_ONLY_OPERATOR_TARGETS: set[str] = {
    "+",
    "-",
    "*",
    "/",
    "//",
    "%",
    "**",
    "==",
    "!=",
    "+=",
    "-=",
    "*=",
    "/=",
    "//=",
    "%=",
    "**=",
}

STATEMENT_OR_INFIX_KEYWORDS: set[str] = {
    "if", "elif", "if not", "elif not", "else", "for", "async for", "while",
    "return", "yield", "yield from", "def", "async def", "class", "import",
    "from", "as", "with", "async with", "try", "except", "except*", "finally",
    "raise", "assert", "del", "pass", "break", "continue", "global", "nonlocal",
    "in", "not in", "is", "is not", "and", "or",
}


def is_followed_by_open_paren(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
    """Kiểm tra xem token thực sự liền kề sau `idx` có phải là dấu ngoặc mở `(` hay không."""
    next_idx = idx + 1
    while next_idx < len(tokens):
        next_tok = tokens[next_idx]
        if next_tok.type in (tokenize.NL, tokenize.COMMENT):
            next_idx += 1
            continue
        return next_tok.type == tokenize.OP and next_tok.string == "("
    return False


def is_followed_by_empty_parens(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
    """Kiểm tra xem ngay sau `idx` có phải là cặp ngoặc tròn rỗng `()` hay không."""
    if idx + 2 >= len(tokens):
        return False
    t1, t2 = tokens[idx + 1], tokens[idx + 2]
    return t1.type == tokenize.OP and t1.string == "(" and t2.type == tokenize.OP and t2.string == ")"


def is_followed_immediately_by_colon(tokens: list[tokenize.TokenInfo], after_idx: int) -> bool:
    """Kiểm tra xem ngay sau cụm từ kết thúc tại `after_idx - 1` có phải là dấu `:` hay không."""
    if after_idx < len(tokens):
        tok = tokens[after_idx]
        return tok.type == tokenize.OP and tok.string == ":"
    return False


def is_preceded_by_dot(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
    """Kiểm tra xem token tại `idx` có đứng ngay sau dấu chấm `.` hay không."""
    if idx <= 0:
        return False
    prev_tok = tokens[idx - 1]
    return prev_tok.type == tokenize.OP and prev_tok.string == "."


def is_at_statement_start(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
    """Kiểm tra xem token tại `idx` có nằm ở đầu câu lệnh hay không."""
    if idx == 0:
        return True
    prev_tok = tokens[idx - 1]
    if prev_tok.type in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING):
        return True
    return prev_tok.type == tokenize.OP and prev_tok.string in (";", ":")


def has_valid_right_operand(
    tokens: list[tokenize.TokenInfo],
    after_idx: int,
    scope_mgr: LexicalScopeManager,
    keyword_trie: PhraseTrie | None = None,
) -> bool:
    """Kiểm tra xem vị trí `after_idx` có mở đầu một toán hạng vế phải hợp lệ hay không."""
    n = len(tokens)
    curr = after_idx
    while curr < n and tokens[curr].type in (tokenize.NL, tokenize.COMMENT):
        curr += 1
    if curr >= n:
        return False

    rtok = tokens[curr]
    if rtok.type in (tokenize.NUMBER, tokenize.STRING):
        return True
    if FSTRING_START_TYPE is not None and rtok.type == FSTRING_START_TYPE:
        return True
    if rtok.type == tokenize.OP:
        return rtok.string in ("(", "[", "{", "+", "-", "~")
    if rtok.type == tokenize.NAME:
        if scope_mgr.is_defined(rtok.string):
            return True
        a_len, _ = scope_mgr.resolve_phrase_alias(tokens, curr)
        if a_len > 0:
            return True
        if keyword_trie is not None:
            m_len, m_rep = keyword_trie.match_longest_in_tokens(tokens, curr)
            if m_len > 0 and m_rep is not None:
                if m_rep in INFIX_OPERATOR_TARGETS or m_rep in STATEMENT_OR_INFIX_KEYWORDS:
                    return False
        return rtok.string not in STATEMENT_OR_INFIX_KEYWORDS
    return False


def prescan_dot_called_methods(tokens: list[tokenize.TokenInfo]) -> set[tuple[str, ...]]:
    """
    Quét toàn bộ luồng token của tệp để tìm các tên phương thức được gọi qua dấu chấm `.tên(`.
    Phân biệt hoàn toàn với lời gọi hàm dựng sẵn không có dấu chấm như `độ dài(x)`.
    """
    dot_methods: set[tuple[str, ...]] = set()
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.type == tokenize.OP and tok.string == ".":
            j = i + 1
            words: list[str] = []
            line_no = tok.start[0]
            prev_col = tok.end[1]
            while j < n:
                t_j = tokens[j]
                if t_j.type == tokenize.NAME and t_j.start[0] == line_no and t_j.start[1] >= prev_col:
                    if words and t_j.start[1] == prev_col:
                        break
                    # `obj.attr in (...)`: `in` là toán tử, không phải âm tiết của tên phương thức.
                    if keyword.iskeyword(t_j.string) or t_j.string in ("match", "case"):
                        break
                    words.append(t_j.string)
                    prev_col = t_j.end[1]
                    j += 1
                else:
                    break
            if words and j < n and tokens[j].type == tokenize.OP and tokens[j].string == "(":
                exact_tuple = tuple(words)
                lower_tuple = tuple(w.lower() for w in words)
                dot_methods.add(exact_tuple)
                dot_methods.add(lower_tuple)
            i = j
        else:
            i += 1
    return dot_methods


@dataclass(frozen=True)
class DisambiguationRule:
    """Một quy tắc phân giải từ khóa nhập nhằng theo ngữ cảnh token."""

    name: str
    description: str
    resolver: Callable[
        [
            list[tokenize.TokenInfo],
            int,
            int,
            str | None,
            LexicalScopeManager,
            bool,
            bool,
            PhraseTrie | None,
            bool,
        ],
        tuple[int, str | None],
    ]


def _rule_ham_or_dinh_nghia_before_dunder(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Khi người dùng viết `hàm cộng(a, b):` hoặc `định nghĩa phép cộng(self, other):` ở đầu câu lệnh,
    tách từ khóa mở đầu (`hàm` / `định nghĩa`) thành `def` để phần tên hàm phía sau đi qua bộ phân giải A1.
    """
    if matched_len >= 2 and replacement is not None and replacement.startswith("__"):
        first_lower = tokens[idx].string.lower()
        if first_lower in ("hàm", "ham") and is_followed_by_open_paren(tokens, idx + matched_len - 1):
            return 1, "def"

    if matched_len == 0 and idx + 2 < len(tokens):
        w0 = tokens[idx].string.lower()
        w1 = tokens[idx + 1].string.lower() if tokens[idx + 1].type == tokenize.NAME else ""
        w2 = tokens[idx + 2].string.lower() if tokens[idx + 2].type == tokenize.NAME else ""
        if (w0, w1) in (("định", "nghĩa"), ("dinh", "nghia"), ("khai", "báo"), ("xây", "dựng")) and w2 in (
            "phép", "phep", "toán", "toan"
        ):
            return 2, "def"

    return matched_len, replacement


def _rule_context_flags_enforcement(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Thực thi cờ ngữ cảnh (`call_only`, `annotation_only`) cho các từ khóa dễ trùng tên biến
    như `tổng`, `chuỗi`, `mảng`, `logic`, và hỗ trợ `xóa <biến>` (`del <biến>`) ở đầu câu lệnh:
    - Nếu người dùng viết `xóa x` hoặc `xóa d['k']` ở đầu câu lệnh (không có `(` hay `=` theo sau),
      dịch thành `del`.
    - Nếu chỉ có `call_only=True`: chỉ dịch khi theo sau bởi `(`.
    - Nếu có cả `call_only=True` và `annotation_only=True`: chỉ dịch khi theo sau bởi `(`
      HOẶC đang nằm trong chú thích kiểu (`in_type_annotation`).
    - Nếu chỉ có `annotation_only=True`: chỉ dịch khi nằm trong chú thích kiểu.
    """
    if matched_len == 0 and tokens[idx].string.lower() == "xóa" and (
        is_at_statement_start(tokens, idx)
        and not is_followed_by_open_paren(tokens, idx)
        and idx + 1 < len(tokens)
        and tokens[idx + 1].type == tokenize.NAME
    ):
        return 1, "del"

    if matched_len <= 0 or replacement is None or keyword_trie is None:
        return matched_len, replacement

    flags = keyword_trie.get_flags_for_tokens(tokens, idx, matched_len)
    if not (flags.call_only or flags.annotation_only):
        return matched_len, replacement

    is_call = is_followed_by_open_paren(tokens, idx + matched_len - 1)
    if flags.call_only and flags.annotation_only:
        if not (is_call or in_type_annotation):
            return 0, None
    elif flags.call_only:
        if not is_call:
            return 0, None
    elif flags.annotation_only and not in_type_annotation:
        return 0, None

    return matched_len, replacement


# Tên tham số từ khóa tiếng Việt → tên tham số Python thật.
# Chỉ áp dụng khi tên nằm trong lời gọi hàm (sau `(` hoặc `,`) và đứng trước `=`.
KEYWORD_ARGUMENT_ALIASES: dict[str, str] = {
    "đảo_ngược": "reverse",
    "dao_nguoc": "reverse",
    "ngược": "reverse",
    "giảm_dần": "reverse",
    "giam_dan": "reverse",
    "phân_cách": "sep",
    "phan_cach": "sep",
    "cuối": "end",
    "kết_thúc": "end",
    "ket_thuc": "end",
    "tệp": "file",
    "chế_độ": "mode",
    "che_do": "mode",
    "mã_hóa": "encoding",
    "ma_hoa": "encoding",
    "lỗi": "errors",
    "khóa": "key",
    "khóa_sắp_xếp": "key",
    "mặc_định": "default",
    "mac_dinh": "default",
    "bắt_đầu": "start",
    "bat_dau": "start",
    "dừng": "stop",
    "bước": "step",
    "thụt_lề": "indent",
    "thut_le": "indent",
    "đảm_bảo_ascii": "ensure_ascii",
    "dam_bao_ascii": "ensure_ascii",
    "bỏ_qua_khóa": "skipkeys",
    "bo_qua_khoa": "skipkeys",
    "đích": "target",
    "mục_tiêu": "target",
    "muc_tieu": "target",
    "đối_số": "args",
    "doi_so": "args",
    "từ_khóa": "kwargs",
    "tu_khoa": "kwargs",
    "thời_gian_chờ": "timeout",
    "thoi_gian_cho": "timeout",
}


def resolve_keyword_argument_name(words: tuple[str, ...]) -> str | None:
    """Tra cứu tên tham số từ khóa tiếng Việt; trả `None` nếu không có ánh xạ."""
    if not words:
        return None
    joined = "_".join(words).lower()
    return KEYWORD_ARGUMENT_ALIASES.get(joined)


STATEMENT_KEYWORD_TARGETS: set[str] = {
    "if", "elif", "else", "for", "while", "try", "except", "finally", "with",
    "def", "class", "return", "raise", "break", "continue", "pass", "import",
    "from", "global", "nonlocal", "assert", "del", "yield", "match", "case",
    "async", "lambda",
}


def _rule_defined_prefix_vs_phrase(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Không ghép cụm nhiều âm tiết khi âm tiết đầu đã là biến người dùng định nghĩa.

    Ví dụ kinh điển: `tổng = 0` rồi viết `tổng = tổng cộng 5`. Từ điển có cụm
    `tổng cộng` → `sum`, nếu ưu tiên cụm dài sẽ sinh ra `tổng = sum 5` (lỗi cú pháp).
    Quy tắc này trả quyền ưu tiên cho biến đã định nghĩa, để `cộng` được xử lý
    như toán tử trung tố → `tổng = tổng + 5`.

    Ngoại lệ: nếu cụm là từ khóa mở câu lệnh thực sự (`cho`, `nếu`, `với`...) và
    đang đứng ở đầu câu lệnh thì vẫn giữ nguyên hành vi ghép cụm.
    """
    if matched_len < 2 or replacement is None:
        return matched_len, replacement
    if not scope_mgr.is_defined(tokens[idx].string):
        return matched_len, replacement
    if is_at_statement_start(tokens, idx) and replacement in STATEMENT_KEYWORD_TARGETS:
        return matched_len, replacement
    return 0, None


def _rule_nhap_import_at_statement_start(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    `nhập <module>` ở đầu câu lệnh là `import`, còn `nhập(...)` vẫn là `input`.

    Người viết thường gõ ngắn `nhập toán`, `nhập json`, `nhập ngẫu nhiên` thay cho
    `nhập thư viện toán`. Quy tắc này phân biệt bằng dấu ngoặc: có `(` là gọi hàm
    nhập dữ liệu, không có `(` và đứng đầu câu lệnh là nạp thư viện.
    """
    if replacement not in ("input", "import"):
        return matched_len, replacement
    word = tokens[idx].string.lower()
    if word not in ("nhập", "nhap", "nạp", "nap"):
        return matched_len, replacement
    if not is_at_statement_start(tokens, idx) or is_followed_by_open_paren(tokens, idx):
        return matched_len, replacement
    if matched_len == 1:
        return 1, "import"

    # `nhập dữ liệu json`, `nhập thư viện toán học`: nếu ngay sau từ khóa mở đầu
    # là một cụm tên module thì ưu tiên hiểu là `import`, không phải `input`.
    if keyword_trie is not None:
        for offset in (1, 2):
            if idx + offset >= len(tokens):
                break
            m_len, m_rep = keyword_trie.match_longest_in_tokens(tokens, idx + offset)
            if m_len > 0 and m_rep in STDLIB_MODULE_TARGETS:
                return 1, "import"

    return matched_len, replacement


def _rule_infix_only_verbal_operators(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Quy tắc A6: Các toán tử bằng lời (`cộng`, `trừ`, `nhân`, `chia`, `chia cho`, `mũ`, `lũy thừa`,
    `bằng`, `khác`, `cộng bằng`, `trừ bằng`...) chỉ được dịch ở vị trí trung tố (INFIX ONLY) giữa
    2 toán hạng hợp lệ và khi chưa bị người dùng định nghĩa đè trong scope.
    """
    if matched_len <= 0 or replacement is None:
        return matched_len, replacement

    matched_words_lower = tuple(tokens[idx + k].string.lower() for k in range(matched_len))

    if matched_words_lower in (("lũy", "thừa"), ("luy", "thua")):
        a_len, _ = scope_mgr.resolve_phrase_alias(tokens, idx)
        if a_len == matched_len:
            return 0, None
        if last_token_was_operand and has_valid_right_operand(
            tokens, idx + matched_len, scope_mgr, keyword_trie
        ):
            return matched_len, "**"
        if not last_token_was_operand and is_followed_by_open_paren(tokens, idx + matched_len - 1):
            return matched_len, "pow"
        return 0, None

    is_flagged_infix = (
        keyword_trie.get_flags_for_tokens(tokens, idx, matched_len).infix_only
        if keyword_trie is not None
        else False
    )
    if replacement in INFIX_ONLY_OPERATOR_TARGETS or is_flagged_infix:
        if matched_len == 1 and scope_mgr.is_defined(tokens[idx].string):
            return 0, None
        a_len, _ = scope_mgr.resolve_phrase_alias(tokens, idx)
        if a_len == matched_len:
            return 0, None
        if not (
            last_token_was_operand
            and has_valid_right_operand(tokens, idx + matched_len, scope_mgr, keyword_trie)
        ):
            return 0, None

    return matched_len, replacement


def _rule_defined_variable_vs_infix_operator(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """Ưu tiên biến đã định nghĩa ở vị trí toán hạng; cho phép kiểu chú thích (`: chuỗi`) trong type annotation."""
    if matched_len == 1 and replacement is not None and scope_mgr.is_defined(tokens[idx].string):
        if in_type_annotation and keyword_trie is not None:
            flags = keyword_trie.get_flags_for_tokens(tokens, idx, matched_len)
            if flags.annotation_only:
                return matched_len, replacement
        if not (
            last_token_was_operand
            and replacement in INFIX_OPERATOR_TARGETS
            and replacement not in INFIX_ONLY_OPERATOR_TARGETS
        ):
            return 0, None
    return matched_len, replacement


def _rule_single_word_def_or_class_call(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """Không dịch từ đơn `ham(...)` / `lop(...)` thành `def(...)` / `class(...)` khi gọi hàm."""
    if matched_len == 1 and replacement in ("def", "class"):
        if is_followed_by_open_paren(tokens, idx):
            return 0, None
    return matched_len, replacement


def _rule_neu_khong_else_vs_elif(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """Phân giải `nếu không:` -> `else:` và `nếu không <điều_kiện>:` -> `elif <điều_kiện>:`."""
    if matched_len > 0 and replacement == "elif":
        matched_words = tuple(tokens[idx + k].string.lower() for k in range(matched_len))
        if matched_words in (("nếu", "không"), ("neu", "khong")):
            if is_followed_immediately_by_colon(tokens, idx + matched_len):
                return matched_len, "else"
    return matched_len, replacement


def _rule_bo_qua_continue_vs_pass(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """Phân giải `bỏ qua`: trong vòng lặp của chính scope hiện hành là `continue`, ngoài vòng lặp là `pass`."""
    if matched_len == 2 and replacement == "continue" and not in_loop:
        matched_words = tuple(tokens[idx + k].string.lower() for k in range(2))
        if matched_words in (("bỏ", "qua"), ("bo", "qua")):
            return 2, "pass"
    return matched_len, replacement


_TOKEN_KHÔNG_PHẢI_TOÁN_HẠNG = {
    "if", "elif", "else", "while", "for", "in", "is", "not", "and", "or",
    "return", "yield", "assert", "lambda", "await", "from", "import", "as",
    "del", "raise", "except", "with", "class", "def", "global", "nonlocal",
    "pass", "break", "continue", "try", "finally", "async",
    # Từ khóa tiếng Việt có thể đứng ngay trước một biểu thức.
    "nếu", "neu", "trong", "khi", "trả", "tra", "về", "ve", "nâng", "nang",
    "bảo", "bao", "đảm", "dam", "và", "va", "hoặc", "hoac", "không", "khong",
    "chẳng", "chang", "là", "la", "thì", "thi", "với", "voi",
}


def _bỏ_qua_không_ý_nghĩa(tokens: list[tokenize.TokenInfo], idx: int) -> int:
    """Trả về chỉ số token có nghĩa gần nhất trước `idx` (bỏ NL/COMMENT/INDENT/DEDENT)."""
    idx -= 1
    while idx >= 0 and tokens[idx].type in (
        tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
        tokenize.NEWLINE, tokenize.ENCODING,
    ):
        idx -= 1
    return idx


def _token_là_toán_hạng(tok: tokenize.TokenInfo) -> bool:
    """Đoán token có thể là toán hạng bên trái của toán tử `in` hay không."""
    if tok.type in (tokenize.NUMBER, tokenize.STRING):
        return True
    if tok.type == tokenize.OP and tok.string in (")", "]", "}"):
        return True
    if tok.type == tokenize.NAME:
        return tok.string not in _TOKEN_KHÔNG_PHẢI_TOÁN_HẠNG
    return False


def _bắt_đầu_câu_lệnh(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
    """Kiểm tra `in` có đứng đầu một câu lệnh logic hay không (không vượt qua NEWLINE)."""
    j = idx - 1
    while j >= 0 and tokens[j].type in (
        tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT,
    ):
        if tokens[j].type in (tokenize.INDENT, tokenize.DEDENT):
            return True
        j -= 1
    return j < 0 or tokens[j].type in (tokenize.NEWLINE, tokenize.ENCODING)


def _có_toán_hạng_trước_not(
    tokens: list[tokenize.TokenInfo], not_idx: int
) -> bool:
    """Kiểm tra `not`/`không` có toán hạng phía trước (tức `a not in b`) hay không."""
    trước_not = _bỏ_qua_không_ý_nghĩa(tokens, not_idx)
    return trước_not >= 0 and _token_là_toán_hạng(tokens[trước_not])


def _rule_in_call_vs_membership(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Phân giải token `in`:
    - `in(...)` / `in ra ...` ở đầu câu lệnh  -> `print` (tương thích Kyn cũ).
    - `x in y`, `x in (1, 2)`, `for x in y`, `[... for x in y]`, `not in` -> toán tử `in`.

    Điểm quan trọng: dấu `(` sau `in` KHÔNG đủ để kết luận đây là lời gọi
    `in(...)`; `x in (1, 2)` cũng có dấu `(`. Phải kiểm tra toán hạng bên trái
    trước, kể cả trường hợp `a not in (b, c)`.
    """
    if tokens[idx].string != "in" or (matched_len == 1 and replacement != "print"):
        return matched_len, replacement
    if matched_len not in (0, 1):
        return matched_len, replacement

    prev_idx = _bỏ_qua_không_ý_nghĩa(tokens, idx)
    at_statement_start = _bắt_đầu_câu_lệnh(tokens, idx)
    if prev_idx >= 0:
        prev_tok = tokens[prev_idx]
        if prev_tok.type == tokenize.OP and prev_tok.string in (":", ";", "="):
            at_statement_start = True

    if at_statement_start:
        return 1, "print"

    if prev_idx >= 0:
        prev_tok = tokens[prev_idx]

        # Toán hạng trực tiếp bên trái: `x in (...)`, `(x) in (...)`, `"a" in (...)`.
        if _token_là_toán_hạng(prev_tok):
            return 1, "in"

        # `a not in (b, c)` / `a không in (b, c)`: `not` đứng ngay trước `in`,
        # nhưng phía trước `not` có toán hạng nên đây vẫn là toán tử thành viên.
        if prev_tok.type == tokenize.NAME and prev_tok.string in (
            "not", "không", "khong", "chẳng", "chang",
        ) and _có_toán_hạng_trước_not(tokens, prev_idx):
            return 1, "in"

    if is_followed_by_open_paren(tokens, idx) or at_statement_start:
        return 1, "print"

    return 1, "in"


# Từ khóa tiếng Việt tự nhiên một âm tiết: nhường chỗ cho biến/tham số cùng tên.
SOFT_NATURAL_SINGLE_WORDS: set[str] = {
    "cho", "mỗi", "từng", "với", "như", "thành", "thuộc", "hay", "chẳng",
    "trống", "thoát", "ngắt", "tiếp tục", "thì", "định nghĩa", "khai báo",
}

SOFT_STATEMENT_START_WORDS: set[str] = {
    "cho", "mỗi", "từng", "với", "thoát", "ngắt", "tiếp tục", "định nghĩa", "khai báo",
}


def _rule_raise_verb_vs_exception_phrase(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Tránh nuốt tên ngoại lệ khi động từ `raise` đi kèm từ `lỗi`.

    `nâng lỗi giá trị("x")`: cụm `nâng lỗi` → `raise` sẽ nuốt mất `lỗi`, khiến
    `lỗi giá trị` không còn cơ hội dịch thành `ValueError`. Quy tắc này chỉ tiêu thụ
    động từ (`nâng`) khi cụm bắt đầu từ `lỗi` thực sự dài hơn và là tên ngoại lệ.
    """
    if replacement != "raise" or matched_len < 2 or keyword_trie is None:
        return matched_len, replacement
    last_word = tokens[idx + matched_len - 1].string.lower()
    if last_word not in ("lỗi", "loi"):
        return matched_len, replacement
    m2_len, m2_rep = keyword_trie.match_longest_in_tokens(tokens, idx + matched_len - 1)
    if m2_len > matched_len and m2_rep is not None and m2_rep != "raise":
        return matched_len - 1, "raise"
    return matched_len, replacement


def _rule_soft_natural_keywords(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Bảo vệ các từ khóa tự nhiên ngắn (`cho`, `với`, `như`, `thuộc`, `hay`, `thì`...):
    - Nếu người dùng đã định nghĩa biến/tham số cùng tên thì giữ nguyên định danh.
    - Các từ mở câu lệnh (`với`, `cho`, `mỗi`, `thoát`...) chỉ dịch ở đầu câu lệnh.
    """
    if matched_len != 1 or replacement is None:
        return matched_len, replacement

    word = tokens[idx].string.lower()
    if word not in SOFT_NATURAL_SINGLE_WORDS:
        return matched_len, replacement
    if scope_mgr.is_defined(tokens[idx].string):
        return 0, None
    if word in SOFT_STATEMENT_START_WORDS and not is_at_statement_start(tokens, idx):
        # Trong comprehension `[x cho x trong ds]`, `cho` vẫn phải dịch thành `for`.
        if not (word == "cho" and _is_inside_comprehension(tokens, idx)):
            return 0, None
    return matched_len, replacement


def _is_inside_comprehension(tokens: list[tokenize.TokenInfo], idx: int) -> bool:
    """Kiểm tra `cho` tại `idx` có thực sự nằm trong biểu thức comprehension (`<expr> cho <target> trong/in <iter>`)."""
    # 1. Phía trước `cho` phải có biểu thức/toán hạng (không đứng ngay sau `(`, `[`, `{`, `,`, `:`, `=`).
    prev_idx = _bỏ_qua_không_ý_nghĩa(tokens, idx)
    if prev_idx < 0:
        return False
    prev_tok = tokens[prev_idx]
    if prev_tok.type == tokenize.OP and prev_tok.string in ("(", "[", "{", ",", ":", "="):
        return False

    # 2. Phía sau `cho` phải là biến đích (NAME hoặc `(`), không phải dấu đóng ngoặc, `,`, `:`, `=`.
    nxt = idx + 1
    n_tok = len(tokens)
    while nxt < n_tok and tokens[nxt].type in (tokenize.NL, tokenize.COMMENT):
        nxt += 1
    if nxt >= n_tok:
        return False
    nxt_tok = tokens[nxt]
    if nxt_tok.type in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT):
        return False
    if nxt_tok.type == tokenize.OP and nxt_tok.string in (")", "]", "}", ",", ":", "="):
        return False

    # 3. Kiểm tra cặp ngoặc bao quanh (bỏ qua `{` của f-string).
    fstring_start_type = getattr(tokenize, "FSTRING_START", None)
    depth = 0
    scan = idx - 1
    while scan >= 0:
        tok = tokens[scan]
        if fstring_start_type is not None and tok.type == fstring_start_type and depth <= 0:
            return False
        if tok.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING):
            if depth <= 0:
                return False
        elif tok.type == tokenize.OP:
            if tok.string in (")", "]", "}"):
                depth += 1
            elif tok.string in ("(", "[", "{"):
                if depth == 0:
                    if tok.string == "{" and scan > 0 and tokens[scan - 1].type == tokenize.STRING:
                        return False
                    return True
                depth -= 1
        scan -= 1
    return False


def _rule_thi_as_block_colon(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """
    Hỗ trợ cú pháp tự nhiên `nếu x thì ...`: dịch `thì` thành dấu `:` mở khối.
    Nếu người dùng đã viết `thì:` thì bỏ hẳn token `thì` để tránh `::`.
    """
    if matched_len != 1 or replacement != ":":
        return matched_len, replacement
    if tokens[idx].string.lower() not in ("thì", "thi"):
        return matched_len, replacement
    if scope_mgr.is_defined(tokens[idx].string):
        return 0, None
    next_idx = idx + 1
    while next_idx < len(tokens) and tokens[next_idx].type in (tokenize.NL, tokenize.COMMENT):
        next_idx += 1
    if next_idx < len(tokens):
        nxt = tokens[next_idx]
        if nxt.type == tokenize.OP and nxt.string == ":":
            return 1, ""
        if nxt.type == tokenize.NEWLINE:
            return 1, ":"
    # Không nằm ở cuối dòng mở khối: coi `thì` là định danh thông thường.
    return 0, None


def _rule_decorator_context(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool,
    keyword_trie: PhraseTrie | None,
    in_type_annotation: bool,
) -> tuple[int, str | None]:
    """Trong ngữ cảnh trang trí `@...`, ưu tiên nghĩa `property` cho cụm `thuộc tính`."""
    if matched_len <= 0 or replacement != "dir":
        return matched_len, replacement
    prev = idx - 1
    while prev >= 0 and tokens[prev].type in (tokenize.NL, tokenize.COMMENT):
        prev -= 1
    if prev >= 0 and tokens[prev].type == tokenize.OP and tokens[prev].string == "@":
        return matched_len, "property"
    return matched_len, replacement


CONTEXTUAL_DISAMBIGUATION_RULES: tuple[DisambiguationRule, ...] = (
    DisambiguationRule(
        name="ham_or_dinh_nghia_before_dunder",
        description="Tách 'hàm'/'định nghĩa' ở đầu khai báo hàm/toán tử thành 'def'.",
        resolver=_rule_ham_or_dinh_nghia_before_dunder,
    ),
    DisambiguationRule(
        name="context_flags_enforcement",
        description="Thực thi cờ ngữ cảnh call_only và annotation_only cho từ đơn dễ trùng biến.",
        resolver=_rule_context_flags_enforcement,
    ),
    DisambiguationRule(
        name="defined_prefix_vs_phrase",
        description="Ưu tiên biến đã định nghĩa thay vì ghép cụm nhiều âm tiết (tránh 'tổng cộng' khi 'tổng' là biến).",
        resolver=_rule_defined_prefix_vs_phrase,
    ),
    DisambiguationRule(
        name="nhap_import_at_statement_start",
        description="Phân biệt 'nhập <module>' (import) và 'nhập(...)' (input).",
        resolver=_rule_nhap_import_at_statement_start,
    ),
    DisambiguationRule(
        name="infix_only_verbal_operators",
        description="Chỉ dịch các toán tử bằng lời (cộng, trừ, nhân, chia, mũ, lũy thừa, bằng, khác) khi ở vị trí trung tố.",
        resolver=_rule_infix_only_verbal_operators,
    ),
    DisambiguationRule(
        name="defined_var_vs_infix",
        description="Phân biệt biến cục bộ/toàn cục trùng tên từ khóa đơn với toán tử trung tố.",
        resolver=_rule_defined_variable_vs_infix_operator,
    ),
    DisambiguationRule(
        name="single_word_def_or_class_call",
        description="Bảo vệ lời gọi hàm 'ham(...)' hoặc 'lop(...)' không bị dịch thành 'def(...)'/'class(...)'.",
        resolver=_rule_single_word_def_or_class_call,
    ),
    DisambiguationRule(
        name="neu_khong_else_vs_elif",
        description="Phân biệt 'nếu không:' (else) và 'nếu không <đk>:' (elif).",
        resolver=_rule_neu_khong_else_vs_elif,
    ),
    DisambiguationRule(
        name="bo_qua_continue_vs_pass",
        description="Phân biệt 'bỏ qua' trong vòng lặp (continue) và ngoài vòng lặp (pass).",
        resolver=_rule_bo_qua_continue_vs_pass,
    ),
    DisambiguationRule(
        name="in_call_vs_membership",
        description="Phân biệt lời gọi hàm 'in(...)' (print) và toán tử 'in'.",
        resolver=_rule_in_call_vs_membership,
    ),
    DisambiguationRule(
        name="raise_verb_vs_exception_phrase",
        description="Tách động từ 'nâng/ném/báo' khỏi cụm ngoại lệ bắt đầu bằng 'lỗi'.",
        resolver=_rule_raise_verb_vs_exception_phrase,
    ),
    DisambiguationRule(
        name="soft_natural_keywords",
        description="Bảo vệ biến/tham số trùng từ khóa tự nhiên ngắn (cho, với, như, thuộc, hay...).",
        resolver=_rule_soft_natural_keywords,
    ),
    DisambiguationRule(
        name="thi_as_block_colon",
        description="Dịch 'thì' thành dấu ':' mở khối và tránh sinh ra '::'.",
        resolver=_rule_thi_as_block_colon,
    ),
    DisambiguationRule(
        name="decorator_context",
        description="Ưu tiên 'property' cho 'thuộc tính' khi đứng sau dấu '@'.",
        resolver=_rule_decorator_context,
    ),
)


def apply_contextual_rules(
    tokens: list[tokenize.TokenInfo],
    idx: int,
    matched_len: int,
    replacement: str | None,
    scope_mgr: LexicalScopeManager,
    last_token_was_operand: bool,
    in_loop: bool = True,
    keyword_trie: PhraseTrie | None = None,
    in_type_annotation: bool = False,
) -> tuple[int, str | None]:
    """Áp dụng tuần tự bảng quy tắc ngữ cảnh cho kết quả tra cứu Trie tại `idx`."""
    curr_len, curr_rep = matched_len, replacement
    for rule in CONTEXTUAL_DISAMBIGUATION_RULES:
        curr_len, curr_rep = rule.resolver(
            tokens,
            idx,
            curr_len,
            curr_rep,
            scope_mgr,
            last_token_was_operand,
            in_loop,
            keyword_trie,
            in_type_annotation,
        )
    return curr_len, curr_rep


def resolve_dunder_after_def(
    keyword_trie: PhraseTrie,
    tokens: list[tokenize.TokenInfo],
    idx: int,
) -> tuple[int, str | None]:
    """
    Nhận diện cụm từ khớp dunder (`__init__`, `__len__`, `__add__`...) ngay sau `def`.
    Hỗ trợ cả dạng đầy đủ (`hàm độ dài`, `phép cộng`, `toán tử cộng`) lẫn dạng rút gọn chữ `hàm`.
    """
    matched_len, dunder_rep = keyword_trie.match_longest_in_tokens(tokens, idx)
    if matched_len > 0 and dunder_rep is not None and dunder_rep.startswith("__"):
        return matched_len, dunder_rep

    h_node = keyword_trie.root.children.get("hàm")
    if h_node is None:
        return 0, None

    n = len(tokens)
    line_no = tokens[idx].start[0]
    prev_col = tokens[idx].start[1] - 1
    curr = idx
    depth = 0
    best_len = 0
    best_target: str | None = None

    while curr < n:
        tok = tokens[curr]
        if tok.type != tokenize.NAME or tok.start[0] != line_no or tok.start[1] <= prev_col:
            break
        next_node = h_node.children.get(tok.string)
        if next_node is None:
            break
        h_node = next_node
        depth += 1
        prev_col = tok.end[1]
        if h_node.target_python is not None and h_node.target_python.startswith("__"):
            best_len = depth
            best_target = h_node.target_python
        curr += 1

    return best_len, best_target


def resolve_function_or_method_after_def(
    keyword_trie: PhraseTrie,
    tokens: list[tokenize.TokenInfo],
    idx: int,
    in_class_body: bool,
    dot_called_methods: set[tuple[str, ...]],
) -> tuple[int, str | None, tuple[str, ...] | None, str, str | None]:
    """
    Phân giải tên hàm/phương thức ngay sau `def` theo quy tắc A1:
    Trả về `(step_len, replacement_str_or_None, phrase_alias_words_or_None, bound_identifier_name, warning_or_None)`.
    """
    n = len(tokens)
    line_no = tokens[idx].start[0]
    prev_col = tokens[idx].start[1] - 1
    curr = idx
    raw_words: list[str] = []
    while curr < n:
        t_c = tokens[curr]
        if t_c.type == tokenize.NAME and t_c.start[0] == line_no and t_c.start[1] > prev_col:
            raw_words.append(t_c.string)
            prev_col = t_c.end[1]
            curr += 1
        else:
            break

    if not raw_words:
        tok_str = tokens[idx].string
        return 1, None, None, tok_str, None

    words_tuple = tuple(raw_words)
    lower_tuple = tuple(w.lower() for w in raw_words)

    m_len, dunder_rep = resolve_dunder_after_def(keyword_trie, tokens, idx)

    is_explicit_op = (
        lower_tuple[0] in ("phép", "phep")
        or lower_tuple[:2] in (("toán", "tử"), ("toan", "tu"))
        or lower_tuple[:2] in (("hàm", "phép"), ("ham", "phep"))
        or lower_tuple[:3] in (("hàm", "toán", "tử"), ("ham", "toan", "tu"))
    )

    base_words = words_tuple[1:] if lower_tuple[0] in ("hàm", "ham") and len(words_tuple) > 1 else words_tuple
    base_lower = tuple(w.lower() for w in base_words)

    # 1. Ngoài class: chỉ đổi dunder nếu viết tường minh 'phép ...' / 'toán tử ...'
    if not in_class_body:
        if is_explicit_op and m_len > 0 and dunder_rep is not None:
            return m_len, dunder_rep, None, dunder_rep, None
        if len(base_words) == 1:
            ident = base_words[0]
            rep = ident if len(words_tuple) > 1 else None
            return len(words_tuple), rep, (ident,), ident, None
        joined = "_".join(base_words)
        return len(words_tuple), joined, base_words, joined, None

    # 2. Trong class: nếu có lời gọi thuộc tính `.tên(` trong cùng tệp và không phải cú pháp tường minh
    if not is_explicit_op and dunder_rep not in UNAMBIGUOUS_DUNDER_TARGETS:
        if base_words in dot_called_methods or base_lower in dot_called_methods:
            if len(base_words) == 1:
                ident = base_words[0]
                rep = ident if len(words_tuple) > 1 else None
                return len(words_tuple), rep, None, ident, None
            joined = "_".join(base_words)
            return len(words_tuple), joined, None, joined, None

    # 3. Trong class và được chuyển thành dunder
    if m_len > 0 and dunder_rep is not None and dunder_rep.startswith("__"):
        warn_msg: str | None = None
        if not is_explicit_op and dunder_rep not in UNAMBIGUOUS_DUNDER_TARGETS:
            phrase_disp = " ".join(raw_words[:m_len])
            warn_msg = (
                f"Dòng {line_no}: Cảnh báo chuyển đổi dunder có khả năng mơ hồ: phương thức"
                f" '{phrase_disp}' trong lớp được đổi thành '{dunder_rep}'."
                f" Hãy dùng 'phép { ' '.join(base_words) }' hoặc 'toán tử { ' '.join(base_words) }' nếu muốn tường minh."
            )
        return m_len, dunder_rep, None, dunder_rep, warn_msg

    if len(base_words) > 1:
        joined = "_".join(base_words)
        return len(words_tuple), joined, None, joined, None

    ident = tokens[idx].string
    return 1, None, None, ident, None


def resolve_from_import_target(
    keyword_trie: PhraseTrie,
    dot_method_trie: PhraseTrie,
    tokens: list[tokenize.TokenInfo],
    idx: int,
) -> tuple[int, str | None, tuple[str, ...] | None]:
    """
    Phân giải tên hàm/lớp tiếng Việt được nạp sau `from <module> import <target>`:
    Trả về `(matched_len, target_python_name, original_vietnamese_words_tuple)`.
    """
    d_len, d_rep = dot_method_trie.match_longest_in_tokens(tokens, idx)
    k_len, k_rep = keyword_trie.match_longest_in_tokens(tokens, idx)

    # Ưu tiên bí danh lớp chuẩn (kể cả dạng CamelCase một token như `BộĐếm`).
    raw_words, _ = _scan_same_line_names(tokens, idx)
    for take in range(len(raw_words), 0, -1):
        words_exact = tuple(raw_words[:take])
        words_lower = tuple(w.lower() for w in words_exact)
        if words_lower in STDLIB_FROM_IMPORT_CLASS_ALIASES:
            return take, STDLIB_FROM_IMPORT_CLASS_ALIASES[words_lower], words_exact

    if k_len >= 2:
        words_exact = tuple(tokens[idx + j].string for j in range(k_len))
        words_lower = tuple(w.lower() for w in words_exact)
        if words_lower in STDLIB_FROM_IMPORT_CLASS_ALIASES:
            return k_len, STDLIB_FROM_IMPORT_CLASS_ALIASES[words_lower], words_exact

    # Chọn khớp DÀI NHẤT giữa từ điển hàm/lớp (keyword) và từ điển thuộc tính (dot).
    # Ví dụ `từ ngày giờ nhập ngày giờ`: dot khớp `ngày` (1 từ) → date, nhưng keyword
    # khớp `ngày giờ` (2 từ) → datetime; phải chọn datetime để không sinh ra `date time`.
    best_len = 0
    best_rep: str | None = None
    best_words: tuple[str, ...] | None = None

    k_ok = (
        k_len > 0
        and k_rep is not None
        and k_rep.isidentifier()
        and k_rep not in STATEMENT_OR_INFIX_KEYWORDS
    )
    if k_ok:
        best_len = k_len
        best_rep = k_rep
        best_words = tuple(tokens[idx + j].string for j in range(k_len))

    if d_len > 0 and d_rep is not None and d_len >= best_len:
        best_len = d_len
        best_rep = d_rep
        best_words = tuple(tokens[idx + j].string for j in range(d_len))

    return best_len, best_rep, best_words
