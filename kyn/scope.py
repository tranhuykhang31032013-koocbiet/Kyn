"""
Quản lý phạm vi từ vựng phân cấp (`LexicalScopeManager`) theo chuẩn LEGB của Python (`kyn/scope.py`).

Cải tiến trong v5.2.0:
- A1 & A5: Hỗ trợ `phrase_aliases` lưu các cụm tên hàm/lớp đa âm tiết hoặc tên tiếng Việt được nạp
  từ `from <module> import <tên tiếng Việt>` theo đúng phạm vi; tự động hủy bí danh khi người dùng
  gán đè biến cùng tên trong phạm vi hiện hành.
- A4: Quản lý ngăn xếp vòng lặp (`loop_indent_stack`) độc lập trên từng `ScopeFrame`. Khi bước vào
  `def`, `async def` hoặc `class`, trạng thái vòng lặp không bị kế thừa từ phạm vi bao ngoài.
"""

import tokenize
from dataclasses import dataclass, field


@dataclass
class ScopeFrame:
    """Một khung phạm vi từ vựng (`module`, `class`, `function`, hoặc `block`)."""

    kind: str
    indent_depth: int
    identifiers: set[str] = field(default_factory=set)
    global_vars: set[str] = field(default_factory=set)
    nonlocal_vars: set[str] = field(default_factory=set)
    phrase_aliases: dict[tuple[str, ...], str] = field(default_factory=dict)
    loop_indent_stack: list[int] = field(default_factory=list)


class LexicalScopeManager:
    """Bộ quản lý ngăn xếp phạm vi từ vựng phục vụ phân giải định danh và vòng lặp."""

    def __init__(self, initial_module_vars: set[str] | None = None) -> None:
        root_ids = set(initial_module_vars) if initial_module_vars else set()
        self._stack: list[ScopeFrame] = [
            ScopeFrame(kind="module", indent_depth=0, identifiers=root_ids)
        ]

    @property
    def current_frame(self) -> ScopeFrame:
        return self._stack[-1]

    def push_scope(self, kind: str, indent_depth: int) -> None:
        """Đẩy một khung phạm vi mới (`function`, `class`, `block`) vào ngăn xếp."""
        self._stack.append(ScopeFrame(kind=kind, indent_depth=indent_depth))

    def pop_exited_block_scopes(self, current_indent_depth: int) -> None:
        """
        Thu hồi các khung phạm vi và các vòng lặp có độ thụt lề lớn hơn `current_indent_depth`
        khi gặp token `DEDENT`.
        """
        while len(self._stack) > 1 and self._stack[-1].indent_depth > current_indent_depth:
            self._stack.pop()

        top_loops = self._stack[-1].loop_indent_stack
        while top_loops and top_loops[-1] >= current_indent_depth:
            top_loops.pop()

    # Bí danh tương thích ngược với tên hàm cũ trước v5.1.0
    pop_Exited_block_scopes = pop_exited_block_scopes

    def push_loop(self, indent_depth: int) -> None:
        """Ghi nhận một vòng lặp (`for` / `while`) tại mức thụt lề `indent_depth` trong scope hiện tại."""
        self._stack[-1].loop_indent_stack.append(indent_depth)

    def in_current_scope_loop(self) -> bool:
        """
        Kiểm tra xem vị trí hiện tại có đang nằm trong vòng lặp của CHÍNH scope hiện hành hay không.
        Không kế thừa vòng lặp qua ranh giới `def`, `async def`, `class`.
        """
        return bool(self._stack[-1].loop_indent_stack)

    def is_inside_class_body(self) -> bool:
        """Kiểm tra xem khung phạm vi trực tiếp hiện tại có phải là thân `class` hay không."""
        return self._stack[-1].kind == "class"

    def declare_global(self, name: str) -> None:
        """Ghi nhận khai báo `global <name>` trong phạm vi hiện tại và thêm vào module scope."""
        self._stack[-1].global_vars.add(name)
        self._stack[0].identifiers.add(name)

    def declare_nonlocal(self, name: str) -> None:
        """Ghi nhận khai báo `nonlocal <name>` trong phạm vi hiện tại."""
        self._stack[-1].nonlocal_vars.add(name)
        self._stack[-1].identifiers.add(name)

    def add_identifier(self, name: str) -> None:
        """
        Thêm định danh biến/hàm/tham số vào phạm vi hiện tại.
        Nếu biến mới trùng với một `phrase_alias` đơn âm tiết hoặc tiền tố trong cùng scope,
        loại bỏ `phrase_alias` đó để biến mới được ưu tiên (shadowing).
        """
        if not name:
            return
        frame = self._stack[-1]
        if name in frame.global_vars:
            self._stack[0].identifiers.add(name)
        else:
            frame.identifiers.add(name)

        lower_name = name.lower()
        to_remove = [
            k
            for k in frame.phrase_aliases
            if (len(k) == 1 and k[0].lower() == lower_name)
            or ("_".join(k) == name)
            or ("_".join(k).lower() == lower_name)
        ]
        for k in to_remove:
            frame.phrase_aliases.pop(k, None)

    def add_phrase_alias(self, words: tuple[str, ...], target_ident: str) -> None:
        """Đăng ký bí danh cụm từ `words -> target_ident` vào phạm vi hiện tại."""
        if not words or not target_ident:
            return
        frame = self._stack[-1]
        frame.phrase_aliases[words] = target_ident
        lower_words = tuple(w.lower() for w in words)
        frame.phrase_aliases[lower_words] = target_ident

    def _iter_visible_frames(self) -> list[ScopeFrame]:
        """Duyệt các khung phạm vi nhìn thấy được theo quy tắc LEGB (bỏ qua thân `class` trung gian)."""
        visible: list[ScopeFrame] = []
        n = len(self._stack)
        for i in range(n - 1, -1, -1):
            frame = self._stack[i]
            if i == n - 1 or frame.kind != "class":
                visible.append(frame)
        return visible

    def is_defined(self, name: str) -> bool:
        """Kiểm tra định danh `name` đã được định nghĩa trong các phạm vi nhìn thấy được hay chưa."""
        for frame in self._iter_visible_frames():
            if name in frame.identifiers or name in frame.nonlocal_vars or name in frame.global_vars:
                return True
        return False

    def resolve_phrase_alias(
        self, tokens: list[tokenize.TokenInfo], start_idx: int
    ) -> tuple[int, str | None]:
        """
        Tra cứu cụm từ `NAME` liên tiếp trên cùng một dòng bắt đầu từ `start_idx`
        trong `phrase_aliases` của các phạm vi nhìn thấy được (ưu tiên cụm dài nhất và scope gần nhất).
        """
        n = len(tokens)
        if start_idx >= n or tokens[start_idx].type != tokenize.NAME:
            return 0, None

        line_no = tokens[start_idx].start[0]
        prev_col = tokens[start_idx].start[1] - 1
        curr = start_idx
        words: list[str] = []
        while curr < n:
            tok = tokens[curr]
            if tok.type == tokenize.NAME and tok.start[0] == line_no and tok.start[1] > prev_col:
                words.append(tok.string)
                prev_col = tok.end[1]
                curr += 1
            else:
                break

        if not words:
            return 0, None

        visible_frames = self._iter_visible_frames()
        for length in range(len(words), 0, -1):
            cand_exact = tuple(words[:length])
            cand_lower = tuple(w.lower() for w in cand_exact)
            if length == 1 and self._stack[-1].identifiers and cand_exact[0] in self._stack[-1].identifiers:
                if cand_exact not in self._stack[-1].phrase_aliases:
                    continue
            for frame in visible_frames:
                if cand_exact in frame.phrase_aliases:
                    return length, frame.phrase_aliases[cand_exact]
                if cand_lower in frame.phrase_aliases:
                    return length, frame.phrase_aliases[cand_lower]

        return 0, None

    def snapshot_active_identifiers(self) -> set[str]:
        """Trả về tập hợp tất cả các định danh đang hoạt động (phục vụ nội suy f-string)."""
        active: set[str] = set()
        for frame in self._iter_visible_frames():
            active.update(frame.identifiers)
            active.update(frame.global_vars)
            active.update(frame.nonlocal_vars)
            for alias_words, target in frame.phrase_aliases.items():
                active.add(target)
                if len(alias_words) == 1:
                    active.add(alias_words[0])
        return active
