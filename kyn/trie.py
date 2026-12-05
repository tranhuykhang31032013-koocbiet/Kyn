"""
Cấu trúc dữ liệu Cây tiền tố (`PhraseTrie`) phục vụ thuật toán Greedy Longest-Match O(K)
kèm theo cờ ngữ cảnh (`ContextFlags`) và chống va chạm biến thể không dấu.
"""

import tokenize
import unicodedata

from .lexicon import (
    BASE_PHRASE_FLAGS,
    BASE_VIETNAMESE_DICTIONARY,
    DEFAULT_CONTEXT_FLAGS,
    DOT_DEFAULT_CONTEXT_FLAGS,
    DOT_METHOD_DICTIONARY,
    DOT_PHRASE_FLAGS,
    PROTECTED_SINGLE_IDENTIFIERS,
    SAFE_UNACCENTED_SINGLE_WORDS,
    ContextFlags,
    strip_vietnamese_accents,
)


def _nfc(text: str) -> str:
    """Chuẩn hóa NFC (bỏ qua nhanh cho ASCII) để NFD/NFC đều khớp từ điển."""
    return text if text.isascii() else unicodedata.normalize("NFC", text)


class PhraseTrieNode:
    """Nút trong cây tiền tố (Trie) lưu trữ các âm tiết tiếng Việt và cờ ngữ cảnh."""

    __slots__ = ("children", "target_python", "context_flags")

    def __init__(self) -> None:
        self.children: dict[str, PhraseTrieNode] = {}
        self.target_python: str | None = None
        self.context_flags: ContextFlags = DEFAULT_CONTEXT_FLAGS


class PhraseTrie:
    """
    Cây tiền tố (Prefix Tree) cho phép tìm kiếm cụm từ khóa dài nhất (Greedy Longest-Match)
    chỉ trong một lần duyệt tuần tự từ token bắt đầu với độ phức tạp O(K).
    """

    def __init__(self) -> None:
        self.root = PhraseTrieNode()
        self.total_phrases = 0
        self.max_depth = 1
        self.flat_map: dict[tuple[str, ...], str] = {}
        self.flags_map: dict[tuple[str, ...], ContextFlags] = {}
        self.skipped_unaccented_collisions: set[tuple[str, ...]] = set()

    def insert(
        self,
        words: tuple[str, ...],
        target: str,
        overwrite: bool = True,
        flags: ContextFlags | None = None,
    ) -> None:
        if not words:
            return
        if not overwrite and words in self.flat_map:
            return

        effective_flags = flags if flags is not None else DEFAULT_CONTEXT_FLAGS
        node = self.root
        for word in words:
            if word not in node.children:
                node.children[word] = PhraseTrieNode()
            node = node.children[word]

        if node.target_python is None:
            self.total_phrases += 1
        node.target_python = target
        node.context_flags = effective_flags
        self.flat_map[words] = target
        self.flags_map[words] = effective_flags
        self.max_depth = max(self.max_depth, len(words))

    def get_flags_for_tokens(
        self, tokens: list[tokenize.TokenInfo], start_idx: int, matched_len: int
    ) -> ContextFlags:
        """Lấy `ContextFlags` của cụm `matched_len` token bắt đầu tại `start_idx`."""
        if matched_len <= 0 or start_idx + matched_len > len(tokens):
            return DEFAULT_CONTEXT_FLAGS
        exact_words = tuple(_nfc(tokens[start_idx + k].string) for k in range(matched_len))
        if exact_words in self.flags_map:
            return self.flags_map[exact_words]
        lower_words = tuple(w.lower() for w in exact_words)
        return self.flags_map.get(lower_words, DEFAULT_CONTEXT_FLAGS)

    def match_longest_in_tokens(
        self,
        tokens: list[tokenize.TokenInfo],
        start_idx: int,
    ) -> tuple[int, str | None]:
        """
        Duyệt cây Trie từ `start_idx` trên các token `NAME` (và `NUMBER` nối tiếp) nằm liên tiếp trên cùng một dòng.
        Trả về `(số_từ_khớp_dài_nhất, chuỗi_python_đích)`. Nếu không khớp trả về `(0, None)`.
        """
        n = len(tokens)
        if start_idx >= n:
            return 0, None

        first_tok = tokens[start_idx]
        if first_tok.type != tokenize.NAME:
            return 0, None

        node = self.root.children.get(_nfc(first_tok.string))
        if node is None:
            return 0, None

        best_len = 1 if node.target_python is not None else 0
        best_target = node.target_python

        line_no = first_tok.start[0]
        prev_end_col = first_tok.end[1]

        curr_idx = start_idx + 1
        curr_len = 1

        while curr_idx < n:
            curr_tok = tokens[curr_idx]
            if (
                curr_tok.type not in (tokenize.NAME, tokenize.NUMBER)
                or curr_tok.start[0] != line_no
                or curr_tok.end[0] != line_no
                or curr_tok.start[1] <= prev_end_col
            ):
                break

            next_node = node.children.get(_nfc(curr_tok.string))
            if next_node is None:
                break

            node = next_node
            curr_len += 1
            prev_end_col = curr_tok.end[1]

            if node.target_python is not None:
                best_len = curr_len
                best_target = node.target_python

            curr_idx += 1

        return best_len, best_target


def build_phrase_trie(
    raw_dict: dict[str, str],
    allow_all_single_unaccented: bool = False,
    phrase_flags: dict[str, ContextFlags] | None = None,
    default_flags: ContextFlags = DEFAULT_CONTEXT_FLAGS,
) -> PhraseTrie:
    """
    Xây dựng cây `PhraseTrie` với các biến thể chữ hoa/thường và có dấu/không dấu.
    Nếu có hai cụm từ có dấu khác đích Python nhưng trùng nhau sau khi bỏ dấu,
    biến thể không dấu nhập nhằng sẽ tự động bị loại bỏ thay vì ghi đè ngầm.
    """
    trie = PhraseTrie()
    flags_lookup = phrase_flags or {}
    protected = PROTECTED_SINGLE_IDENTIFIERS
    safe_single = SAFE_UNACCENTED_SINGLE_WORDS
    root = trie.root
    flat_map = trie.flat_map
    flags_map = trie.flags_map
    max_depth = 1
    total_phrases = 0

    def _fast_insert(words: tuple[str, ...], target: str, overwrite: bool, cflags: ContextFlags) -> None:
        nonlocal max_depth, total_phrases
        if not overwrite and words in flat_map:
            return
        node = root
        for w in words:
            nxt = node.children.get(w)
            if nxt is None:
                nxt = PhraseTrieNode()
                node.children[w] = nxt
            node = nxt
        if node.target_python is None:
            total_phrases += 1
        node.target_python = target
        node.context_flags = cflags
        flat_map[words] = target
        flags_map[words] = cflags
        if len(words) > max_depth:
            max_depth = len(words)

    prepared: list[tuple[str, str, ContextFlags, str]] = []
    for raw_phrase, target in raw_dict.items():
        parts = raw_phrase.split()
        if not parts:
            continue
        clean_phrase = " ".join(parts)
        cflags = flags_lookup.get(clean_phrase, default_flags)
        unaccented = strip_vietnamese_accents(clean_phrase)
        prepared.append((clean_phrase, target, cflags, unaccented))

        w_orig = tuple(parts)
        w_low = tuple(p.lower() for p in parts)
        w_cap = (parts[0].capitalize(), *(p.lower() for p in parts[1:]))
        variants = {w_orig, w_low, w_cap}
        if len(parts) > 1:
            variants.add(tuple(p.capitalize() for p in parts))

        for words in variants:
            if len(words) == 1 and words[0] in protected:
                continue
            _fast_insert(words, target, True, cflags)

    unaccented_targets: dict[tuple[str, ...], set[str]] = {}
    for _clean, target, _flags, unaccented in prepared:
        if not unaccented:
            continue
        u_words = tuple(unaccented.lower().split())
        tset = unaccented_targets.get(u_words)
        if tset is None:
            unaccented_targets[u_words] = {target}
        else:
            tset.add(target)

    ambiguous_unaccented: set[tuple[str, ...]] = {
        uw for uw, tset in unaccented_targets.items() if len(tset) > 1
    }
    trie.skipped_unaccented_collisions.update(ambiguous_unaccented)

    for _clean, target, cflags, unaccented in prepared:
        if not unaccented:
            continue

        u_parts = unaccented.split()
        lower_tuple = tuple(w.lower() for w in u_parts)
        if lower_tuple in ambiguous_unaccented:
            continue

        if len(u_parts) == 1:
            if not allow_all_single_unaccented and u_parts[0] not in safe_single:
                continue
            u_variants = {tuple(u_parts), lower_tuple}
        else:
            u_cap = (u_parts[0].capitalize(), *(w.lower() for w in u_parts[1:]))
            u_title = tuple(w.capitalize() for w in u_parts)
            u_variants = {tuple(u_parts), lower_tuple, u_cap, u_title}

        for words in u_variants:
            if len(words) == 1 and words[0] in protected:
                continue
            _fast_insert(words, target, False, cflags)

    trie.total_phrases = total_phrases
    trie.max_depth = max_depth
    return trie


DEFAULT_KEYWORD_TRIE = build_phrase_trie(
    BASE_VIETNAMESE_DICTIONARY,
    allow_all_single_unaccented=False,
    phrase_flags=BASE_PHRASE_FLAGS,
    default_flags=DEFAULT_CONTEXT_FLAGS,
)
DEFAULT_DOT_METHOD_TRIE = build_phrase_trie(
    DOT_METHOD_DICTIONARY,
    allow_all_single_unaccented=False,
    phrase_flags=DOT_PHRASE_FLAGS,
    default_flags=DOT_DEFAULT_CONTEXT_FLAGS,
)

GLOBAL_KEYWORD_TRIE = DEFAULT_KEYWORD_TRIE
GLOBAL_DOT_METHOD_TRIE = DEFAULT_DOT_METHOD_TRIE
