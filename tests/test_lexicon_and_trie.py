"""
Kiểm thử từ điển `lexicon.py` và cấu trúc cây tiền tố `PhraseTrie` (`tests/test_lexicon_and_trie.py`).
"""

import io
import tokenize

from kyn.lexicon import (
    BASE_PHRASE_FLAGS,
    BASE_VIETNAMESE_DICTIONARY,
    DOT_METHOD_DICTIONARY,
    DOT_PHRASE_FLAGS,
    PROTECTED_SINGLE_IDENTIFIERS,
    audit_lexicon,
    load_lexicon_file,
    strip_vietnamese_accents,
)
from kyn.trie import DEFAULT_KEYWORD_TRIE, build_phrase_trie


def test_lexicon_audit_no_conflicts_or_protected_collisions() -> None:
    report = audit_lexicon(
        BASE_VIETNAMESE_DICTIONARY,
        DOT_METHOD_DICTIONARY,
        PROTECTED_SINGLE_IDENTIFIERS,
        base_flags=BASE_PHRASE_FLAGS,
        dot_flags=DOT_PHRASE_FLAGS,
    )
    assert report.is_valid
    assert not report.empty_entries
    assert not report.normalized_conflicts
    assert not report.unaccented_conflicts
    assert not report.protected_collisions


def test_strip_vietnamese_accents_handles_d_stroke_and_tones() -> None:
    assert strip_vietnamese_accents("Định nghĩa hàm đếm độ dài") == "Dinh nghia ham dem do dai"
    assert strip_vietnamese_accents("Bắt lỗi Chia Cho Không") == "Bat loi Chia Cho Khong"


def test_load_lexicon_toml_and_json_formats() -> None:
    json_data = load_lexicon_file()
    assert "BASE_VIETNAMESE_DICTIONARY" in json_data
    import pathlib
    import sys
    if sys.version_info >= (3, 11):
        toml_path = pathlib.Path(__file__).resolve().parent.parent / "kyn" / "lexicon_data.toml"
        toml_data = load_lexicon_file(toml_path)
        assert toml_data["BASE_VIETNAMESE_DICTIONARY"]["in ra màn hình"] == "print"


def test_trie_greedy_longest_match_on_overlapping_prefixes() -> None:
    code = "nếu không phải là x:\n"
    tokens = list(tokenize.tokenize(io.BytesIO(code.encode("utf-8")).readline))
    name_idx = next(i for i, t in enumerate(tokens) if t.type == tokenize.NAME)
    m_len, m_rep = DEFAULT_KEYWORD_TRIE.match_longest_in_tokens(tokens, name_idx)
    assert (m_len, m_rep) == (4, "if not")


def test_trie_does_not_overwrite_protected_python_identifiers() -> None:
    custom = {"x": "bad_x", "in": "bad_in", "in ra màn hình": "print"}
    trie = build_phrase_trie(custom)
    assert ("x",) not in trie.flat_map
    assert ("in", "ra", "màn", "hình") in trie.flat_map
