# -*- coding: utf-8 -*-
"""Stress/fuzz + edge-case cho transpiler (Phase 3).

Chạy được không cần `hypothesis`: fuzz dùng `random.Random` seed cố định
nên tái lập hoàn toàn. Mục tiêu:
- Unicode NFC vs NFD (tiếng Việt gõ bằng bộ gõ khác nhau) cho cùng ngữ nghĩa.
- f-string lồng nhau (PEP 701, Python 3.12+), match/case, async/await,
  comprehension phức tạp, chuỗi raw/multiline.
- Transpiler không crash (không ném lỗi nội bộ) với input ngẫu nhiên,
  và mọi output của chương trình hợp lệ đều biên dịch được.
"""

from __future__ import annotations

import io
import random
import sys
import unicodedata

import pytest

from kyn.cli import execute_kyn_source
from kyn.transpiler import KynTranspiler


def _run(src: str, filename: str = "<stress>") -> tuple[bool, str]:
    old_stdout = sys.stdout
    captured = io.StringIO()
    sys.stdout = captured
    try:
        ok = execute_kyn_source(src, filename=filename, use_cache=False, show_warnings=False)
    finally:
        sys.stdout = old_stdout
    return ok, captured.getvalue()


def test_nfd_keywords_transpile_and_execute_like_nfc():
    src_nfc = "hàm cộng(a, b):\n    trả_về a + b\nin_ra(cộng(2, 3))\n"
    src_nfd = unicodedata.normalize("NFD", src_nfc)
    assert not unicodedata.is_normalized("NFC", src_nfd)
    tr = KynTranspiler()
    out_nfc = tr.transpile(src_nfc)
    out_nfd = tr.transpile(src_nfd)
    compile(out_nfc, "<nfc>", "exec")
    compile(out_nfd, "<nfd>", "exec")
    ok_nfc, out1 = _run(src_nfc)
    ok_nfd, out2 = _run(src_nfd)
    assert ok_nfc and ok_nfd
    assert out1 == out2 == "5\n"


def test_mixed_nfc_definition_nfd_use_same_variable():
    src = "biến = 5\n" + unicodedata.normalize("NFD", "in_ra(biến + 1)\n")
    ok, out = _run(src)
    assert ok
    assert out == "6\n"


def test_nfd_string_literal_content_preserved():
    literal_nfd = unicodedata.normalize("NFD", "tiếng Việt")
    src = f"s = '{literal_nfd}'\nin_ra(s)\n"
    out_py = KynTranspiler().transpile(src)
    # Nội dung chuỗi phải giữ nguyên codepoint NFD (không bị NFC hóa).
    assert literal_nfd in out_py
    ok, out = _run(src)
    assert ok and out == literal_nfd + "\n"


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 701 cần Python 3.12+")
def test_nested_fstring_pep701():
    src = "x = 3\ns = f\"{f'{x}':>{2}}\"\nin_ra(s)\n"
    out_py = KynTranspiler().transpile(src)
    compile(out_py, "<fstr>", "exec")
    ok, out = _run(src)
    assert ok and out == " 3\n"
    # f-string có expression chứa dấu nháy cùng loại (PEP 701)
    src2 = 'x = "a"\ns = f"{f"{x}"}"\nin_ra(s)\n'
    compile(KynTranspiler().transpile(src2), "<fstr2>", "exec")
    ok2, out2 = _run(src2)
    assert ok2 and out2 == "a\n"


def test_match_case_async_comprehension_raw_multiline():
    src = (
        "x = 2\n"
        "khớp x:\n"
        "    case 1:\n"
        "        in_ra('một')\n"
        "    case 2:\n"
        "        in_ra('hai')\n"
        "    case _:\n"
        "        in_ra('khác')\n"
        "xs = [i * i cho i trong range(5) nếu i % 2 == 0]\n"
        "in_ra(xs)\n"
        "s = r'C:\\temp\\n' + 'x'\n"
        "in_ra(s)\n"
        "t = '''dòng1\ndòng2'''\n"
        "in_ra(t)\n"
        "async hàm lấy():\n"
        "    trả về 42\n"
        "in_ra('ok')\n"
    )
    out_py = KynTranspiler().transpile(src)
    compile(out_py, "<mix>", "exec")
    # async def có mặt sau dịch
    assert "async def" in out_py
    ok, out = _run(src)
    assert ok
    assert "hai" in out and "[0, 4, 16]" in out and "dòng1" in out and "ok" in out


def test_async_await_execution():
    src = (
        "import asyncio\n"
        "async hàm lấy():\n"
        "    trả về 42\n"
        "in_ra(asyncio.run(lấy()))\n"
    )
    ok, out = _run(src)
    assert ok and out == "42\n"


def test_fuzz_random_input_never_crashes_transpiler():
    rng = random.Random(20240924)
    alphabet = (
        list("abcxyz0123 +-=*()[]{}:.,'\"#\n")
        + ["hàm ", "trả_về ", "in_ra(", "nếu ", "cho ", "trong ", "biến", "tiếng", "Việt", "𝄞", "😀", "ế", "́", "̂"]
    )
    tr = KynTranspiler()
    for _ in range(1500):
        n = rng.randint(0, 60)
        src = "".join(rng.choice(alphabet) for _ in range(n))
        out = tr.transpile(src)
        assert isinstance(out, str)


def test_fuzz_generated_valid_programs_execute_correctly():
    rng = random.Random(7)
    tr = KynTranspiler()
    for _ in range(200):
        a, b = rng.randint(-50, 50), rng.randint(-50, 50)
        op, expected = rng.choice([("+", a + b), ("-", a - b), ("*", a * b)])
        src = f"x = {a}\ny = {b}\nin_ra(x {op} y)\n"
        out_py = tr.transpile(src)
        compile(out_py, "<gen>", "exec")
        ok, out = _run(src)
        assert ok
        assert out == f"{expected}\n"


def test_fuzz_truncations_do_not_crash():
    base = (
        "hàm cộng(a, b):\n    trả_về a + b\n"
        "cho i trong range(3):\n    in_ra(cộng(i, 1))\n"
        "s = f\"kết quả {cộng(1, 2)}\"\nin_ra(s)\n"
    )
    tr = KynTranspiler()
    for cut in range(0, len(base), 7):
        out = tr.transpile(base[:cut])
        assert isinstance(out, str)
