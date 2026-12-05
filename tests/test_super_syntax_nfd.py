# -*- coding: utf-8 -*-
"""Kiểm thử hồi quy NFD tiếng Việt trong kyn.super_syntax."""

import unicodedata

from kyn.super_syntax import preprocess_super_syntax


def test_extract_left_operand_nfd_unicode():
    nfd_opt = unicodedata.normalize("NFD", "tên?.tuổi")
    out_opt = preprocess_super_syntax(nfd_opt)
    assert "_kyn_opt_eval(" in out_opt
    assert "tuổi" in unicodedata.normalize("NFC", out_opt)

    nfd_pipe = unicodedata.normalize("NFD", "dữ_liệu |> xử_lý(_)")
    out_pipe = preprocess_super_syntax(nfd_pipe)
    assert "xử_lý(" in unicodedata.normalize("NFC", out_pipe)
