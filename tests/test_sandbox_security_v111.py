# -*- coding: utf-8 -*-
"""Kiểm thử hồi quy các lỗ hổng bảo mật & validate API v1.1.1."""

import pytest

from kyn.ml.nn import kaiming_normal_, kaiming_uniform_
from kyn.ml.tensor import tensor
from kyn.sandbox import SandboxViolationError, execute_sandboxed


def test_sandbox_blocks_string_formatter_escape():
    for snippet in (
        'from string import Formatter\nf = Formatter()\nf.vformat("{0.__class__.__base__}", ("",), {})',
        'from string import Formatter\nf = Formatter()\nf.get_field("0.__class__", ("",), {})',
        'import string\nstring.Formatter()',
    ):
        with pytest.raises((SandboxViolationError, AttributeError)):
            execute_sandboxed(snippet)


def test_sandbox_blocks_redos_with_callable_repl():
    code = """
import re
re.sub(r"(a+)+$", lambda m: "x", "a" * 30 + "!")
"""
    with pytest.raises((SandboxViolationError, TimeoutError)):
        execute_sandboxed(code, timeout_sec=0.1)


def test_kaiming_invalid_mode_raises():
    w = tensor([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        kaiming_uniform_(w, mode="garbage")
    with pytest.raises(ValueError):
        kaiming_normal_(w, mode="invalid")
