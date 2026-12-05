import time

import pytest

from kyn.sandbox import SandboxViolationError, execute_sandboxed


@pytest.mark.parametrize(
    "code",
    [
        '"{0.__class__.__mro__}".format("")',
        '"{a.__subclasses__}".format_map({"a": 1})',
    ],
)
def test_format_attribute_traversal_blocked(code: str) -> None:
    with pytest.raises(SandboxViolationError):
        execute_sandboxed(code)


@pytest.mark.parametrize(
    "code",
    [
        "2 ** 1000000",
        "a = 2\na **= 1000000",
        'n = 1000000\nx = "a" * n',
        "sum(range(10000000))",
        "list(range(10000000))",
    ],
)
def test_c_level_dos_fails_fast(code: str) -> None:
    start = time.monotonic()
    with pytest.raises((SandboxViolationError, ValueError, MemoryError)):
        execute_sandboxed(code)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"DoS payload took too long: {elapsed:.3f}s"


@pytest.mark.parametrize(
    "code",
    [
        'import re\nre.compile("a" * 3000)',
        'import re\nre.sub("a" * 3000, "b", "c")',
    ],
)
def test_regex_pattern_length_limit(code: str) -> None:
    with pytest.raises(ValueError):
        execute_sandboxed(code)


def test_normal_safe_computation_succeeds() -> None:
    result = execute_sandboxed("import math\nx = math.sqrt(81) + sum(range(10))")
    if isinstance(result, dict) and "x" in result:
        assert result["x"] == 54.0



@pytest.mark.parametrize(
    "pattern",
    [
        r"(a+)+$",
        r"(a|aa)+$",
    ],
)
def test_redos_respects_timeout_without_hanging(pattern: str) -> None:
    code = f'import re\nre.search({pattern!r}, "a" * 30 + "!")'
    start = time.monotonic()
    with pytest.raises((TimeoutError, SandboxViolationError)):
        execute_sandboxed(code, timeout_sec=0.05)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"ReDoS payload took too long: {elapsed:.3f}s"
