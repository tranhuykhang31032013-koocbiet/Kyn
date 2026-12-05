"""Cache strict mode: lỗi đọc/ghi phải quan sát được, không im lặng."""

from __future__ import annotations

import pathlib

import pytest

from kyn.cache import CacheError, KynCacheManager
from kyn.cli import build_cli_parser


def _prepare(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str, object]:
    source_path = tmp_path / "demo.kyn"
    source = "x = 1\n"
    source_path.write_text(source, encoding="utf-8")
    code = compile(source, str(source_path), "exec")
    return source_path, source, code


def test_strict_cache_roundtrip(tmp_path: pathlib.Path) -> None:
    source_path, source, code = _prepare(tmp_path)
    manager = KynCacheManager(strict=True)
    assert manager.save_cached_code(source_path, source, code) is True
    entry = manager.get_cached_entry(source_path, source)
    assert entry is not None
    assert entry[0].co_filename == str(source_path)


def test_strict_cache_raises_on_corrupt_entry(tmp_path: pathlib.Path) -> None:
    source_path, source, code = _prepare(tmp_path)
    manager = KynCacheManager(strict=True)
    assert manager.save_cached_code(source_path, source, code)
    cache_file = next((tmp_path / ".kyn_cache").glob("*.pyc"))
    cache_file.write_bytes(b"not-a-marshal-payload")
    with pytest.raises(CacheError, match="hỏng|cấu trúc|magic"):
        manager.get_cached_entry(source_path, source)
    assert not cache_file.exists()
    assert manager.last_error is not None


def test_best_effort_cache_warns_and_returns_miss(tmp_path: pathlib.Path) -> None:
    source_path, source, code = _prepare(tmp_path)
    warnings: list[str] = []
    manager = KynCacheManager(on_warning=warnings.append)
    assert manager.save_cached_code(source_path, source, code)
    cache_file = next((tmp_path / ".kyn_cache").glob("*.pyc"))
    cache_file.write_bytes(b"broken")
    assert manager.get_cached_entry(source_path, source) is None
    assert warnings
    assert "hỏng" in warnings[-1] or "cấu trúc" in warnings[-1]


def test_strict_write_failure_raises(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_path, source, code = _prepare(tmp_path)
    manager = KynCacheManager(strict=True)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("cache bị khóa")

    monkeypatch.setattr("kyn.cache.tempfile.mkstemp", fail)
    with pytest.raises(CacheError, match="Không ghi được cache"):
        manager.save_cached_code(source_path, source, code)


def test_best_effort_write_failure_returns_false(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_path, source, code = _prepare(tmp_path)
    warnings: list[str] = []
    manager = KynCacheManager(on_warning=warnings.append)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("cache bị khóa")

    monkeypatch.setattr("kyn.cache.tempfile.mkstemp", fail)
    assert manager.save_cached_code(source_path, source, code) is False
    assert warnings
    assert "Không ghi được cache" in warnings[-1]


def test_strict_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KYN_CACHE_STRICT", "1")
    assert KynCacheManager().strict is True
    monkeypatch.setenv("KYN_CACHE_STRICT", "0")
    assert KynCacheManager().strict is False


def test_cli_accepts_cache_strict_flag() -> None:
    args = build_cli_parser().parse_args(["--cache-strict", "demo.kyn"])
    assert args.cache_strict is True
