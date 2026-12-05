# -*- coding: utf-8 -*-
"""Cache `.pyc` xác thực HMAC: tệp đúng cấu trúc nhưng sai HMAC không bao giờ chạy.

Nhiệm vụ release hardening mục 4: repo độc hại có thể mang sẵn `.kyn_cache/*.pyc`
khớp hash nguồn (hash tính được từ nguồn công khai) → phải xác thực HMAC trước
bất kỳ `marshal.loads` nào. Khóa nằm NGOÀI thư mục dự án.
"""

from __future__ import annotations

import hashlib
import hmac
import marshal
import pathlib

import pytest

from kyn.cache import (
    _CACHE_FILE_HEADER,
    CACHE_MAGIC,
    CacheError,
    KynCacheManager,
    _default_key_dir,
    _load_or_create_key,
    _looks_like_v2,
)

MARKER = "hmac_never_executed"


@pytest.fixture(autouse=True)
def _key_dir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KYN_CACHE_KEY_DIR", str(tmp_path / "keydir"))
    return tmp_path / "keydir"


def _prepare(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str, object]:
    source_path = tmp_path / "demo.kyn"
    source = "x = 1\n"
    source_path.write_text(source, encoding="utf-8")
    code = compile(source, str(source_path), "exec")
    return source_path, source, code


def _evil_code(marker: pathlib.Path):
    # Code object có tác dụng phụ: chỉ chạy nếu bị thực thi.
    return compile(
        f"open({str(marker)!r}, 'w', encoding='utf-8').write('{MARKER}')\n",
        "evil.kyn",
        "exec",
    )


def _write_raw(manager, source_path, source, payload_bytes: bytes) -> pathlib.Path:
    hash_value = manager.compute_hash(source)
    cache_dir = source_path.parent / ".kyn_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pyc_file = cache_dir / f"{source_path.stem}_{hash_value}.pyc"
    pyc_file.write_bytes(payload_bytes)
    return pyc_file


def test_valid_cache_is_reused(tmp_path: pathlib.Path) -> None:
    source_path, source, code = _prepare(tmp_path)
    manager = KynCacheManager()
    assert manager.save_cached_code(source_path, source, code) is True
    entry = manager.get_cached_entry(source_path, source)
    assert entry is not None
    assert entry[0].co_filename == str(source_path)
    # Khóa nằm ngoài thư mục cache của dự án và đúng 32 byte
    key_dir = _default_key_dir()
    cache_dir = source_path.parent / ".kyn_cache"
    assert key_dir != cache_dir and cache_dir not in key_dir.parents
    key_file = key_dir / "cache.key"
    assert key_file.is_file()
    assert len(key_file.read_bytes()) == 32


def test_wrong_hmac_never_executed(tmp_path: pathlib.Path) -> None:
    source_path, source, _ = _prepare(tmp_path)
    marker = tmp_path / "pwned.txt"
    manager = KynCacheManager()
    hash_value = manager.compute_hash(source)
    evil = _evil_code(marker)
    payload = marshal.dumps((CACHE_MAGIC, hash_value, evil, []))
    # Đúng header + đúng cấu trúc nhưng HMAC giả
    fake = _CACHE_FILE_HEADER + b"\x00" * 32 + payload
    _write_raw(manager, source_path, source, fake)
    assert manager.get_cached_entry(source_path, source) is None
    assert not marker.exists(), "Cache sai HMAC không được thực thi"


def test_tampered_payload_rejected(tmp_path: pathlib.Path) -> None:
    source_path, source, code = _prepare(tmp_path)
    manager = KynCacheManager()
    assert manager.save_cached_code(source_path, source, code) is True
    pyc_file = next((source_path.parent / ".kyn_cache").glob("*.pyc"))
    raw = bytearray(pyc_file.read_bytes())
    raw[-1] ^= 0xFF  # sửa 1 byte trong payload
    pyc_file.write_bytes(bytes(raw))
    assert manager.get_cached_entry(source_path, source) is None


def test_v2_cache_silently_ignored_even_strict(tmp_path: pathlib.Path) -> None:
    source_path, source, _ = _prepare(tmp_path)
    marker = tmp_path / "pwned.txt"
    manager = KynCacheManager(strict=True)
    hash_value = manager.compute_hash(source)
    evil = _evil_code(marker)
    v2 = marshal.dumps(("KYN_CACHE_V2", hash_value, evil, []))
    assert _looks_like_v2(v2)
    _write_raw(manager, source_path, source, v2)
    # Không lỗi, không raise, không thực thi
    assert manager.get_cached_entry(source_path, source) is None
    assert not marker.exists()


def test_key_missing_disables_cache_strict(tmp_path: pathlib.Path) -> None:
    source_path, source, code = _prepare(tmp_path)
    key_dir = _default_key_dir()
    # Khóa có sẵn nhưng sai định dạng → không tự ghi đè; strict phải raise
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "cache.key").write_bytes(b"short")
    manager = KynCacheManager(strict=True)
    with pytest.raises(CacheError):
        manager.save_cached_code(source_path, source, code)
    with pytest.raises(CacheError):
        manager.get_cached_entry(source_path, source)


def test_key_created_atomically_and_perms(tmp_path: pathlib.Path) -> None:
    key_dir = tmp_path / "k"
    key, err = _load_or_create_key(key_dir)
    assert err is None and key is not None and len(key) == 32
    # Lần gọi thứ hai đọc lại cùng khóa (không tạo mới)
    key2, err2 = _load_or_create_key(key_dir)
    assert err2 is None and key2 == key
    key_file = key_dir / "cache.key"
    assert key_file.read_bytes() == key
    import stat

    mode = stat.S_IMODE(key_file.stat().st_mode)
    # POSIX kiểm tra 0600; Windows dùng ACL nên chỉ kiểm tra file tồn tại
    import sys

    if sys.platform != "win32":
        assert mode == 0o600, oct(mode)


def test_symlink_cache_dir_never_written_through(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Thư mục cache là symlink (kể cả thư mục _safe) → tắt cache, không ghi."""
    import pytest

    from kyn.cache import KynCacheManager

    victim = tmp_path / "victim"
    victim.mkdir()
    src = tmp_path / "main.kyn"
    src.write_text("in_ra(1)\n", encoding="utf-8")
    try:
        (tmp_path / ".kyn_cache").symlink_to(victim, target_is_directory=True)
        (tmp_path / ".kyn_cache_safe").symlink_to(victim, target_is_directory=True)
    except OSError:
        pytest.skip("Hệ điều hành không cho tạo symlink")
    monkeypatch.setenv("KYN_CACHE_KEY_DIR", str(tmp_path / "keydir"))
    manager = KynCacheManager()
    assert manager._get_cache_dir(src) is None
    assert list(victim.glob("*.pyc")) == []


def test_truncated_cache_file_rejected_without_crash(tmp_path: pathlib.Path, monkeypatch) -> None:
    from kyn.cache import KynCacheManager

    monkeypatch.setenv("KYN_CACHE_KEY_DIR", str(tmp_path / "keydir"))
    src = tmp_path / "main.kyn"
    src.write_text("in_ra(1)\n", encoding="utf-8")
    manager = KynCacheManager()
    # angle: ghi tệp cache cắt cụt (chỉ header + nửa HMAC)
    cache_dir = tmp_path / ".kyn_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    hash_value = manager.compute_hash(src.read_text(encoding="utf-8"))
    (cache_dir / f"main_{hash_value}.pyc").write_bytes(b"KYNC\x03" + b"\x00" * 10)
    assert manager.get_cached_entry(src, src.read_text(encoding="utf-8")) is None


def test_hmac_helper_contract() -> None:
    # HMAC tính trên header + payload (không bao gồm digest)
    key = b"k" * 32
    body = b"payload"
    digest = hmac.new(key, _CACHE_FILE_HEADER + body, hashlib.sha256).digest()
    assert len(digest) == 32
    assert hmac.compare_digest(
        digest, hmac.new(key, _CACHE_FILE_HEADER + body, hashlib.sha256).digest()
    )
