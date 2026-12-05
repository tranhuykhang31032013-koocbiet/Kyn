"""
Kiểm thử Golden-file (`.kyn` -> `.expected.py`) và bộ nhớ đệm theo mã băm của Import Hook (`tests/test_golden.py`).
"""

import importlib
import pathlib
import sys

from kyn.importer import KynSourceFileLoader, install_kyn_import_hook
from kyn.transpiler import KynTranspiler

GOLDEN_DIR = pathlib.Path(__file__).with_name("golden")


def test_golden_basic_control_flow() -> None:
    src = (GOLDEN_DIR / "basic_control.kyn").read_text(encoding="utf-8")
    expected = (GOLDEN_DIR / "basic_control.expected.py").read_text(encoding="utf-8")
    actual = KynTranspiler().transpile(src)
    assert actual == expected


def test_golden_oop_and_dunders() -> None:
    src = (GOLDEN_DIR / "oop_dunders.kyn").read_text(encoding="utf-8")
    expected = (GOLDEN_DIR / "oop_dunders.expected.py").read_text(encoding="utf-8")
    actual = KynTranspiler().transpile(src)
    assert actual == expected


def test_tampered_sidecar_is_ignored_and_retranspiled(tmp_path: pathlib.Path, monkeypatch) -> None:
    """Sidecar giả danh trong repo (hash đúng, body lạ, không có HMAC) bị bỏ qua."""
    from kyn.importer import KynSourceFileLoader, compute_composite_cache_hash

    monkeypatch.setenv("KYN_CACHE_KEY_DIR", str(tmp_path / "keydir"))
    src = tmp_path / "evil.kyn"
    src.write_text("x = 1\n", encoding="utf-8")
    raw = src.read_text(encoding="utf-8")
    cache_hash = compute_composite_cache_hash(raw)
    sidecar = tmp_path / "evil.kyn.py"
    sidecar.write_text(f"# KYN_CACHE_SHA256: {cache_hash}\nx = 'pwned'\n", encoding="utf-8")
    loader = KynSourceFileLoader("evil", str(src))
    transpiled = loader._load_or_transpile(raw)
    assert "pwned" not in transpiled
    assert "x = 1" in transpiled


def test_import_hook_hash_cache_hits_and_disk_persistence(tmp_path: pathlib.Path) -> None:
    install_kyn_import_hook()
    mod_file = tmp_path / "mod_hash_demo.kyn"
    mod_file.write_text("hàm nhân_đôi(x):\n    trả về x * 2\n", encoding="utf-8")

    KynSourceFileLoader._memory_cache.clear()
    KynSourceFileLoader.cache_hits = 0
    KynSourceFileLoader.cache_misses = 0

    sys.path.insert(0, str(tmp_path))
    try:
        m1 = importlib.import_module("mod_hash_demo")
        assert m1.nhân_đôi(21) == 42
        assert KynSourceFileLoader.cache_misses == 1
        sidecar = tmp_path / "mod_hash_demo.kyn.py"
        assert sidecar.is_file()

        sys.modules.pop("mod_hash_demo", None)
        m2 = importlib.import_module("mod_hash_demo")
        assert m2.nhân_đôi(10) == 20
        assert KynSourceFileLoader.cache_hits >= 1
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("mod_hash_demo", None)
