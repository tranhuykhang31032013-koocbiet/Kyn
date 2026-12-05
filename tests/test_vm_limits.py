# -*- coding: utf-8 -*-
"""Kiểm thử các tính năng an toàn sandbox, ML/GPU backend, crypto AEAD và CLI --sandbox."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from kyn.crypto_aead import crypto_backend_info, giải_mã_aead, mã_hóa_aead
from kyn.sandbox import SandboxViolationError, execute_sandboxed

try:
    from kyn.ml.backend import (
        get_available_backends,
        get_backend,
        gpu_device_info,
        is_gpu_available,
    )
except ImportError:
    try:
        from kyn.ml import (
            get_available_backends,
            get_backend,
            gpu_device_info,
            is_gpu_available,
        )
    except ImportError:
        from kyn import (
            get_available_backends,
            get_backend,
            gpu_device_info,
            is_gpu_available,
        )


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_raises(
    exc_type: type[BaseException],
    func: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> BaseException:
    try:
        func(*args, **kwargs)
    except exc_type as exc:
        return exc
    except Exception as exc:  # pragma: no cover - defensive branch
        raise AssertionError(
            f"Kỳ vọng ngoại lệ {exc_type.__name__}, nhưng nhận {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"Kỳ vọng ngoại lệ {exc_type.__name__}, nhưng không có ngoại lệ.")


def test_sandbox_allows_safe_math_and_vietnamese_code() -> None:
    env = execute_sandboxed("nhập math\nket_qua = math.sqrt(16) + 2\n")
    assert env["ket_qua"] == 6.0


def test_sandbox_blocks_os_open_and_dunder() -> None:
    _assert_raises(SandboxViolationError, execute_sandboxed, "nhập os")
    _assert_raises(SandboxViolationError, execute_sandboxed, "open('x', 'w')")
    _assert_raises(SandboxViolationError, execute_sandboxed, "x = ().__class__")


def test_sandbox_enforces_timeout() -> None:
    _assert_raises(
        TimeoutError,
        execute_sandboxed,
        "trong_khi Đúng:\n    bỏ_qua\n",
        timeout_sec=0.05,
    )


def test_ml_gpu_backend_discovery() -> None:
    gpu_available = is_gpu_available()
    assert isinstance(gpu_available, bool)

    device_info = gpu_device_info()
    assert isinstance(device_info, dict)

    backends = get_available_backends()
    assert isinstance(backends, (list, tuple, set))
    assert "python" in backends

    if not gpu_available:
        _assert_raises(RuntimeError, get_backend, "gpu")
    else:
        backend = get_backend("gpu")
        assert backend is not None


def test_crypto_aead_roundtrip_and_tamper() -> None:
    info = crypto_backend_info()
    assert isinstance(info, dict)
    assert "has_cryptography" in info
    assert "aead_backend" in info
    assert "algorithms" in info
    assert isinstance(info["algorithms"], list)
    assert len(info["algorithms"]) >= 1

    key = os.urandom(32)
    plaintext_str = "xin chào Kyn"
    expected_bytes = plaintext_str.encode("utf-8")

    packet = mã_hóa_aead(plaintext_str, key, aad=b"meta")
    assert isinstance(packet, bytes)

    decrypted = giải_mã_aead(packet, key, aad=b"meta")
    assert decrypted == expected_bytes

    _assert_raises(ValueError, giải_mã_aead, packet, key, aad=b"wrong-aad")

    tampered = bytearray(packet)
    # Header (9 byte) + nonce (12 byte) = 21 byte; sửa 1 byte đầu của ciphertext.
    tampered[21] ^= 0x01
    _assert_raises(ValueError, giải_mã_aead, bytes(tampered), key, aad=b"meta")


def test_cli_sandbox_flag() -> None:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")

    ok_proc = subprocess.run(
        [sys.executable, "-m", "kyn", "--sandbox", "-c", "in_ra(3 * 7)"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert "21" in ok_proc.stdout

    blocked_proc = subprocess.run(
        [sys.executable, "-m", "kyn", "--sandbox", "-c", "nhập os"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    assert blocked_proc.returncode != 0


def test_sandbox_blocks_module_leak_and_generator_frame() -> None:
    _assert_raises(SandboxViolationError, execute_sandboxed, "nhập re\nx = re.enum.sys\n")
    _assert_raises(SandboxViolationError, execute_sandboxed, "g = (x for x in [1])\n")
    _assert_raises(
        SandboxViolationError,
        execute_sandboxed,
        "hàm g():\n    nhường 1\nx = g().gi_frame\n",
    )


def test_http_request_rejects_file_scheme_and_preserves_headers() -> None:
    from kyn.fixes import gửi_yêu_cầu_http

    _assert_raises(ValueError, gửi_yêu_cầu_http, "file:///etc/passwd")
    headers = {"X-Custom": "1"}
    try:
        gửi_yêu_cầu_http("http://127.0.0.1:1/nonexistent", phương_thức="POST", dữ_liệu={"a": 1}, tiêu_đề=headers, thời_gian_chờ=1)
    except Exception:
        pass
    assert headers == {"X-Custom": "1"}


def test_ml_checkpoint_rejects_huge_layer_dim() -> None:
    from kyn.ml.serialization import CheckpointError, build_model

    _assert_raises(CheckpointError, build_model, {"kind": "Linear", "in_features": 10**9, "out_features": 10})
