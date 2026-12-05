"""Authenticated Encryption with Associated Data (AEAD) utilities for Kyn."""

from __future__ import annotations

import hashlib
import hmac
import importlib
import os
from typing import Any

_MAGIC = b"PVNAEAD1"
_ALGO_STDLIB_HMAC = 0x00
_ALGO_AES_256_GCM = 0x01
_ALGO_CHACHA20_POLY1305 = 0x02
_NONCE_SIZE = 12
_GCM_TAG_SIZE = 16
_HMAC_TAG_SIZE = 32
_SUPPORTED_ALGORITHMS = ["aes-256-gcm", "chacha20-poly1305"]


def _load_aead_module() -> Any | None:
    """Attempt to import ``cryptography.hazmat.primitives.ciphers.aead``."""
    try:
        mod = importlib.import_module("cryptography.hazmat.primitives.ciphers.aead")
        if hasattr(mod, "AESGCM") and hasattr(mod, "ChaCha20Poly1305"):
            return mod
        return None
    except Exception:
        return None


def crypto_backend_info() -> dict[str, Any]:
    """Return information about the available AEAD cryptographic backend."""
    has_crypto = _load_aead_module() is not None
    return {
        "has_cryptography": has_crypto,
        "aead_backend": "cryptography" if has_crypto else "stdlib-hmac",
        "algorithms": list(_SUPPORTED_ALGORITHMS),
    }


def _validate_key(khóa_32b: bytes) -> bytes:
    if not isinstance(khóa_32b, (bytes, bytearray, memoryview)):
        raise ValueError("khóa_32b phải là bytes có độ dài đúng 32 byte.")
    key = bytes(khóa_32b)
    if len(key) != 32:
        raise ValueError(f"khóa_32b phải có độ dài đúng 32 byte (nhận {len(key)} byte).")
    return key


def _derive_stdlib_keys(master_key: bytes) -> tuple[bytes, bytes]:
    enc_key = hmac.new(master_key, b"PVNAEAD1-ENC", hashlib.sha256).digest()
    mac_key = hmac.new(master_key, b"PVNAEAD1-MAC", hashlib.sha256).digest()
    return enc_key, mac_key


def _keystream_xor(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    keystream = bytearray()
    counter = 0
    while len(keystream) < n:
        keystream.extend(
            hmac.new(
                enc_key,
                nonce + counter.to_bytes(4, "big"),
                hashlib.sha256,
            ).digest()
        )
        counter += 1
    return (
        int.from_bytes(data, "big") ^ int.from_bytes(keystream[:n], "big")
    ).to_bytes(n, "big")


def _compute_stdlib_tag(
    mac_key: bytes,
    header: bytes,
    nonce: bytes,
    aad: bytes,
    ciphertext: bytes,
) -> bytes:
    mac_input = (
        header
        + nonce
        + len(aad).to_bytes(8, "big")
        + aad
        + ciphertext
    )
    return hmac.new(mac_key, mac_input, hashlib.sha256).digest()


def mã_hóa_aead(
    dữ_liệu: bytes | str,
    khóa_32b: bytes,
    aad: bytes = b"",
    thuật_toán: str = "aes-256-gcm",
) -> bytes:
    """Encrypt data using AEAD (AES-256-GCM, ChaCha20-Poly1305, or stdlib Encrypt-then-MAC)."""
    key = _validate_key(khóa_32b)

    if isinstance(dữ_liệu, str):
        pt = dữ_liệu.encode("utf-8")
    elif isinstance(dữ_liệu, (bytes, bytearray, memoryview)):
        pt = bytes(dữ_liệu)
    else:
        raise TypeError("dữ_liệu phải là bytes hoặc str.")

    if not isinstance(aad, (bytes, bytearray, memoryview)):
        raise TypeError("aad phải là bytes.")
    aad_bytes = bytes(aad)

    if not isinstance(thuật_toán, str):
        raise ValueError("thuật_toán không hợp lệ.")
    algo_norm = thuật_toán.strip().lower()
    if algo_norm not in _SUPPORTED_ALGORITHMS:
        raise ValueError(f"Thuật toán AEAD không được hỗ trợ: {thuật_toán!r}")

    nonce = os.urandom(_NONCE_SIZE)
    aead_mod = _load_aead_module()

    if aead_mod is not None:
        if algo_norm == "aes-256-gcm":
            algo_id = _ALGO_AES_256_GCM
            cipher = aead_mod.AESGCM(key)
        else:
            algo_id = _ALGO_CHACHA20_POLY1305
            cipher = aead_mod.ChaCha20Poly1305(key)
        header = _MAGIC + bytes([algo_id])
        ct_and_tag = cipher.encrypt(nonce, pt, aad_bytes)
        return header + nonce + ct_and_tag

    header = _MAGIC + bytes([_ALGO_STDLIB_HMAC])
    enc_key, mac_key = _derive_stdlib_keys(key)
    ct = _keystream_xor(enc_key, nonce, pt)
    tag = _compute_stdlib_tag(mac_key, header, nonce, aad_bytes, ct)
    return header + nonce + ct + tag


def giải_mã_aead(
    gói: bytes,
    khóa_32b: bytes,
    aad: bytes = b"",
) -> bytes:
    """Decrypt and authenticate an AEAD packet produced by ``mã_hóa_aead``."""
    key = _validate_key(khóa_32b)

    if not isinstance(gói, (bytes, bytearray, memoryview)):
        raise ValueError("gói phải là bytes hợp lệ.")
    packet = bytes(gói)

    if not isinstance(aad, (bytes, bytearray, memoryview)):
        raise TypeError("aad phải là bytes.")
    aad_bytes = bytes(aad)

    header_len = len(_MAGIC) + 1
    if len(packet) < header_len + _NONCE_SIZE:
        raise ValueError("Gói AEAD bị hỏng hoặc quá ngắn.")

    if packet[: len(_MAGIC)] != _MAGIC:
        raise ValueError("Header gói AEAD không hợp lệ.")

    algo_id = packet[len(_MAGIC)]
    header = packet[:header_len]
    nonce = packet[header_len : header_len + _NONCE_SIZE]
    payload = packet[header_len + _NONCE_SIZE :]

    if algo_id in (_ALGO_AES_256_GCM, _ALGO_CHACHA20_POLY1305):
        if len(payload) < _GCM_TAG_SIZE:
            raise ValueError("Gói AEAD bị thiếu tag xác thực.")
        aead_mod = _load_aead_module()
        if aead_mod is None:
            raise ValueError(
                "Cần thư viện 'cryptography' để giải mã gói AEAD này."
            )
        if algo_id == _ALGO_AES_256_GCM:
            cipher = aead_mod.AESGCM(key)
        else:
            cipher = aead_mod.ChaCha20Poly1305(key)
        try:
            return cipher.decrypt(nonce, payload, aad_bytes)
        except Exception as exc:
            raise ValueError("Xác thực hoặc giải mã AEAD thất bại.") from exc

    if algo_id == _ALGO_STDLIB_HMAC:
        if len(payload) < _HMAC_TAG_SIZE:
            raise ValueError("Gói AEAD bị thiếu HMAC tag.")
        ct = payload[:-_HMAC_TAG_SIZE]
        tag = payload[-_HMAC_TAG_SIZE:]
        enc_key, mac_key = _derive_stdlib_keys(key)
        expected_tag = _compute_stdlib_tag(mac_key, header, nonce, aad_bytes, ct)
        if not hmac.compare_digest(expected_tag, tag):
            raise ValueError("Sai HMAC tag hoặc dữ liệu AEAD đã bị thay đổi.")
        return _keystream_xor(enc_key, nonce, ct)

    raise ValueError(f"Mã thuật toán AEAD không xác định: {algo_id:#x}")


ma_hoa_aead = mã_hóa_aead
giai_ma_aead = giải_mã_aead

__all__ = [
    "crypto_backend_info",
    "mã_hóa_aead",
    "giải_mã_aead",
    "ma_hoa_aead",
    "giai_ma_aead",
]
