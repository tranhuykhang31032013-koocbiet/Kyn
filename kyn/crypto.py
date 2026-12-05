"""
Công cụ Mã hóa, Băm và An ninh Bảo mật tiếng Việt cho Kyn (`kyn/crypto.py`) — Kyn 1.0.0.

Cung cấp:
- Các hàm băm mã hóa tiêu chuẩn: SHA256, SHA512, MD5, HMAC-SHA256.
- Mã hóa đối xứng **Authenticated Stream Cipher (Encrypt-then-MAC)** thuần thư viện chuẩn:
  PBKDF2-HMAC-SHA256 (600.000 vòng, OWASP 2023) dẫn xuất 2 khóa độc lập +
  keystream HMAC-SHA256 + thẻ xác thực HMAC kiểm tra bằng `hmac.compare_digest`
  trước khi giải mã. Định dạng gói v2: `0x02 || salt (16B) || ct || tag (32B)`;
  giải mã tự rơi về v1 (100k vòng) để tương thích dữ liệu cũ.
- Mã hóa AEAD (`mã_hóa_aead` / `giải_mã_aead`) ưu tiên `cryptography`
  (AES-256-GCM, ChaCha20-Poly1305) và tự động fallback về Encrypt-then-MAC
  thuần stdlib khi không có thư viện ngoài.
- Cơ chế tạo và xác thực Token JWT (JSON Web Token) tiếng Việt thuần túy,
  chống tấn công `alg: none`, hỗ trợ `exp` và `nbf`.
- Sinh mật khẩu ngẫu nhiên an toàn bằng `secrets` (CSPRNG của hệ điều hành)
  và đánh giá độ mạnh của mật khẩu.

Lưu ý an ninh: đây là triển khai giáo dục/thực dụng dựa trên nguyên thủy chuẩn
(PBKDF2, HMAC-SHA256) nhưng KHÔNG thay thế thư viện mật mã đã được kiểm định
chuyên sâu như `cryptography`/libsodium cho hệ thống yêu cầu chứng nhận bảo mật.
"""

import base64
import hashlib
import hmac
import importlib
import json
import math
import os
import secrets
import string
import time
from typing import Any

from ._version import BRIDGE_VERSION

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)

# Số vòng dẫn xuất khóa PBKDF2-HMAC-SHA256 (OWASP 2023: 600.000 cho SHA-256).
# Định dạng v2 cố định 600k (không còn lưu vòng trong header); v1 dùng 100k.
SỐ_VÒNG_PBKDF2 = 600_000
SỐ_VÒNG_PBKDF2_CŨ = 100_000  # v1 (tương thích giải mã dữ liệu cũ)
MÃ_HÓA_V2 = 0x02
GIỚi_HẠN_BẢN_RÕ = 10 * 1024 * 1024  # 10 MiB chống DoS
# Kích thước salt/nonce ngẫu nhiên cho mỗi lần mã hóa.
KÍCH_THƯỚC_SALT_NONCE = 16
# Kích thước thẻ xác thực HMAC-SHA256.
KÍCH_THƯỚC_TAG = 32
# Kích thước khóa mã hóa / khóa xác thực.
KÍCH_THƯỚC_KHÓA = 32

_AEAD_HEADER = b"PVNAEAD1"
_AEAD_ALGO_STDLIB = 0x00
_AEAD_ALGO_AES_GCM = 0x01
_AEAD_ALGO_CHACHA20 = 0x02
_AEAD_NONCE_SIZE = 12


# ---------------------------------------------------------------------------
# Băm & HMAC
# ---------------------------------------------------------------------------

def băm_sha256(văn_bản: str) -> str:
    """Băm chuỗi theo thuật toán SHA-256."""
    return hashlib.sha256(văn_bản.encode("utf-8")).hexdigest()


def băm_sha512(văn_bản: str) -> str:
    """Băm chuỗi theo thuật toán SHA-512."""
    return hashlib.sha512(văn_bản.encode("utf-8")).hexdigest()


def băm_md5(văn_bản: str) -> str:
    """Băm chuỗi theo thuật toán MD5.

    CẢNH BÁO: MD5 đã bị phá vỡ (tấn công va chạm thực tế, chi phí thấp).
    Hàm này CHỈ dùng cho checksum tương thích/không-bảo-mật (ví dụ kiểm tra
    tính toàn vẹn tệp đã công bố, fingerprint để hiển thị). KHÔNG dùng cho
    chữ ký số, mật khẩu, hoặc bất kỳ mục đích an ninh nào — hãy dùng
    `băm_sha256` thay thế.
    """
    return hashlib.md5(văn_bản.encode("utf-8"), usedforsecurity=False).hexdigest()


def băm_hmac_sha256(khóa: str, dữ_liệu: str) -> str:
    """Tạo mã xác thực thông điệp HMAC-SHA256."""
    return hmac.new(
        khóa.encode("utf-8"), dữ_liệu.encode("utf-8"), hashlib.sha256
    ).hexdigest()


# ---------------------------------------------------------------------------
# Mã hóa đối xứng có xác thực (Authenticated Stream Cipher - Encrypt-then-MAC)
# ---------------------------------------------------------------------------

def _dẫn_xuất_khóa(khóa_bí_mật: str, salt_nonce: bytes, vong_lap: int = SỐ_VÒNG_PBKDF2) -> tuple[bytes, bytes]:
    """
    Dẫn xuất cặp khóa độc lập `(enc_key, mac_key)` từ khóa bí mật bằng PBKDF2-HMAC-SHA256.

    - 32 byte đầu là khóa mã hóa dòng khóa.
    - 32 byte sau là khóa xác thực HMAC.
    """
    vật_liệu = hashlib.pbkdf2_hmac(
        "sha256",
        khóa_bí_mật.encode("utf-8"),
        salt_nonce,
        vong_lap,
        dklen=KÍCH_THƯỚC_KHÓA * 2,
    )
    return vật_liệu[:KÍCH_THƯỚC_KHÓA], vật_liệu[KÍCH_THƯỚC_KHÓA:]


def _sinh_dòng_khóa(enc_key: bytes, salt_nonce: bytes, độ_dài: int) -> bytes:
    """
    Sinh dòng khóa (keystream) bằng HMAC-SHA256 theo từng khối 32 byte.

    Khối thứ `counter` được tính từ `enc_key` trên `salt_nonce + counter.to_bytes(8, "big")`,
    bảo đảm mỗi vị trí có một khối khóa độc lập, không tái sử dụng XOR lặp chu kỳ ngắn.
    """
    if độ_dài <= 0:
        return b""
    khối: list = []
    số_khối = math.ceil(độ_dài / KÍCH_THƯỚC_KHÓA)
    for counter in range(số_khối):
        khối.append(
            hmac.new(
                enc_key,
                salt_nonce + counter.to_bytes(8, "big"),
                hashlib.sha256,
            ).digest()
        )
    return b"".join(khối)[:độ_dài]


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    """XOR hai chuỗi byte cùng độ dài."""
    return bytes(x ^ y for x, y in zip(a, b))


def mã_hóa_chuỗi(văn_bản: str, khóa_bí_mật: str, vong_lap: int | None = None) -> str:
    """
    Mã hóa chuỗi bằng Authenticated Stream Cipher (Encrypt-then-MAC) thuần stdlib.

    Định dạng đầu ra (Base64 URL-safe): `b"\\x02" || salt_nonce (16B) || ciphertext || tag (32B)`.
    `tag = HMAC-SHA256(mac_key, b"\\x02" || salt_nonce || ciphertext)`.

    Quy trình:
        1. Sinh `salt_nonce = secrets.token_bytes(16)` cho từng lần mã hóa.
        2. Dẫn xuất `enc_key` (32B) và `mac_key` (32B) bằng PBKDF2-HMAC-SHA256
           600.000 vòng (OWASP 2023 cho SHA-256), cố định cho mọi gói v2.
        3. Sinh keystream HMAC-SHA256 theo khối 32 byte để XOR với bản rõ.
        4. Tính `tag` như trên.

    Tham số:
        văn_bản    : Chuỗi UTF-8 cần mã hóa.
        khóa_bí_mật: Khóa bí mật dạng chuỗi (không được rỗng).
        vong_lap   : Chỉ dành cho test/benchmark (giảm vòng KDF để chạy nhanh).
                     Gói tạo với vòng tùy chỉnh KHÔNG giải được bằng
                     `giải_mã_chuỗi` (giải mã cố định 600.000 vòng theo định
                     dạng v2) — KHÔNG dùng cho dữ liệu thật. Mặc định `None`
                     nghĩa là 600.000 vòng.

    Trả về:
        Chuỗi Base64 URL-safe chứa phiên bản + nonce + bản mã + thẻ xác thực.

    Ngoại lệ:
        ValueError: Nếu khóa bí mật rỗng.
    """
    if not khóa_bí_mật:
        raise ValueError("Khóa bí mật không được để trống.")
    if len(văn_bản.encode("utf-8")) > GIỚi_HẠN_BẢN_RÕ:
        raise ValueError(f"Bản rõ vượt giới hạn {GIỚi_HẠN_BẢN_RÕ} byte.")
    vong = vong_lap if vong_lap is not None else SỐ_VÒNG_PBKDF2
    if not isinstance(vong, int) or vong < 1 or vong > 10_000_000:
        raise ValueError("Số vòng PBKDF2 không hợp lệ.")

    salt_nonce = secrets.token_bytes(KÍCH_THƯỚC_SALT_NONCE)
    enc_key, mac_key = _dẫn_xuất_khóa(khóa_bí_mật, salt_nonce, vong)

    bản_rõ = văn_bản.encode("utf-8")
    dòng_khóa = _sinh_dòng_khóa(enc_key, salt_nonce, len(bản_rõ))
    bản_mã = _xor_bytes(bản_rõ, dòng_khóa)

    header = bytes([MÃ_HÓA_V2])
    thẻ = hmac.new(mac_key, header + salt_nonce + bản_mã, hashlib.sha256).digest()
    gói = header + salt_nonce + bản_mã + thẻ
    return base64.urlsafe_b64encode(gói).decode("utf-8")


def giải_mã_chuỗi(chuỗi_mã_hóa: str, khóa_bí_mật: str) -> str:
    """
    Giải mã chuỗi đã mã hóa bằng khóa bí mật, có kiểm tra xác thực toàn vẹn.

    Thẻ HMAC được kiểm tra bằng `hmac.compare_digest` TRƯỚC khi giải mã; nếu sai khóa
    hoặc dữ liệu bị sửa đổi, hàm ném `ValueError` thay vì trả về dữ liệu rác.

    Tham số:
        chuỗi_mã_hóa : Chuỗi Base64 do :func:`mã_hóa_chuỗi` sinh ra.
        khóa_bí_mật  : Khóa bí mật dùng khi mã hóa.

    Trả về:
        Chuỗi UTF-8 ban đầu.

    Ngoại lệ:
        ValueError: Khi khóa rỗng, dữ liệu sai định dạng, sai khóa hoặc bị sửa đổi.
    """
    if not khóa_bí_mật:
        raise ValueError("Khóa bí mật không được để trống.")

    try:
        gói = base64.urlsafe_b64decode(chuỗi_mã_hóa.encode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Dữ liệu mã hóa không phải Base64 hợp lệ: {exc}") from exc

    # Định dạng v2 (hiện tại): 0x02 + salt(16) + ct + tag(32), 600k vòng,
    #   tag = HMAC(mac, 0x02 + salt + ct).
    # Định dạng v1 (cũ): salt(16) + ct + tag(32), 100k vòng, tag = HMAC(mac, salt + ct).
    # Thử v2 trước (nếu byte đầu là 0x02); nếu tag không khớp, thử v1 (bao gồm
    # trường hợp v1 salt bị trúng byte 0x02 và bị hiểu nhầm là v2, xác suất 1/256).
    độ_dài_tối_thiểu = KÍCH_THƯỚC_SALT_NONCE + KÍCH_THƯỚC_TAG
    if len(gói) < độ_dài_tối_thiểu:
        raise ValueError("Dữ liệu mã hóa quá ngắn hoặc đã bị cắt xén.")
    if len(gói) > GIỚi_HẠN_BẢN_RÕ + 1 + KÍCH_THƯỚC_SALT_NONCE + KÍCH_THƯỚC_TAG:
        raise ValueError("Dữ liệu mã hóa quá lớn (vượt giới hạn an toàn).")

    hàng_đợi: list[tuple[int, int, bool]] = []  # (offset, rounds, có_version)
    if len(gói) >= 1 + độ_dài_tối_thiểu and gói[0] == MÃ_HÓA_V2:
        hàng_đợi.append((1, SỐ_VÒNG_PBKDF2, True))
    hàng_đợi.append((0, SỐ_VÒNG_PBKDF2_CŨ, False))

    đã_thử: set[tuple[int, bool]] = set()
    salt_nonce: bytes | None = None
    bản_mã: bytes = b""
    enc_key: bytes = b""
    for offset, rounds, có_version in hàng_đợi:
        if (offset, có_version) in đã_thử:
            continue
        đã_thử.add((offset, có_version))
        salt_ứng_viên = gói[offset : offset + KÍCH_THƯỚC_SALT_NONCE]
        ct_ứng_viên = gói[offset + KÍCH_THƯỚC_SALT_NONCE : -KÍCH_THƯỚC_TAG]
        tag_ứng_viên = gói[-KÍCH_THƯỚC_TAG:]
        enc_ứng_viên, mac_ứng_viên = _dẫn_xuất_khóa(khóa_bí_mật, salt_ứng_viên, rounds)
        mac_input = (bytes([MÃ_HÓA_V2]) + salt_ứng_viên + ct_ứng_viên) if có_version else (salt_ứng_viên + ct_ứng_viên)
        tag_tính_lại = hmac.new(mac_ứng_viên, mac_input, hashlib.sha256).digest()
        if hmac.compare_digest(tag_ứng_viên, tag_tính_lại):
            salt_nonce, bản_mã, enc_key = salt_ứng_viên, ct_ứng_viên, enc_ứng_viên
            break
    if salt_nonce is None:
        raise ValueError(
            "Xác thực thất bại: sai khóa bí mật hoặc dữ liệu đã bị sửa đổi."
        )

    dòng_khóa = _sinh_dòng_khóa(enc_key, salt_nonce, len(bản_mã))
    bản_rõ = _xor_bytes(bản_mã, dòng_khóa)
    try:
        return bản_rõ.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Bản rõ không phải UTF-8 hợp lệ: {exc}") from exc


# ---------------------------------------------------------------------------
# AEAD (AES-256-GCM / ChaCha20-Poly1305 hoặc fallback Encrypt-then-MAC stdlib)
# ---------------------------------------------------------------------------

def _get_aead_module() -> Any | None:
    """Nạp tùy chọn module AEAD của thư viện `cryptography`."""
    try:
        return importlib.import_module("cryptography.hazmat.primitives.ciphers.aead")
    except Exception:
        return None


def _aead_derive_keys(khóa_32b: bytes) -> tuple[bytes, bytes]:
    """Tách khóa 32 byte thành `(enc_key, mac_key)` độc lập cho fallback stdlib."""
    enc_key = hmac.new(khóa_32b, b"PVNAEAD1-ENC", hashlib.sha256).digest()
    mac_key = hmac.new(khóa_32b, b"PVNAEAD1-MAC", hashlib.sha256).digest()
    return enc_key, mac_key


def _aead_sha256_keystream(enc_key: bytes, nonce: bytes, độ_dài: int) -> bytes:
    """Sinh dòng khóa SHA-256 dạng counter mode cho fallback stdlib AEAD."""
    if độ_dài <= 0:
        return b""
    khối: list[bytes] = []
    số_khối = math.ceil(độ_dài / KÍCH_THƯỚC_KHÓA)
    for counter in range(số_khối):
        khối.append(
            hashlib.sha256(enc_key + nonce + counter.to_bytes(8, "big")).digest()
        )
    return b"".join(khối)[:độ_dài]


def crypto_backend_info() -> dict[str, Any]:
    """
    Kiểm tra backend AEAD đang khả dụng trong môi trường hiện tại.

    Trả về:
        Từ điển gồm:
        - `aead_backend`: `"cryptography"` hoặc `"stdlib-hmac"`
        - `algorithms`: danh sách thuật toán hỗ trợ
        - `has_cryptography`: `True` nếu `cryptography.hazmat.primitives.ciphers.aead` khả dụng
    """
    aead_mod = _get_aead_module()
    has_cryptography = (
        aead_mod is not None
        and hasattr(aead_mod, "AESGCM")
        and hasattr(aead_mod, "ChaCha20Poly1305")
    )
    if has_cryptography:
        return {
            "aead_backend": "cryptography",
            "algorithms": ["aes-256-gcm", "chacha20-poly1305"],
            "has_cryptography": True,
        }
    return {
        "aead_backend": "stdlib-hmac",
        "algorithms": ["stdlib-hmac-sha256"],
        "has_cryptography": False,
    }


def mã_hóa_aead(
    dữ_liệu: bytes | str,
    khóa_32b: bytes,
    aad: bytes = b"",
    thuật_toán: str = "aes-256-gcm",
) -> bytes:
    """
    Mã hóa dữ liệu với xác thực AEAD (hỗ trợ dữ liệu liên kết AAD).

    Nếu thư viện `cryptography` khả dụng:
    - Dùng `AESGCM(khóa_32b)` (mặc định `"aes-256-gcm"`, mã thuật toán `0x01`) hoặc
      `ChaCha20Poly1305(khóa_32b)` (khi `thuật_toán == "chacha20-poly1305"`, mã `0x02`)
      với nonce ngẫu nhiên 12 byte (`os.urandom(12)`).
    - Định dạng gói: `b"PVNAEAD1" || algo (1B) || nonce (12B) || ciphertext_and_tag`.

    Nếu không có `cryptography`:
    - Fallback chuẩn Encrypt-then-MAC thuần stdlib (keystream SHA-256 + HMAC-SHA256
      trên header + nonce + aad + ct) với mã thuật toán `0x00`.
    """
    if not isinstance(khóa_32b, (bytes, bytearray)):
        raise TypeError("khóa_32b phải là bytes.")
    key = bytes(khóa_32b)
    if len(key) != KÍCH_THƯỚC_KHÓA:
        raise ValueError(f"khóa_32b phải dài đúng {KÍCH_THƯỚC_KHÓA} byte.")

    if isinstance(dữ_liệu, str):
        plaintext = dữ_liệu.encode("utf-8")
    elif isinstance(dữ_liệu, (bytes, bytearray)):
        plaintext = bytes(dữ_liệu)
    else:
        raise TypeError("dữ_liệu phải là bytes hoặc str.")
    if len(plaintext) > GIỚi_HẠN_BẢN_RÕ:
        raise ValueError(f"Bản rõ vượt giới hạn {GIỚi_HẠN_BẢN_RÕ} byte.")

    if not isinstance(aad, (bytes, bytearray)):
        raise TypeError("aad phải là bytes.")
    aad_bytes = bytes(aad)

    algo_norm = thuật_toán.strip().lower() if isinstance(thuật_toán, str) else ""
    if algo_norm not in ("aes-256-gcm", "chacha20-poly1305"):
        raise ValueError(
            f"Thuật toán AEAD không được hỗ trợ: {thuật_toán!r}. "
            "Chỉ hỗ trợ 'aes-256-gcm' hoặc 'chacha20-poly1305'."
        )

    nonce = os.urandom(_AEAD_NONCE_SIZE)
    aead_mod = _get_aead_module()
    if (
        aead_mod is not None
        and hasattr(aead_mod, "AESGCM")
        and hasattr(aead_mod, "ChaCha20Poly1305")
    ):
        if algo_norm == "chacha20-poly1305":
            algo_byte = _AEAD_ALGO_CHACHA20
            ct_and_tag = aead_mod.ChaCha20Poly1305(key).encrypt(
                nonce, plaintext, aad_bytes
            )
        else:
            algo_byte = _AEAD_ALGO_AES_GCM
            ct_and_tag = aead_mod.AESGCM(key).encrypt(nonce, plaintext, aad_bytes)
        return _AEAD_HEADER + bytes([algo_byte]) + nonce + ct_and_tag

    header_with_algo = _AEAD_HEADER + bytes([_AEAD_ALGO_STDLIB])
    enc_key, mac_key = _aead_derive_keys(key)
    keystream = _aead_sha256_keystream(enc_key, nonce, len(plaintext))
    ct = _xor_bytes(plaintext, keystream)
    mac_data = (
        header_with_algo
        + nonce
        + len(aad_bytes).to_bytes(8, "big")
        + aad_bytes
        + ct
    )
    tag = hmac.new(mac_key, mac_data, hashlib.sha256).digest()
    return header_with_algo + nonce + ct + tag


def giải_mã_aead(gói: bytes, khóa_32b: bytes, aad: bytes = b"") -> bytes:
    """
    Giải mã và xác thực gói dữ liệu AEAD do :func:`mã_hóa_aead` tạo ra.

    Tham số:
        gói      : Chuỗi byte chứa header `PVNAEAD1`, algo byte, nonce và bản mã/tag.
        khóa_32b : Khóa bí mật 32 byte dùng khi mã hóa.
        aad      : Dữ liệu xác thực đi kèm (phải khớp hoàn toàn với lúc mã hóa).

    Trả về:
        Dữ liệu gốc dạng `bytes`.

    Ngoại lệ:
        TypeError    : Nếu kiểu tham số không hợp lệ.
        ValueError   : Nếu sai khóa, sai AAD, gói bị sửa đổi hoặc sai định dạng.
        RuntimeError : Nếu gói dùng thuật toán `cryptography` nhưng môi trường thiếu thư viện.
    """
    if not isinstance(khóa_32b, (bytes, bytearray)):
        raise TypeError("khóa_32b phải là bytes.")
    key = bytes(khóa_32b)
    if len(key) != KÍCH_THƯỚC_KHÓA:
        raise ValueError(f"khóa_32b phải dài đúng {KÍCH_THƯỚC_KHÓA} byte.")

    if not isinstance(gói, (bytes, bytearray)):
        raise TypeError("gói phải là bytes.")
    packet = bytes(gói)

    if not isinstance(aad, (bytes, bytearray)):
        raise TypeError("aad phải là bytes.")
    aad_bytes = bytes(aad)

    header_len = len(_AEAD_HEADER)
    min_prefix = header_len + 1 + _AEAD_NONCE_SIZE
    if len(packet) < min_prefix:
        raise ValueError("Gói AEAD quá ngắn hoặc không hợp lệ.")
    if len(packet) > GIỚi_HẠN_BẢN_RÕ + min_prefix + KÍCH_THƯỚC_TAG:
        raise ValueError("Gói AEAD vượt quá kích thước cho phép.")
    if packet[:header_len] != _AEAD_HEADER:
        raise ValueError("Header gói AEAD không hợp lệ.")

    algo_byte = packet[header_len]
    nonce = packet[header_len + 1 : min_prefix]
    payload = packet[min_prefix:]

    if algo_byte in (_AEAD_ALGO_AES_GCM, _AEAD_ALGO_CHACHA20):
        aead_mod = _get_aead_module()
        if aead_mod is None or not (
            hasattr(aead_mod, "AESGCM") and hasattr(aead_mod, "ChaCha20Poly1305")
        ):
            raise RuntimeError(
                "Gói sử dụng thuật toán AEAD chuẩn nhưng thiếu thư viện 'cryptography'."
            )
        try:
            if algo_byte == _AEAD_ALGO_AES_GCM:
                return aead_mod.AESGCM(key).decrypt(nonce, payload, aad_bytes)
            return aead_mod.ChaCha20Poly1305(key).decrypt(nonce, payload, aad_bytes)
        except Exception as exc:
            raise ValueError(
                "Xác thực AEAD thất bại: sai khóa, sai AAD hoặc dữ liệu đã bị sửa đổi."
            ) from exc

    if algo_byte == _AEAD_ALGO_STDLIB:
        if len(payload) < KÍCH_THƯỚC_TAG:
            raise ValueError("Gói AEAD stdlib bị cắt xén hoặc thiếu thẻ xác thực.")
        ct = payload[:-KÍCH_THƯỚC_TAG]
        tag = payload[-KÍCH_THƯỚC_TAG:]
        enc_key, mac_key = _aead_derive_keys(key)
        header_with_algo = packet[: header_len + 1]
        mac_data = (
            header_with_algo
            + nonce
            + len(aad_bytes).to_bytes(8, "big")
            + aad_bytes
            + ct
        )
        expected_tag = hmac.new(mac_key, mac_data, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected_tag):
            raise ValueError(
                "Xác thực AEAD thất bại: sai khóa, sai AAD hoặc dữ liệu đã bị sửa đổi."
            )
        keystream = _aead_sha256_keystream(enc_key, nonce, len(ct))
        return _xor_bytes(ct, keystream)

    raise ValueError(f"Mã thuật toán AEAD không hợp lệ: {algo_byte:#x}.")


ma_hoa_aead = mã_hóa_aead
giai_ma_aead = giải_mã_aead


# ---------------------------------------------------------------------------
# JWT (JSON Web Token) Tiếng Việt
# ---------------------------------------------------------------------------

def _b64url_encode(data: bytes) -> str:
    """Mã hóa Base64 URL-safe không padding."""
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(s: str) -> bytes:
    """Giải mã Base64 URL-safe có bù padding."""
    pad = 4 - (len(s) % 4)
    if pad and pad != 4:
        s += "=" * pad
    return base64.urlsafe_b64decode(s)


def tạo_token_jwt(
    dữ_liệu: dict[str, Any],
    khóa_bí_mật: str,
    thời_hạn_giây: int = 3600,
) -> str:
    """
    Tạo JSON Web Token (JWT) có chữ ký HMAC-SHA256.

    Tham số:
        dữ_liệu       : Payload dạng từ điển (sẽ được sao chép, không sửa bản gốc).
        khóa_bí_mật   : Khóa ký HMAC.
        thời_hạn_giây : Thời hạn tính từ hiện tại (giây).

    Trả về:
        Chuỗi JWT `header.payload.signature`.
    """
    header = {"alg": "HS256", "typ": "JWT"}
    payload = dict(dữ_liệu)
    now = int(time.time())
    payload["iat"] = now
    payload["exp"] = now + int(thời_hạn_giây)

    h_str = _b64url_encode(
        json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    p_str = _b64url_encode(
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    )
    message = f"{h_str}.{p_str}"
    sig = hmac.new(
        khóa_bí_mật.encode("utf-8"), message.encode("utf-8"), hashlib.sha256
    ).digest()
    return f"{message}.{_b64url_encode(sig)}"


def xác_thực_token_jwt(
    token: str, khóa_bí_mật: str
) -> tuple[bool, dict[str, Any] | None, str]:
    """
    Xác thực chữ ký, thuật toán và thời hạn của token JWT.

    Các kiểm tra bảo mật bắt buộc:
        1. Token đúng 3 phần.
        2. Header phải có `"alg": "HS256"` — từ chối mọi `alg: none` hoặc thuật toán khác
           (chống tấn công hạ cấp thuật toán).
        3. Chữ ký HMAC-SHA256 phải khớp, so sánh bằng `hmac.compare_digest`.
        4. `exp`: token hết hạn nếu `now >= exp` (chuẩn RFC 7519).
        5. `nbf`: token chưa hiệu lực nếu `now < nbf`.

    Trả về:
        `(hợp_lệ, dữ_liệu_payload, thông_báo)`.
    """
    if not khóa_bí_mật:
        return False, None, "Khóa bí mật không được để trống."

    parts = token.split(".")
    if len(parts) != 3:
        return False, None, "Định dạng token không đúng 3 phần."
    h_str, p_str, sig_str = parts

    # 1. Kiểm tra header & thuật toán TRƯỚC khi xác thực chữ ký.
    try:
        header = json.loads(_b64url_decode(h_str).decode("utf-8"))
    except Exception as exc:
        return False, None, f"Header token không hợp lệ: {exc}"
    if not isinstance(header, dict):
        return False, None, "Header token phải là một đối tượng JSON."
    if header.get("alg") != "HS256":
        return False, None, (
            "Thuật toán token không được phép: chỉ chấp nhận HS256 "
            f"(nhận được {header.get('alg')!r})."
        )

    # 2. Xác thực chữ ký HMAC-SHA256.
    message = f"{h_str}.{p_str}"
    chữ_ký_dự_kiến = hmac.new(
        khóa_bí_mật.encode("utf-8"), message.encode("utf-8"), hashlib.sha256
    ).digest()
    try:
        chữ_ký_đính_kèm = _b64url_decode(sig_str)
    except Exception as exc:
        return False, None, f"Chữ ký token không phải Base64 hợp lệ: {exc}"
    if not hmac.compare_digest(chữ_ký_đính_kèm, chữ_ký_dự_kiến):
        return False, None, "Chữ ký token không hợp lệ (sai khóa bí mật)."

    # 3. Giải mã payload.
    try:
        payload = json.loads(_b64url_decode(p_str).decode("utf-8"))
    except Exception as exc:
        return False, None, f"Không thể giải mã nội dung payload: {exc}"
    if not isinstance(payload, dict):
        return False, None, "Payload token phải là một đối tượng JSON."

    now = int(time.time())

    # 4. Kiểm tra hiệu lực `nbf` (not before).
    nbf = payload.get("nbf")
    if nbf is not None:
        try:
            if now < int(nbf):
                return False, payload, "Token chưa có hiệu lực (nbf trong tương lai)."
        except (TypeError, ValueError):
            return False, payload, "Trường nbf không phải số nguyên hợp lệ."

    # 5. Kiểm tra hạn `exp` (expiration).
    exp = payload.get("exp")
    if exp is not None:
        try:
            if now >= int(exp):
                return False, payload, "Token đã hết hạn sử dụng."
        except (TypeError, ValueError):
            return False, payload, "Trường exp không phải số nguyên hợp lệ."

    return True, payload, "Token hợp lệ."


# ---------------------------------------------------------------------------
# Tiện ích mật khẩu an toàn
# ---------------------------------------------------------------------------

def sinh_mật_khẩu_an_toàn(độ_dài: int = 16, bao_gồm_ký_tự_đặc_biệt: bool = True) -> str:
    """
    Sinh mật khẩu ngẫu nhiên có độ entropy cao bằng CSPRNG của hệ điều hành.

    Sử dụng `secrets.choice` (không phải Mersenne Twister có thể đoán trước) và
    `secrets.SystemRandom().shuffle` để xáo trộn vị trí các ký tự bắt buộc.

    Tham số:
        độ_dài                  : Tổng độ dài mật khẩu (tối thiểu 4).
        bao_gồm_ký_tự_đặc_biệt  : Có bắt buộc ít nhất một ký tự đặc biệt hay không.

    Trả lời:
        Chuỗi mật khẩu an toàn.

    Ngoại lệ:
        ValueError: Nếu độ dài nhỏ hơn số ký tự bắt buộc.
    """
    ký_tự_đặc_biệt = "!@#$%^&*()_+-=[]{}|;:,.<>?"
    alphabet = string.ascii_letters + string.digits
    if bao_gồm_ký_tự_đặc_biệt:
        alphabet += ký_tự_đặc_biệt

    bắt_buộc = [
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.digits),
    ]
    if bao_gồm_ký_tự_đặc_biệt:
        bắt_buộc.append(secrets.choice(ký_tự_đặc_biệt))

    if độ_dài < len(bắt_buộc):
        raise ValueError(
            f"Độ dài mật khẩu phải >= {len(bắt_buộc)} ký tự để bảo đảm đủ nhóm ký tự."
        )

    ký_tự = list(bắt_buộc)
    while len(ký_tự) < độ_dài:
        ký_tự.append(secrets.choice(alphabet))

    secrets.SystemRandom().shuffle(ký_tự)
    return "".join(ký_tự)


def kiểm_tra_độ_mạnh_mật_khẩu(mật_khẩu: str) -> dict[str, Any]:
    """Đánh giá độ an toàn của mật khẩu trên thang điểm 100."""
    score = 0
    góp_ý = []
    if len(mật_khẩu) >= 8:
        score += 25
    else:
        góp_ý.append("Nên dài ít nhất 8 ký tự.")
    if len(mật_khẩu) >= 12:
        score += 15

    if any(c.islower() for c in mật_khẩu):
        score += 15
    else:
        góp_ý.append("Nên có chữ cái viết thường.")

    if any(c.isupper() for c in mật_khẩu):
        score += 15
    else:
        góp_ý.append("Nên có chữ cái viết hoa.")

    if any(c.isdigit() for c in mật_khẩu):
        score += 15
    else:
        góp_ý.append("Nên có chữ số.")

    if any(c in string.punctuation for c in mật_khẩu):
        score += 15
    else:
        góp_ý.append("Nên có ký tự đặc biệt (!@#$...).")

    mức_độ = "Rất yếu"
    if score >= 80:
        mức_độ = "Rất mạnh"
    elif score >= 60:
        mức_độ = "Mạnh"
    elif score >= 40:
        mức_độ = "Trung bình"

    return {
        "điểm_số": score,
        "mức_độ": mức_độ,
        "lời_khuyên": góp_ý if góp_ý else ["Mật khẩu rất an toàn!"],
    }


__all__ = [
    "__version__",
    "SỐ_VÒNG_PBKDF2",
    "SỐ_VÒNG_PBKDF2_CŨ",
    "MÃ_HÓA_V2",
    "GIỚi_HẠN_BẢN_RÕ",
    "KÍCH_THƯỚC_SALT_NONCE",
    "KÍCH_THƯỚC_TAG",
    "KÍCH_THƯỚC_KHÓA",
    "băm_sha256",
    "băm_sha512",
    "băm_md5",
    "băm_hmac_sha256",
    "mã_hóa_chuỗi",
    "giải_mã_chuỗi",
    "crypto_backend_info",
    "mã_hóa_aead",
    "giải_mã_aead",
    "ma_hoa_aead",
    "giai_ma_aead",
    "tạo_token_jwt",
    "xác_thực_token_jwt",
    "sinh_mật_khẩu_an_toàn",
    "kiểm_tra_độ_mạnh_mật_khẩu",
]
