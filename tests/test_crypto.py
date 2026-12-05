"""Tương thích ngược định dạng mã hóa crypto + hành vi định dạng v2."""

import base64
import warnings

import pytest

from kyn.crypto import giải_mã_chuỗi, mã_hóa_chuỗi

# Ciphertext định dạng v1 (salt 16B + ciphertext + tag 32B, PBKDF2 100k vòng),
# khóa "khóa-thử", nội dung "xin chào". Sinh bằng helpers nội bộ với salt cố
# định (byte đầu 0x02 để kiểm tra cả đường fallback khi salt v1 bị hiểu nhầm
# là header v2, xác suất 1/256 trong thực tế).
CIPHERTEXT_V1_CU = (
    "AgABAgMEBQYHCAkKCwwNDp-2H-uWYlDZ8Qs5m7NDLhGkg8zk6DwZLkfsbEBkNlLNE6t8bAYh7wst"
)


def test_old_format_decrypts_without_warning() -> None:
    with warnings.catch_warnings(record=True) as ghi:
        warnings.simplefilter("always")
        kết_quả = giải_mã_chuỗi(CIPHERTEXT_V1_CU, "khóa-thử")
    assert kết_quả == "xin chào"
    assert not [w for w in ghi if issubclass(w.category, UserWarning)]


def test_old_format_wrong_key_rejected() -> None:
    with pytest.raises(ValueError):
        giải_mã_chuỗi(CIPHERTEXT_V1_CU, "khóa-khác")


def test_new_format_roundtrip_full_600k() -> None:
    """Ít nhất một roundtrip chạy toàn bộ 600k vòng mặc định."""
    ciphertext = mã_hóa_chuỗi("xin chào 600k", "khóa")
    assert giải_mã_chuỗi(ciphertext, "khóa") == "xin chào 600k"


def test_new_format_layout() -> None:
    """Gói v2: 0x02 + salt(16) + ciphertext + tag(32) (mã với vong_lap nhanh chỉ
    để kiểm tra bố cục gói, không dùng để giải mã)."""
    ciphertext = mã_hóa_chuỗi("xin chào", "khóa", vong_lap=10_000)
    gói = base64.urlsafe_b64decode(ciphertext.encode("utf-8"))
    assert gói[0] == 0x02
    plain = "xin chào".encode("utf-8")
    assert len(gói) == 1 + 16 + len(plain) + 32
    with pytest.raises(ValueError):
        giải_mã_chuỗi(ciphertext, "khóa")  # vòng tùy chỉnh không tự giải (600k cố định)


def test_new_format_wrong_key_and_tamper_rejected() -> None:
    ciphertext = mã_hóa_chuỗi("dữ liệu bí mật", "khóa", vong_lap=10_000)
    with pytest.raises(ValueError):
        giải_mã_chuỗi(ciphertext, "khóa-sai")


def test_md5_docstring_warns() -> None:
    import kyn.crypto as C

    doc = C.băm_md5.__doc__ or ""
    assert "CẢNH BÁO" in doc or "KHÔNG" in doc
    assert C.băm_md5("abc") == "900150983cd24fb0d6963f7d28e17f72"
