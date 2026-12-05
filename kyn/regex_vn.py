# -*- coding: utf-8 -*-
"""Thư viện Biểu thức Chính quy tiếng Việt cho Kyn (`kyn/regex_vn.py`)."""

from __future__ import annotations

import re

MẪU_EMAIL = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
MẪU_SDT_VN = r"(?:0|\+84)(?:3|5|7|8|9)[0-9]{8}"
MẪU_URL = r"https?://[^\s/$.?#].[^\s]*"
MẪU_IPV4 = r"(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)"


class BiểuThứcChínhQuy:
    """Wrapper tiếng Việt cho ``re.Pattern``."""

    def __init__(self, mẫu: str, cờ: int = 0) -> None:
        self.mẫu = mẫu
        self._pattern = re.compile(mẫu, cờ)

    def khớp(self, chuỗi: str) -> bool:
        return self._pattern.match(chuỗi) is not None

    def khớp_toàn_bộ(self, chuỗi: str) -> bool:
        return self._pattern.fullmatch(chuỗi) is not None

    def tìm_đầu_tiên(self, chuỗi: str) -> str | None:
        m = self._pattern.search(chuỗi)
        return m.group(0) if m is not None else None

    def tìm_tất_cả(self, chuỗi: str) -> list[str]:
        return self._pattern.findall(chuỗi)

    def thay_thế(self, chuỗi: str, thay_bằng: str, số_lần: int = 0) -> str:
        return self._pattern.sub(thay_bằng, chuỗi, count=số_lần)

    def tách_chuỗi(self, chuỗi: str, tối_đa: int = 0) -> list[str]:
        return self._pattern.split(chuỗi, maxsplit=tối_đa)


def khớp_mẫu(mẫu: str, chuỗi: str, cờ: int = 0) -> bool:
    return re.match(mẫu, chuỗi, cờ) is not None


def tìm_tất_cả(mẫu: str, chuỗi: str, cờ: int = 0) -> list[str]:
    return re.findall(mẫu, chuỗi, cờ)


def thay_thế_mẫu(mẫu: str, thay_bằng: str, chuỗi: str, số_lần: int = 0) -> str:
    return re.sub(mẫu, thay_bằng, chuỗi, count=số_lần)


__all__ = [
    "BiểuThứcChínhQuy",
    "MẪU_EMAIL",
    "MẪU_SDT_VN",
    "MẪU_URL",
    "MẪU_IPV4",
    "khớp_mẫu",
    "tìm_tất_cả",
    "thay_thế_mẫu",
]
