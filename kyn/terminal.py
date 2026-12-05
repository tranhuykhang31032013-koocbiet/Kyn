"""
Bộ công cụ giao diện dòng lệnh thẩm mỹ cao (Cyberpunk & Pretty Terminal UI) cho Kyn (`kyn/terminal.py`).

Cung cấp:
- Màu sắc ANSI tự động tương thích Windows / Unix.
- Banner ASCII nghệ thuật Cyberpunk.
- Bảng Unicode tinh xảo (`BảngDữLiệu`).
- Thanh tiến trình thời gian thực (`ThanhTiếnTrình`).
- Các hàm in màu tiếng Việt: `in_màu`, `in_thành_công`, `in_cảnh_báo`, `in_thất_bại`.
"""

import sys
import time
from collections.abc import Sequence
from typing import Any

from ._version import BRIDGE_VERSION

# ANSI Color Codes
MAU = {
    "reset": "\033[0m",
    "đậm": "\033[1m",
    "mờ": "\033[2m",
    "gạch_chân": "\033[4m",
    "đỏ": "\033[91m",
    "xanh_lá": "\033[92m",
    "vàng": "\033[93m",
    "xanh_dương": "\033[94m",
    "tím": "\033[95m",
    "cyan": "\033[96m",
    "trắng": "\033[97m",
    "xám": "\033[90m",
    # Nền
    "nền_đỏ": "\033[41m",
    "nền_xanh": "\033[42m",
    "nền_vàng": "\033[43m",
    "nền_dương": "\033[44m",
    "nền_tím": "\033[45m",
}


def tô_màu(văn_bản: Any, màu: str = "trắng", đậm: bool = False) -> str:
    """Trả về chuỗi văn bản đã được bọc mã màu ANSI."""
    mã_màu = MAU.get(màu.lower(), "")
    mã_đậm = MAU["đậm"] if đậm else ""
    return f"{mã_đậm}{mã_màu}{văn_bản}{MAU['reset']}"


def in_màu(văn_bản: Any, màu: str = "trắng", đậm: bool = False) -> None:
    """In chuỗi có màu ra màn hình."""
    print(tô_màu(văn_bản, màu, đậm))


def in_thành_công(văn_bản: Any) -> None:
    print(f"{tô_màu('✔ [THÀNH CÔNG]', 'xanh_lá', đậm=True)} {văn_bản}")


def in_cảnh_báo(văn_bản: Any) -> None:
    print(f"{tô_màu('⚠ [CẢNH BÁO]', 'vàng', đậm=True)} {văn_bản}")


def in_thất_bại(văn_bản: Any) -> None:
    print(f"{tô_màu('✖ [THẤT BẠI]', 'đỏ', đậm=True)} {văn_bản}")


CYBERPUNK_BANNER = rf"""
  ██████╗ ██╗   ██╗██╗   ██╗███╗   ██╗     ██╗   ██╗███████╗   ██████╗
  ██╔══██╗╚██╗ ██╔╝██║   ██║████╗  ██║     ██║   ██║██╔════╝  ██╔═████╗
  ██████╔╝ ╚████╔╝ ██║   ██║██╔██╗ ██║     ██║   ██║███████╗  ██║██╔██║
  ██╔═══╝   ╚██╔╝  ╚██╗ ██╔╝██║╚██╗██║     ╚██╗ ██╔╝╚════██║  ████╔╝██║
  ██║        ██║    ╚████╔╝ ██║ ╚████║      ╚████╔╝ ███████║██╚██████╔╝
  ╚═╝        ╚═╝     ╚═══╝  ╚═╝  ╚═══╝       ╚═══╝  ╚══════╝╚═╝╚═════╝
             ★ Kyn — PYTHON TIẾNG VIỆT — PHIÊN BẢN {BRIDGE_VERSION} ★
"""


class BảngDữLiệu:
    """Vẽ bảng dữ liệu chuẩn Unicode Box-Drawing nghệ thuật."""

    def __init__(self, tiêu_đề_cột: Sequence[str], tiêu_đề_bảng: str | None = None) -> None:
        self.tiêu_đề_cột = list(tiêu_đề_cột)
        self.tiêu_đề_bảng = tiêu_đề_bảng
        self.dòng_dữ_liệu: list[list[str]] = []

    def thêm_hàng(self, hàng: Sequence[Any]) -> None:
        self.dòng_dữ_liệu.append([str(x) for x in hàng])

    def in_bảng(self) -> None:
        """In bảng với khung viền Unicode chuẩn."""
        cols = len(self.tiêu_đề_cột)
        widths = [len(h) for h in self.tiêu_đề_cột]
        for row in self.dòng_dữ_liệu:
            for i in range(min(cols, len(row))):
                widths[i] = max(widths[i], len(row[i]))

        pad = 2
        sum(widths) + (cols - 1) * 3 + pad * 2 * cols

        top = "┌" + "┬".join("─" * (w + pad * 2) for w in widths) + "┐"
        mid = "├" + "┼".join("─" * (w + pad * 2) for w in widths) + "┤"
        bot = "└" + "┴".join("─" * (w + pad * 2) for w in widths) + "┘"

        if self.tiêu_đề_bảng:
            print(f"\n{tô_màu(self.tiêu_đề_bảng, 'cyan', đậm=True)}")

        print(top)
        # In tiêu đề
        header_cells = [f"{' ' * pad}{self.tiêu_đề_cột[i]:<{widths[i]}}{' ' * pad}" for i in range(cols)]
        print("│" + "│".join(tô_màu(c, 'vàng', đậm=True) for c in header_cells) + "│")
        print(mid)

        # In dữ liệu
        for row in self.dòng_dữ_liệu:
            cells = []
            for i in range(cols):
                val = row[i] if i < len(row) else ""
                cells.append(f"{' ' * pad}{val:<{widths[i]}}{' ' * pad}")
            print("│" + "│".join(cells) + "│")
        print(bot)


class ThanhTiếnTrình:
    """Thanh tiến trình trực quan trên Terminal."""

    def __init__(self, tổng_số: int, tiêu_đề: str = "Đang xử lý", độ_dài: int = 30) -> None:
        self.tổng_số = max(1, tổng_số)
        self.tiêu_đề = tiêu_đề
        self.độ_dài = độ_dài
        self.bắt_đầu = time.perf_counter()

    def cập_nhật(self, hiện_tại: int, chú_thích: str = "") -> None:
        tỷ_lệ = min(1.0, hiện_tại / self.tổng_số)
        đã_làm = int(self.độ_dài * tỷ_lệ)
        chưa_làm = self.độ_dài - đã_làm
        bar = "█" * đã_làm + "░" * chưa_làm
        pct = tỷ_lệ * 100.0
        elapsed = time.perf_counter() - self.bắt_đầu
        tốc_độ = hiện_tại / elapsed if elapsed > 0 else 0

        line = (
            f"\r{tô_màu(self.tiêu_đề, 'cyan')}: "
            f"[{tô_màu(bar, 'xanh_lá')}] {pct:5.1f}% "
            f"({hiện_tại}/{self.tổng_số}) "
            f"{tô_màu(f'{tốc_độ:.1f} mục/s', 'mờ')} {chú_thích}"
        )
        sys.stdout.write(line)
        sys.stdout.flush()
        if hiện_tại >= self.tổng_số:
            sys.stdout.write("\n")
            sys.stdout.flush()
