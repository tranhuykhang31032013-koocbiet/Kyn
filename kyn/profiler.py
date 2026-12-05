"""
Bộ phân tích hiệu suất Kyn (`kyn/profiler.py`) — Kyn 1.0.0.

Cung cấp công cụ đo lường hiệu suất với output tiếng Việt:
- Đo thời gian thực thi
- Đo bộ nhớ sử dụng
- Phân tích hotspot
- Báo cáo tiếng Việt
"""

import cProfile
import functools
import io
import math
import pathlib
import pstats
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

try:
    from typing import Self
except ImportError:
    try:
        from typing_extensions import Self
    except ImportError:
        from typing import Any as Self

from ._version import BRIDGE_VERSION

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)
__all__ = [
    "BáoCáoHiệuSuất",
    "PhânTíchBộNhớ",
    "PhânTíchThờiGian",
    "KynProfiler",
    "so_sánh_hiệu_suất",
    "đo_bộ_nhớ",
    "đo_thời_gian",
    "đánh_giá_độ_phức_tạp",
]

# ─────────────────────────────────────────────────────────────────────────────
# PHẦN 1: DECORATORS
# ─────────────────────────────────────────────────────────────────────────────


def đo_thời_gian(hàm=None, *, số_lần: int = 1, in_kết_quả: bool = True):
    """
    Decorator đo thời gian thực thi hàm.

    Dùng: @đo_thời_gian hoặc @đo_thời_gian(số_lần=100)

    In ra: "[Kyn] tên_hàm() — 0.0012s (trung bình 0.0012s / 1 lần)"

    Tham số:
        hàm        : Hàm cần đo (khi dùng không có tham số).
        số_lần     : Số lần chạy để lấy trung bình (mặc định 1).
        in_kết_quả : In kết quả ra stdout hay không (mặc định True).

    Trả về:
        Wrapper hàm gốc, kết quả trả về là kết quả lần chạy cuối cùng.
    """
    if not isinstance(số_lần, int) or số_lần < 1:
        raise ValueError("số_lần phải là số nguyên dương.")

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            lịch = []
            kq = None
            for _ in range(số_lần):
                t0 = time.perf_counter()
                kq = fn(*args, **kwargs)
                lịch.append(time.perf_counter() - t0)
            tổng = sum(lịch)
            tb = tổng / số_lần
            if in_kết_quả:
                if số_lần > 1:
                    sắp = sorted(lịch)
                    trong = sắp[len(sắp) // 2] if len(sắp) % 2 else (sắp[len(sắp) // 2 - 1] + sắp[len(sắp) // 2]) / 2
                    print(
                        f"[Kyn] {fn.__name__}() — {tổng:.4f}s"
                        f" (TB {tb:.4f}s / {số_lần} lần, min {min(lịch):.4f}s, median {trong:.4f}s, max {max(lịch):.4f}s)"
                    )
                else:
                    print(
                        f"[Kyn] {fn.__name__}() — {tổng:.4f}s"
                        f" (trung bình {tb:.4f}s / {số_lần} lần)"
                    )
            return kq
        return wrapper

    if hàm is not None:
        # Dùng không có tham số: @đo_thời_gian
        return decorator(hàm)
    # Dùng có tham số: @đo_thời_gian(số_lần=100)
    return decorator


def đo_bộ_nhớ(hàm: Callable) -> Callable:
    """
    Decorator đo bộ nhớ sử dụng bằng tracemalloc.

    In ra: "[Kyn] tên_hàm() — Bộ nhớ hiện tại: 1.23 MB, Đỉnh: 2.45 MB"

    Tham số:
        hàm : Hàm cần đo bộ nhớ.

    Trả về:
        Wrapper hàm gốc; kết quả trả về giữ nguyên.
    """
    @functools.wraps(hàm)
    def wrapper(*args, **kwargs):
        tracemalloc.start()
        try:
            kq = hàm(*args, **kwargs)
        finally:
            hiện_tại, đỉnh = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        mb_ht = hiện_tại / 1024 / 1024
        mb_đỉnh = đỉnh / 1024 / 1024
        print(
            f"[Kyn] {hàm.__name__}() — "
            f"Bộ nhớ hiện tại: {mb_ht:.2f} MB, Đỉnh: {mb_đỉnh:.2f} MB"
        )
        return kq
    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# PHẦN 2: CONTEXT MANAGERS
# ─────────────────────────────────────────────────────────────────────────────


class PhânTíchThờiGian:
    """
    Context manager đo thời gian một đoạn code.

    Dùng::

        with PhânTíchThờiGian("Sắp xếp dữ liệu") as pt:
            danh_sách.sort()
        print(pt.thời_gian)   # giây
        print(pt.thời_gian_ms)  # mili-giây

    Thuộc tính:
        thời_gian    : Thời gian thực thi tính bằng giây (float).
        thời_gian_ms : Thời gian thực thi tính bằng mili-giây (float).
    """

    def __init__(self, tên_tác_vụ: str = "") -> None:
        """
        Khởi tạo context manager.

        Tham số:
            tên_tác_vụ : Nhãn in ra khi kết thúc đo (mặc định rỗng).
        """
        self.tên_tác_vụ = tên_tác_vụ
        self._bắt_đầu: float = 0.0
        self._kết_thúc: float = 0.0

    def __enter__(self) -> Self:
        """Bắt đầu đếm thời gian."""
        self._bắt_đầu = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        """Dừng đếm thời gian và in kết quả nếu có tên tác vụ."""
        self._kết_thúc = time.perf_counter()
        if self.tên_tác_vụ:
            print(
                f"[Kyn] {self.tên_tác_vụ} — {self.thời_gian:.4f}s"
                f" ({self.thời_gian_ms:.2f} ms)"
            )

    @property
    def thời_gian(self) -> float:
        """Thời gian thực thi tính bằng giây."""
        return self._kết_thúc - self._bắt_đầu

    @property
    def thời_gian_ms(self) -> float:
        """Thời gian thực thi tính bằng mili-giây."""
        return self.thời_gian * 1000


class PhânTíchBộNhớ:
    """
    Context manager đo bộ nhớ một đoạn code bằng tracemalloc.

    Dùng::

        with PhânTíchBộNhớ("Khởi tạo ma trận") as pb:
            ma_trận = [[0]*1000 for _ in range(1000)]
        print(pb.bộ_nhớ_hiện_tại)  # bytes
        print(pb.bộ_nhớ_đỉnh)      # bytes

    Thuộc tính:
        bộ_nhớ_hiện_tại : Bộ nhớ hiện tại đang dùng (bytes).
        bộ_nhớ_đỉnh     : Bộ nhớ đỉnh đã dùng (bytes).
    """

    def __init__(self, tên_tác_vụ: str = "") -> None:
        """
        Khởi tạo context manager.

        Tham số:
            tên_tác_vụ : Nhãn in ra khi kết thúc đo (mặc định rỗng).
        """
        self.tên_tác_vụ = tên_tác_vụ
        self._bộ_nhớ_hiện_tại: int = 0
        self._bộ_nhớ_đỉnh: int = 0

    def __enter__(self) -> Self:
        """Bắt đầu theo dõi bộ nhớ."""
        tracemalloc.start()
        return self

    def __exit__(self, *args) -> None:
        """Dừng theo dõi bộ nhớ và in kết quả nếu có tên tác vụ."""
        self._bộ_nhớ_hiện_tại, self._bộ_nhớ_đỉnh = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        if self.tên_tác_vụ:
            mb_ht = self._bộ_nhớ_hiện_tại / 1024 / 1024
            mb_đỉnh = self._bộ_nhớ_đỉnh / 1024 / 1024
            print(
                f"[Kyn] {self.tên_tác_vụ} — "
                f"Bộ nhớ hiện tại: {mb_ht:.2f} MB, Đỉnh: {mb_đỉnh:.2f} MB"
            )

    @property
    def bộ_nhớ_hiện_tại(self) -> int:
        """Bộ nhớ hiện tại đang được cấp phát (bytes)."""
        return self._bộ_nhớ_hiện_tại

    @property
    def bộ_nhớ_đỉnh(self) -> int:
        """Bộ nhớ đỉnh đã được cấp phát trong block (bytes)."""
        return self._bộ_nhớ_đỉnh


# ─────────────────────────────────────────────────────────────────────────────
# PHẦN 3: PROFILER CHÍNH
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class BáoCáoHiệuSuất:
    """
    Báo cáo hiệu suất với output tiếng Việt.

    Thuộc tính:
        tổng_thời_gian : Tổng thời gian thực thi (giây).
        số_lời_gọi    : Tổng số lời gọi hàm được cProfile ghi nhận.
        hotspots       : Danh sách các hàm chậm nhất (tuple pstats).
        tên_tác_vụ    : Nhãn mô tả tác vụ được phân tích (tuỳ chọn).
    """

    tổng_thời_gian: float
    số_lời_gọi: int
    hotspots: list
    tên_tác_vụ: str = ""

    # ── Helpers nội bộ ───────────────────────────────────────────────────────

    @staticmethod
    def _độ_rộng_cột() -> tuple[int, int, int, int]:
        """Trả về độ rộng bốn cột của bảng hotspot."""
        return 40, 10, 12, 14

    @staticmethod
    def _dòng_ngang(ký_tự_góc_trái, ký_tự_ngăn, ký_tự_góc_phải, widths) -> str:
        """Vẽ một dòng ngang Unicode cho bảng."""
        phần = ["─" * w for w in widths]
        return ký_tự_góc_trái + ký_tự_ngăn.join(phần) + ký_tự_góc_phải

    def _bảng_hotspot(self) -> str:
        """Tạo bảng hotspot với Unicode box-drawing characters."""
        w1, w2, w3, w4 = self._độ_rộng_cột()
        dòng_trên   = self._dòng_ngang("┌", "┬", "┐", [w1, w2, w3, w4])
        dòng_giữa  = self._dòng_ngang("├", "┼", "┤", [w1, w2, w3, w4])
        dòng_dưới  = self._dòng_ngang("└", "┴", "┘", [w1, w2, w3, w4])

        def _ô(văn_bản: str, rộng: int, căn="trái") -> str:
            if căn == "phải":
                return văn_bản.rjust(rộng)
            return văn_bản.ljust(rộng)

        tiêu_đề = (
            f"│ {_ô('Hàm', w1 - 1)}"
            f"│ {_ô('Lời gọi', w2 - 1)}"
            f"│ {_ô('Thời gian', w3 - 1)}"
            f"│ {_ô('TB/lời gọi', w4 - 1)}│"
        )

        các_dòng = [dòng_trên, tiêu_đề, dòng_giữa]
        for entry in self.hotspots:
            # pstats entry: (tên_file, dòng, tên_hàm), (ncalls, ttot, cumtime, percall_tt, percall_cum)
            # Sau khi xử lý qua _trích_xuất_hotspot, mỗi phần tử là dict
            tên   = str(entry.get("tên", ""))[:w1 - 2]
            ncalls = str(entry.get("lời_gọi", 0))
            thời_g = f"{entry.get('thời_gian', 0.0):.4f}s"
            tb_lg  = f"{entry.get('tb_mỗi_lời_gọi', 0.0):.6f}s"
            dòng = (
                f"│ {_ô(tên, w1 - 1)}"
                f"│ {_ô(ncalls, w2 - 1, 'phải')}"
                f"│ {_ô(thời_g, w3 - 1, 'phải')}"
                f"│ {_ô(tb_lg, w4 - 1, 'phải')}│"
            )
            các_dòng.append(dòng)
        các_dòng.append(dòng_dưới)
        return "\n".join(các_dòng)

    def to_dict(self) -> dict:
        """Xuất báo cáo dạng dict/JSON (phục vụ công cụ tự động)."""
        return {
            "tên_tác_vụ": self.tên_tác_vụ,
            "tổng_thời_gian": self.tổng_thời_gian,
            "số_lời_gọi": self.số_lời_gọi,
            "hotspots": [
                {"tên": str(h.get("tên", "")), "lời_gọi": int(h.get("lời_gọi", 0)), "thời_gian": float(h.get("thời_gian", 0.0)), "tb_mỗi_lời_gọi": float(h.get("tb_mỗi_lời_gọi", 0.0))}
                for h in self.hotspots
            ],
        }

    def __str__(self) -> str:
        """In báo cáo đẹp bằng tiếng Việt."""
        tiêu_đề = (
            f"\n{'═' * 70}\n"
            f"  📊  BÁO CÁO HIỆU SUẤT Kyn"
            + (f" — {self.tên_tác_vụ}" if self.tên_tác_vụ else "")
            + f"\n{'═' * 70}\n"
            f"  Tổng thời gian : {self.tổng_thời_gian:.4f}s\n"
            f"  Số lời gọi    : {self.số_lời_gọi:,}\n"
            f"  Hotspots       : {len(self.hotspots)} hàm chậm nhất\n"
        )
        bảng = self._bảng_hotspot() if self.hotspots else "  (Không có dữ liệu hotspot)"
        return tiêu_đề + bảng + f"\n{'═' * 70}\n"


def _trích_xuất_hotspot(prof: cProfile.Profile, số_kq: int) -> list[dict]:
    """
    Trích xuất danh sách hotspot từ cProfile.Profile.

    Tham số:
        prof   : Đối tượng cProfile.Profile đã chạy xong.
        số_kq  : Số lượng hotspot cần lấy (theo tổng thời gian giảm dần).

    Trả về:
        Danh sách dict với các khoá: tên, lời_gọi, thời_gian, tb_mỗi_lời_gọi.
    """
    buf = io.StringIO()
    ps = pstats.Stats(prof, stream=buf).sort_stats("tottime")
    ps.print_stats(số_kq)
    kết_quả: list[dict] = []
    for (tệp, dòng, tên_hàm), stat_val in ps.stats.items():  # type: ignore[attr-defined]
        _cc, nc, tt, _ct, _callers = stat_val
        percall = (tt / nc) if nc > 0 else 0.0
        # Lưu ý tương thích Python 3.10/3.11: KHÔNG đặt dấu gạch chéo ngược
        # bên trong biểu thức f-string (PEP 701 chỉ hợp lệ từ Python 3.12).
        tên_tệp = pathlib.Path(tệp).name
        kết_quả.append({
            "tên": f"{tên_hàm} ({tên_tệp}:{dòng})",
            "lời_gọi": nc,
            "thời_gian": tt,
            "tb_mỗi_lời_gọi": percall,
        })
    kết_quả.sort(key=lambda x: x["thời_gian"], reverse=True)
    return kết_quả[:số_kq]


class KynProfiler:
    """
    Bộ phân tích hiệu suất chính với output tiếng Việt.

    Dùng::

        pf = KynProfiler()
        pf.bắt_đầu()
        # ... code cần phân tích ...
        báo_cáo = pf.dừng()
        print(báo_cáo)

    Tham số khởi tạo:
        số_kết_quả_hiển_thị : Số hotspot hiển thị trong báo cáo (mặc định 20).
    """

    def __init__(self, số_kết_quả_hiển_thị: int = 20) -> None:
        """
        Khởi tạo KynProfiler.

        Tham số:
            số_kết_quả_hiển_thị : Số hàm hotspot hiển thị trong báo cáo.
        """
        self.số_kết_quả_hiển_thị = số_kết_quả_hiển_thị
        self._profiler: cProfile.Profile = cProfile.Profile()
        self._đang_chạy: bool = False

    def bắt_đầu(self) -> None:
        """Bắt đầu phân tích hiệu suất."""
        if self._đang_chạy:
            raise RuntimeError("[Kyn] Profiler đã đang chạy. Hãy gọi dừng() trước.")
        self._profiler = cProfile.Profile()
        self._profiler.enable()
        self._đang_chạy = True

    def dừng(self) -> BáoCáoHiệuSuất:
        """
        Dừng phân tích và trả về báo cáo hiệu suất.

        Trả về:
            BáoCáoHiệuSuất chứa thông tin chi tiết.

        Ngoại lệ:
            RuntimeError: Nếu profiler chưa được bắt đầu.
        """
        if not self._đang_chạy:
            raise RuntimeError("[Kyn] Profiler chưa bắt đầu. Hãy gọi bắt_đầu() trước.")
        self._profiler.disable()
        self._đang_chạy = False
        return self._tạo_báo_cáo(self._profiler)

    def phân_tích_hàm(self, hàm: Callable, *args, **kwargs) -> BáoCáoHiệuSuất:
        """
        Phân tích hiệu suất một lần gọi hàm cụ thể.

        Tham số:
            hàm    : Hàm cần phân tích.
            *args  : Tham số vị trí truyền vào hàm.
            **kwargs : Tham số từ khoá truyền vào hàm.

        Trả về:
            BáoCáoHiệuSuất chứa thông tin chi tiết của lần gọi đó.
        """
        prof = cProfile.Profile()
        prof.enable()
        try:
            hàm(*args, **kwargs)
        finally:
            prof.disable()
        báo_cáo = self._tạo_báo_cáo(prof, tên=hàm.__name__)
        return báo_cáo

    def _tạo_báo_cáo(self, prof: cProfile.Profile, tên: str = "") -> BáoCáoHiệuSuất:
        """
        Nội bộ: tạo BáoCáoHiệuSuất từ cProfile.Profile.

        Tham số:
            prof : Đối tượng cProfile.Profile đã kết thúc.
            tên  : Nhãn tuỳ chọn cho báo cáo.

        Trả về:
            BáoCáoHiệuSuất hoàn chỉnh.
        """
        buf = io.StringIO()
        ps = pstats.Stats(prof, stream=buf)
        tổng_tt = ps.total_tt  # type: ignore[attr-defined]
        tổng_calls = ps.total_calls  # type: ignore[attr-defined]
        hotspots = _trích_xuất_hotspot(prof, self.số_kết_quả_hiển_thị)
        return BáoCáoHiệuSuất(
            tổng_thời_gian=tổng_tt,
            số_lời_gọi=tổng_calls,
            hotspots=hotspots,
            tên_tác_vụ=tên,
        )

    @staticmethod
    def _bytes_sang_mb(bytes: int) -> float:
        """Chuyển đổi bytes sang megabytes."""
        return bytes / 1024 / 1024


# ─────────────────────────────────────────────────────────────────────────────
# PHẦN 4: HÀM TIỆN ÍCH
# ─────────────────────────────────────────────────────────────────────────────


def so_sánh_hiệu_suất(*hàm_và_tên: tuple[Callable, str],
                       số_lần: int = 1000,
                       **kwargs) -> str:
    """
    So sánh hiệu suất nhiều hàm thực hiện cùng một tác vụ.

    Dùng::

        so_sánh_hiệu_suất(
            (hàm_1, "Giải pháp 1"),
            (hàm_2, "Giải pháp 2"),
            số_lần=1000
        )

    Tham số:
        *hàm_và_tên : Các tuple (hàm, tên_hiển_thị).
        số_lần      : Số lần chạy mỗi hàm để lấy trung bình (mặc định 1000).
        **kwargs    : Tham số từ khoá truyền vào mỗi hàm khi gọi.

    Trả về:
        Chuỗi bảng so sánh đẹp với Unicode box-drawing characters.
    """
    if not hàm_và_tên:
        return "[Kyn] Không có hàm nào để so sánh."

    kết_quả: list[tuple[str, float]] = []
    for hàm, tên in hàm_và_tên:
        t0 = time.perf_counter()
        for _ in range(số_lần):
            hàm(**kwargs)
        tổng = time.perf_counter() - t0
        kết_quả.append((tên, tổng / số_lần))

    kết_quả.sort(key=lambda x: x[1])
    nhanh_nhất = kết_quả[0][1] if kết_quả[0][1] > 0 else 1e-9

    w1, w2, w3 = 30, 16, 12
    def _h(s, w):
        return s.ljust(w)

    def _r(s, w):
        return s.rjust(w)
    dòng_trên  = f"┌{'─'*w1}┬{'─'*w2}┬{'─'*w3}┐"
    dòng_giữa = f"├{'─'*w1}┼{'─'*w2}┼{'─'*w3}┤"
    dòng_dưới = f"└{'─'*w1}┴{'─'*w2}┴{'─'*w3}┘"
    tiêu_đề = (
        f"│{_h(' Giải pháp', w1)}"
        f"│{_r('TB mỗi lần ', w2)}"
        f"│{_r('So nhanh nhất', w3)}│"
    )
    các_dòng = [
        f"\n[Kyn] So sánh hiệu suất — {số_lần:,} lần chạy mỗi hàm",
        dòng_trên, tiêu_đề, dòng_giữa,
    ]
    for tên, tb in kết_quả:
        tỉ_lệ = tb / nhanh_nhất
        dòng = (
            f"│{_h(' ' + tên[:w1-1], w1)}"
            f"│{_r(f'{tb*1000:.4f} ms ', w2)}"
            f"│{_r(f'x{tỉ_lệ:.2f} ', w3)}│"
        )
        các_dòng.append(dòng)
    các_dòng.append(dòng_dưới)
    return "\n".join(các_dòng)


def đánh_giá_độ_phức_tạp(
    hàm: Callable,
    kích_thước_đầu_vào: list[int],
    tạo_đầu_vào: Callable[[int], Any],
) -> str:
    """
    Thử phân tích O(n) thực nghiệm bằng cách đo thời gian với các kích thước khác nhau.

    Trả về chuỗi mô tả độ phức tạp ước tính: "O(1)", "O(log n)", "O(n)",
    "O(n log n)", "O(n²)", "O(n³)", hoặc "O(2ⁿ)".

    Tham số:
        hàm                : Hàm cần đánh giá.
        kích_thước_đầu_vào : Danh sách kích thước n (ví dụ: [100, 200, 400, 800]).
        tạo_đầu_vào        : Hàm nhận n, trả về đầu vào cho hàm cần đánh giá.

    Trả về:
        Chuỗi ký hiệu độ phức tạp ước tính.

    Lưu ý:
        Kết quả chỉ mang tính tham khảo; độ chính xác phụ thuộc dữ liệu và hệ thống.
    """
    thời_gian_đo: list[tuple[int, float]] = []
    lặp = max(1, 10 // max(kích_thước_đầu_vào, default=1) + 1)
    for n in kích_thước_đầu_vào:
        đv = tạo_đầu_vào(n)
        t0 = time.perf_counter()
        for _ in range(lặp):
            hàm(đv)
        t = (time.perf_counter() - t0) / lặp
        thời_gian_đo.append((n, t if t > 0 else 1e-12))

    if len(thời_gian_đo) < 2:
        return "O(?)"

    # Ước tính số mũ p sao cho T(n) ≈ c * n^p qua hồi quy log-log đơn giản
    tỉ_lệ_n = [
        math.log(thời_gian_đo[i][0] / thời_gian_đo[i - 1][0])
        for i in range(1, len(thời_gian_đo))
    ]
    tỉ_lệ_t = [
        math.log(thời_gian_đo[i][1] / thời_gian_đo[i - 1][1])
        for i in range(1, len(thời_gian_đo))
    ]
    p = sum(r_t / r_n for r_t, r_n in zip(tỉ_lệ_t, tỉ_lệ_n) if r_n != 0) / len(tỉ_lệ_n)

    if p < 0.1:
        return "O(1)"
    elif p < 0.6:
        return "O(log n)"
    elif p < 1.3:
        return "O(n)"
    elif p < 1.8:
        return "O(n log n)"
    elif p < 2.5:
        return "O(n²)"
    elif p < 3.5:
        return "O(n³)"
    else:
        return "O(2ⁿ)"
