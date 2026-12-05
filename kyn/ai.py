"""
Cỗ máy Học máy & Mạng Nơ-ron Nhân tạo thuần tiếng Việt cho Kyn (`kyn/ai.py`) — Kyn 1.0.0.

Cung cấp:
- `LớpNơRon`: lớp liên kết đầy đủ (Dense) với hàm kích hoạt cấu hình được:
  `"sigmoid"`, `"relu"`, `"tanh"`, `"linear"`.
- `MạngNơRon`: mạng nơ-ron truyền thẳng (Multi-Layer Perceptron) thuần toán học.
- `lan_truyền_tiến` (Forward Propagation) và `lan_truyền_ngược` (Backpropagation)
  độc lập, hỗ trợ **Momentum** để hội tụ nhanh và ổn định hơn.
- Đây là **API tương thích của bridge 1.0.0**; framework mới đầy đủ nằm ở
  :mod:`kyn.ml` (Tensor/Autograd, Conv/RNN/Attention, Trainer, Classical ML).
- Huấn luyện với Gradient Descent + MSE, lưu/nạp mô hình ra tệp JSON.
- Khả năng giải quyết bài toán phi tuyến tính như cổng logic XOR và phân loại mẫu.
"""

import json
import math
import os
import pathlib
import random
import tempfile
from collections.abc import Sequence
from typing import Any

from ._version import BRIDGE_VERSION

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)

PHIÊN_BẢN_MÔ_HÌNH = "Kyn-NeuralNet-1.0"


# ─────────────────────────────────────────────────────────────────────────────
# Hàm kích hoạt & đạo hàm theo tổng tuyến tính (pre-activation)
# ─────────────────────────────────────────────────────────────────────────────

def _sigmoid(x: float) -> float:
    """Hàm Sigmoid ổn định số học: 1 / (1 + e^-x)."""
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


def _dao_ham_sigmoid(x: float) -> float:
    """Đạo hàm Sigmoid theo tổng tuyến tính z."""
    s = _sigmoid(x)
    return s * (1.0 - s)


def _relu(x: float) -> float:
    """Hàm ReLU: max(0, x)."""
    return max(0.0, x)


def _dao_ham_relu(x: float) -> float:
    """Đạo hàm ReLU theo tổng tuyến tính z."""
    return 1.0 if x > 0.0 else 0.0


def _tanh(x: float) -> float:
    """Hàm Tanh ổn định số học."""
    return math.tanh(max(-500.0, min(500.0, x)))


def _dao_ham_tanh(x: float) -> float:
    """Đạo hàm Tanh theo tổng tuyến tính z: 1 - tanh(z)^2."""
    t = _tanh(x)
    return 1.0 - t * t


def _linear(x: float) -> float:
    """Hàm kích hoạt tuyến tính (không biến đổi)."""
    return x


def _dao_ham_linear(x: float) -> float:
    """Đạo hàm hàm tuyến tính theo tổng tuyến tính z."""
    return 1.0


# Bảng đăng ký hàm kích hoạt: tên -> (hàm, đạo hàm).
_BẢNG_KÍCH_HOẠT = {
    "sigmoid": (_sigmoid, _dao_ham_sigmoid),
    "relu": (_relu, _dao_ham_relu),
    "tanh": (_tanh, _dao_ham_tanh),
    "linear": (_linear, _dao_ham_linear),
}

# Bí danh tiếng Việt và biến thể viết hoa/thường.
_BÍ_DANH_KÍCH_HOẠT = {
    "sigmoid": "sigmoid",
    "relu": "relu",
    "tanh": "tanh",
    "linear": "linear",
    "tuyến tính": "linear",
    "tuyen_tinh": "linear",
    "tuyến_tính": "linear",
    "đồng nhất": "linear",
    "dong_nhat": "linear",
    "đồng_nhất": "linear",
}


def lấy_hàm_kích_hoạt(tên: str) -> tuple[Any, Any]:
    """
    Tra cứu cặp `(hàm_kích_hoạt, hàm_đạo_hàm)` theo tên.

    Tham số:
        tên : `"sigmoid"`, `"relu"`, `"tanh"`, `"linear"` (hỗ trợ bí danh tiếng Việt).

    Trả về:
        Tuple `(hàm, đạo_hàm)`.

    Ngoại lệ:
        ValueError: Nếu tên hàm kích hoạt không được hỗ trợ.
    """
    khóa = str(tên).strip().lower()
    khóa = _BÍ_DANH_KÍCH_HOẠT.get(khóa, khóa)
    if khóa not in _BẢNG_KÍCH_HOẠT:
        hỗ_trợ = ", ".join(sorted(_BẢNG_KÍCH_HOẠT))
        raise ValueError(
            f"Hàm kích hoạt '{tên}' không được hỗ trợ. Các lựa chọn: {hỗ_trợ}."
        )
    return _BẢNG_KÍCH_HOẠT[khóa]


# ─────────────────────────────────────────────────────────────────────────────
# Lớp nơ-ron
# ─────────────────────────────────────────────────────────────────────────────

class LớpNơRon:
    """
    Một lớp nơ-ron liên kết đầy đủ (Dense Layer).

    Tham số:
        số_đầu_vào : Số chiều đầu vào của lớp.
        số_nơ_ron  : Số nơ-ron đầu ra của lớp.
        kích_hoạt  : Tên hàm kích hoạt (`"sigmoid"`, `"relu"`, `"tanh"`, `"linear"`).
    """

    def __init__(
        self,
        số_đầu_vào: int,
        số_nơ_ron: int,
        kích_hoạt: str = "sigmoid",
        *,
        _rng: random.Random | None = None,
    ) -> None:
        if số_đầu_vào <= 0 or số_nơ_ron <= 0:
            raise ValueError("Số đầu vào và số nơ-ron của lớp phải là số dương.")
        self.số_đầu_vào = int(số_đầu_vào)
        self.số_nơ_ron = int(số_nơ_ron)
        self.tên_kích_hoạt = str(kích_hoạt)
        self.hàm_kích_hoạt, self.hàm_đạo_hàm = lấy_hàm_kích_hoạt(kích_hoạt)

        # Khởi tạo trọng số theo He/Xavier rút gọn với RNG cục bộ, không
        # can thiệp vào trạng thái ``random`` toàn cục của tiến trình.
        generator = _rng or random.Random()
        self.trọng_số: list[list[float]] = [
            [
                (generator.random() * 2.0 - 1.0) * math.sqrt(2.0 / self.số_đầu_vào)
                for _ in range(self.số_nơ_ron)
            ]
            for _ in range(self.số_đầu_vào)
        ]
        self.độ_lệch: list[float] = [0.0 for _ in range(self.số_nơ_ron)]
        self.đầu_vào_gần_nhất: list[float] = []
        self.tổng_tuyến_tính: list[float] = []
        self.đầu_ra: list[float] = []

    def tính_đầu_ra(self, đầu_vào: Sequence[float]) -> list[float]:
        """Lan truyền tiến qua lớp: `a = f(W^T x + b)`."""
        if len(đầu_vào) != self.số_đầu_vào:
            raise ValueError(
                f"Lớp cần {self.số_đầu_vào} đầu vào nhưng nhận được {len(đầu_vào)}."
            )
        self.đầu_vào_gần_nhất = [float(x) for x in đầu_vào]
        self.tổng_tuyến_tính = []
        self.đầu_ra = []
        for j in range(self.số_nơ_ron):
            s = self.độ_lệch[j]
            for i in range(self.số_đầu_vào):
                s += self.đầu_vào_gần_nhất[i] * self.trọng_số[i][j]
            self.tổng_tuyến_tính.append(s)
            self.đầu_ra.append(self.hàm_kích_hoạt(s))
        return self.đầu_ra

    def đạo_hàm_theo_tổng(self, j: int) -> float:
        """Đạo hàm hàm kích hoạt của nơ-ron `j` tại tổng tuyến tính gần nhất."""
        return self.hàm_đạo_hàm(self.tổng_tuyến_tính[j])

    def xuất_trạng_thái(self) -> dict[str, Any]:
        """Chuyển trạng thái lớp thành cấu trúc JSON-friendly."""
        return {
            "so_dau_vao": self.số_đầu_vào,
            "so_no_ron": self.số_nơ_ron,
            "kich_hoat": self.tên_kích_hoạt,
            "trong_so": [list(hàng) for hàng in self.trọng_số],
            "do_lech": list(self.độ_lệch),
        }

    @classmethod
    def từ_trạng_thái(cls, dữ_liệu: dict[str, Any]) -> "LớpNơRon":
        """Khôi phục lớp từ cấu trúc JSON-friendly."""
        if not isinstance(dữ_liệu, dict):
            raise ValueError("Mỗi lớp trong tệp mô hình phải là một đối tượng JSON.")
        lớp = cls(
            int(dữ_liệu["so_dau_vao"]),
            int(dữ_liệu["so_no_ron"]),
            str(dữ_liệu.get("kich_hoat", "sigmoid")),
        )
        trọng_số = dữ_liệu.get("trong_so", [])
        if len(trọng_số) != lớp.số_đầu_vào:
            raise ValueError("Dữ liệu mô hình không khớp số đầu vào của lớp.")
        for i, hàng in enumerate(trọng_số):
            if len(hàng) != lớp.số_nơ_ron:
                raise ValueError("Dữ liệu mô hình không khớp số nơ-ron của lớp.")
            values = [float(v) for v in hàng]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Trọng số mô hình chứa NaN hoặc Inf.")
            lớp.trọng_số[i] = values
        độ_lệch = dữ_liệu.get("do_lech", [])
        if len(độ_lệch) != lớp.số_nơ_ron:
            raise ValueError("Dữ liệu mô hình không khớp độ lệch của lớp.")
        lớp.độ_lệch = [float(v) for v in độ_lệch]
        if not all(math.isfinite(v) for v in lớp.độ_lệch):
            raise ValueError("Độ lệch mô hình chứa NaN hoặc Inf.")
        return lớp


# ─────────────────────────────────────────────────────────────────────────────
# Mạng nơ-ron
# ─────────────────────────────────────────────────────────────────────────────

class MạngNơRon:
    """
    Mạng nơ-ron nhân tạo nhiều lớp (MLP) với giao diện tiếng Việt hoàn chỉnh.

    Tham số:
        cấu_trúc_các_lớp    : Ví dụ `[2, 4, 1]` (2 đầu vào, 4 nơ-ron ẩn, 1 đầu ra).
        hạt_giống           : Hạt giống khởi tạo trọng số để tái lập kết quả.
        kích_hoạt_các_lớp   : Tên hàm kích hoạt (dùng cho mọi lớp) hoặc danh sách
                              theo từng lớp. Mặc định `"sigmoid"` toàn mạng.
        kích_hoạt_đầu_ra    : Ghi đè hàm kích hoạt riêng cho lớp cuối (tuỳ chọn).
    """

    def __init__(
        self,
        cấu_trúc_các_lớp: Sequence[int],
        hạt_giống: int = 42,
        kích_hoạt_các_lớp: str | Sequence[str] | None = None,
        kích_hoạt_đầu_ra: str | None = None,
    ) -> None:
        cấu_trúc = [int(v) for v in cấu_trúc_các_lớp]
        if len(cấu_trúc) < 2 or any(v <= 0 for v in cấu_trúc):
            raise ValueError("Cấu trúc mạng phải có ít nhất 2 lớp với số nơ-ron dương.")
        self.hạt_giống = int(hạt_giống)
        self.cấu_trúc = cấu_trúc
        self.kích_hoạt_các_lớp = self._chuẩn_hóa_kích_hoạt(
            kích_hoạt_các_lớp, kích_hoạt_đầu_ra
        )
        self._khởi_tạo_lớp()
        self._vận_tốc_trọng_số: list[list[list[float]]] | None = None
        self._vận_tốc_độ_lệch: list[list[float]] | None = None

    # ── Khởi tạo & cấu hình ──────────────────────────────────────────────

    def _chuẩn_hóa_kích_hoạt(
        self,
        kích_hoạt_các_lớp: str | Sequence[str] | None,
        kích_hoạt_đầu_ra: str | None,
    ) -> list[str]:
        """Chuẩn hóa cấu hình hàm kích hoạt cho từng lớp."""
        số_lớp = len(self.cấu_trúc) - 1
        if kích_hoạt_các_lớp is None:
            danh_sách = ["sigmoid"] * số_lớp
        elif isinstance(kích_hoạt_các_lớp, str):
            danh_sách = [kích_hoạt_các_lớp] * số_lớp
        else:
            danh_sách = [str(v) for v in kích_hoạt_các_lớp]
            if len(danh_sách) != số_lớp:
                raise ValueError(
                    f"Cần {số_lớp} hàm kích hoạt (một cho mỗi lớp), "
                    f"nhưng nhận được {len(danh_sách)}."
                )
        if kích_hoạt_đầu_ra is not None:
            danh_sách[-1] = str(kích_hoạt_đầu_ra)
        # Kiểm tra sớm để báo lỗi rõ ràng.
        for tên in danh_sách:
            lấy_hàm_kích_hoạt(tên)
        return danh_sách

    def _khởi_tạo_lớp(self) -> None:
        """Tạo lại toàn bộ các lớp theo cấu trúc hiện tại."""
        generator = random.Random(self.hạt_giống)
        self.các_lớp: list[LớpNơRon] = []
        for i in range(len(self.cấu_trúc) - 1):
            self.các_lớp.append(
                LớpNơRon(
                    self.cấu_trúc[i],
                    self.cấu_trúc[i + 1],
                    self.kích_hoạt_các_lớp[i],
                    _rng=generator,
                )
            )

    # ── Lan truyền tiến ──────────────────────────────────────────────────

    def lan_truyền_tiến(self, đầu_vào: Sequence[float]) -> list[float]:
        """Thực hiện lan truyền tiến qua toàn bộ các lớp nơ-ron."""
        kết_quả = [float(x) for x in đầu_vào]
        for lớp in self.các_lớp:
            kết_quả = lớp.tính_đầu_ra(kết_quả)
        return kết_quả

    predict = lan_truyền_tiến
    dự_đoán = lan_truyền_tiến

    # ── Lan truyền ngược + Momentum ──────────────────────────────────────

    def _khởi_tạo_vận_tốc(self) -> None:
        """Khởi tạo (hoặc tái khởi tạo) bộ đệm vận tốc Momentum bằng 0."""
        self._vận_tốc_trọng_số = [
            [[0.0 for _ in range(lớp.số_nơ_ron)] for _ in range(lớp.số_đầu_vào)]
            for lớp in self.các_lớp
        ]
        self._vận_tốc_độ_lệch = [
            [0.0 for _ in range(lớp.số_nơ_ron)] for lớp in self.các_lớp
        ]

    def lan_truyền_ngược(
        self,
        đầu_vào: Sequence[float],
        kỳ_vọng: Sequence[float],
        tốc_độ_học: float = 0.5,
        động_lượng: float = 0.9,
    ) -> float:
        """
        Lan truyền tiến + lan truyền ngược, cập nhật trọng số cho MỘT mẫu dữ liệu.

        Công thức cập nhật Momentum:
            `v = động_lượng * v + tốc_độ_học * delta * đầu_vào`
            `trọng_số += v`

        Tham số:
            đầu_vào     : Vector đầu vào.
            kỳ_vọng     : Vector nhãn mục tiêu (cùng số chiều đầu ra).
            tốc_độ_học  : Hệ số học (learning rate).
            động_lượng  : Hệ số Momentum (0.0 = tắt Momentum, 0.9 = mặc định).

        Trả về:
            Sai số bình phương trung bình (MSE) của mẫu này.
        """
        if not (0.0 <= động_lượng < 1.0):
            raise ValueError("Hệ số động lượng phải nằm trong khoảng [0.0, 1.0).")
        if self._vận_tốc_trọng_số is None or self._vận_tốc_độ_lệch is None:
            self._khởi_tạo_vận_tốc()

        đầu_ra = self.lan_truyền_tiến(đầu_vào)
        mục_tiêu = [float(y) for y in kỳ_vọng]
        if len(mục_tiêu) != len(đầu_ra):
            raise ValueError(
                f"Vector kỳ vọng có {len(mục_tiêu)} phần tử nhưng đầu ra có {len(đầu_ra)}."
            )

        # 1. Gradient lớp cuối.
        lớp_cuối = self.các_lớp[-1]
        delta_cuối: list[float] = []
        mất_mát = 0.0
        for j in range(len(đầu_ra)):
            lỗi = mục_tiêu[j] - đầu_ra[j]
            mất_mát += lỗi ** 2
            delta_cuối.append(lỗi * lớp_cuối.đạo_hàm_theo_tổng(j))

        deltas: list[list[float]] = [delta_cuối]

        # 2. Lan truyền ngược qua các lớp ẩn (dùng đạo hàm riêng của từng lớp).
        for idx in range(len(self.các_lớp) - 2, -1, -1):
            lớp_hiện_tại = self.các_lớp[idx]
            lớp_sau = self.các_lớp[idx + 1]
            delta_sau = deltas[0]
            delta_mới: list[float] = []
            for i in range(lớp_hiện_tại.số_nơ_ron):
                lỗi_lan_truyền = sum(
                    delta_sau[k] * lớp_sau.trọng_số[i][k]
                    for k in range(lớp_sau.số_nơ_ron)
                )
                delta_mới.append(
                    lỗi_lan_truyền * lớp_hiện_tại.đạo_hàm_theo_tổng(i)
                )
            deltas.insert(0, delta_mới)

        # 3. Cập nhật trọng số & độ lệch với Momentum.
        assert self._vận_tốc_trọng_số is not None
        assert self._vận_tốc_độ_lệch is not None
        for idx, lớp in enumerate(self.các_lớp):
            delta = deltas[idx]
            vận_tốc_w = self._vận_tốc_trọng_số[idx]
            vận_tốc_b = self._vận_tốc_độ_lệch[idx]
            for i in range(lớp.số_đầu_vào):
                đầu_vào_i = lớp.đầu_vào_gần_nhất[i]
                for j in range(lớp.số_nơ_ron):
                    vận_tốc_w[i][j] = (
                        động_lượng * vận_tốc_w[i][j]
                        + tốc_độ_học * delta[j] * đầu_vào_i
                    )
                    lớp.trọng_số[i][j] += vận_tốc_w[i][j]
            for j in range(lớp.số_nơ_ron):
                vận_tốc_b[j] = (
                    động_lượng * vận_tốc_b[j] + tốc_độ_học * delta[j]
                )
                lớp.độ_lệch[j] += vận_tốc_b[j]

        return mất_mát / len(đầu_ra)

    def huấn_luyện_một_mẫu(
        self,
        đầu_vào: Sequence[float],
        kỳ_vọng: Sequence[float],
        tốc_độ_học: float = 0.5,
        động_lượng: float = 0.0,
    ) -> float:
        """
        Huấn luyện một mẫu (tương thích API cũ).

        Mặc định tắt Momentum để giữ hành vi Gradient Descent thuần như các phiên bản trước;
        truyền `động_lượng=0.9` để bật Momentum.
        """
        return self.lan_truyền_ngược(
            đầu_vào, kỳ_vọng, tốc_độ_học=tốc_độ_học, động_lượng=động_lượng
        )

    def huấn_luyện(
        self,
        tập_dữ_liệu: Sequence[tuple[Sequence[float], Sequence[float]]],
        số_kỷ_nguyên: int = 2000,
        tốc_độ_học: float = 0.5,
        in_tiến_trình: bool = False,
        động_lượng: float = 0.0,
    ) -> float:
        """
        Huấn luyện mạng nơ-ron qua nhiều kỷ nguyên (Epochs).

        Trả về:
            MSE trung bình của kỷ nguyên cuối.
        """
        if not tập_dữ_liệu:
            raise ValueError("Tập dữ liệu huấn luyện không được rỗng.")
        if động_lượng:
            # Làm nóng bộ đệm vận tốc đúng kích thước mạng hiện tại.
            self._khởi_tạo_vận_tốc()
        mất_mát_cuối = 0.0
        for ep in range(1, số_kỷ_nguyên + 1):
            tổng_mất_mát = 0.0
            for x, y in tập_dữ_liệu:
                tổng_mất_mát += self.lan_truyền_ngược(
                    x, y, tốc_độ_học=tốc_độ_học, động_lượng=động_lượng
                )
            mất_mát_cuối = tổng_mất_mát / len(tập_dữ_liệu)
            if in_tiến_trình and (
                ep % (số_kỷ_nguyên // 5 or 1) == 0 or ep == số_kỷ_nguyên
            ):
                print(
                    f"[Kyn AI] Kỷ nguyên {ep}/{số_kỷ_nguyên} — "
                    f"Sai số MSE: {mất_mát_cuối:.6f}"
                )
        return mất_mát_cuối

    # ── Lưu / nạp mô hình JSON ───────────────────────────────────────────

    def xuất_mô_hình(self) -> dict[str, Any]:
        """Trả về toàn bộ trạng thái mạng dưới dạng JSON-friendly."""
        return {
            "dinh_dang": PHIÊN_BẢN_MÔ_HÌNH,
            "phien_ban_kyn": __version__,
            "cau_truc": list(self.cấu_trúc),
            "kich_hoat_cac_lop": list(self.kích_hoạt_các_lớp),
            "hat_giong": self.hạt_giống,
            "cac_lop": [lớp.xuất_trạng_thái() for lớp in self.các_lớp],
        }

    def sang_mô_hình_mới(self) -> tuple[Any, list[str]]:
        """Chuyển mạng MLP cũ sang ``kyn.ml.Sequential`` để dùng autograd mới.

        Trọng số được chuyển vị từ ``(đầu_vào, nơ_ron)`` sang ``(nơ_ron, đầu_vào)``.
        Trả về ``(model_mới, danh_sách_cảnh_báo)``.
        """
        from .ml.serialization import migrate_legacy_model

        return migrate_legacy_model(self.xuất_mô_hình())

    def lưu_mô_hình(self, đường_dẫn: str | pathlib.Path) -> pathlib.Path:
        """
        Lưu toàn bộ kiến trúc, hàm kích hoạt, trọng số và độ lệch ra tệp JSON.

        Tham số:
            đường_dẫn : Đường dẫn tệp `.json` (hoặc bất kỳ tên tệp nào).

        Trả về:
            `pathlib.Path` của tệp đã ghi.
        """
        path = pathlib.Path(đường_dẫn)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        dữ_liệu = self.xuất_mô_hình()
        text = json.dumps(dữ_liệu, ensure_ascii=False, indent=2) + "\n"
        # Ghi nguyên tử: không để lại tệp mô hình nửa vời nếu tiến trình lỗi.
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent or ".")
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:  # noqa: E002  (cleanup file tam roi raise lai, ke ca KeyboardInterrupt)
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return path

    def nạp_mô_hình(self, đường_dẫn: str | pathlib.Path) -> "MạngNơRon":
        """
        Nạp mô hình từ tệp JSON do :meth:`lưu_mô_hình` tạo ra.

        Nếu kiến trúc trong tệp khác mạng hiện tại, mạng sẽ được tái cấu trúc theo tệp.

        Trả về:
            Chính đối tượng `self` để cho phép chuỗi gọi.
        """
        path = pathlib.Path(đường_dẫn)
        dữ_liệu = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(dữ_liệu, dict):
            raise TypeError("Tệp mô hình không phải đối tượng JSON hợp lệ.")
        if dữ_liệu.get("dinh_dang") != PHIÊN_BẢN_MÔ_HÌNH:
            raise ValueError(
                f"Định dạng mô hình không được hỗ trợ: {dữ_liệu.get('dinh_dang')!r}."
            )
        cấu_trúc = [int(v) for v in dữ_liệu.get("cau_truc", [])]
        if len(cấu_trúc) < 2:
            raise ValueError("Cấu trúc mô hình trong tệp không hợp lệ.")
        kích_hoạt = dữ_liệu.get("kich_hoat_cac_lop")
        if not isinstance(kích_hoạt, list) or len(kích_hoạt) != len(cấu_trúc) - 1:
            kích_hoạt = ["sigmoid"] * (len(cấu_trúc) - 1)

        self.cấu_trúc = cấu_trúc
        self.hạt_giống = int(dữ_liệu.get("hat_giong", self.hạt_giống))
        self.kích_hoạt_các_lớp = [str(v) for v in kích_hoạt]
        for tên in self.kích_hoạt_các_lớp:
            lấy_hàm_kích_hoạt(tên)

        các_lớp_dữ_liệu = dữ_liệu.get("cac_lop", [])
        if not isinstance(các_lớp_dữ_liệu, list) or len(các_lớp_dữ_liệu) != len(cấu_trúc) - 1:
            raise ValueError("Danh sách lớp trong mô hình không khớp cấu trúc.")
        self.các_lớp = [LớpNơRon.từ_trạng_thái(item) for item in các_lớp_dữ_liệu]
        self._vận_tốc_trọng_số = None
        self._vận_tốc_độ_lệch = None
        return self

    # ── Tiện ích tương thích & đánh giá ──────────────────────────────────

    @property
    def số_tham_số(self) -> int:
        """Tổng số trọng số và độ lệch của mạng."""
        return sum(
            lớp.số_đầu_vào * lớp.số_nơ_ron + lớp.số_nơ_ron for lớp in self.các_lớp
        )

    def dự_đoán_hàng_loạt(self, các_đầu_vào: Sequence[Sequence[float]]) -> list[list[float]]:
        """Dự đoán nhiều mẫu, trả về ma trận đầu ra."""
        return [self.lan_truyền_tiến(mẫu) for mẫu in các_đầu_vào]

    def đánh_giá(
        self, tập_dữ_liệu: Sequence[tuple[Sequence[float], Sequence[float]]]
    ) -> dict[str, float]:
        """Tính MSE và độ chính xác phân loại nhị phân (ngưỡng 0.5)."""
        if not tập_dữ_liệu:
            raise ValueError("Tập dữ liệu đánh giá không được rỗng.")
        tổng_mse = 0.0
        đúng = 0
        tổng = 0
        for x, y in tập_dữ_liệu:
            đầu_ra = self.lan_truyền_tiến(x)
            mục_tiêu = [float(v) for v in y]
            if len(mục_tiêu) != len(đầu_ra):
                raise ValueError("Vector nhãn không khớp số đầu ra.")
            tổng_mse += sum((a - b) ** 2 for a, b in zip(đầu_ra, mục_tiêu)) / len(đầu_ra)
            for a, b in zip(đầu_ra, mục_tiêu):
                if b in (0.0, 1.0):
                    đúng += int((a >= 0.5) == bool(b))
                    tổng += 1
        return {
            "mse": tổng_mse / len(tập_dữ_liệu),
            "độ_chính_xác": (đúng / tổng) if tổng else 0.0,
        }
