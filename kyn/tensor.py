"""
Cỗ máy tính toán mảng đa chiều & Ma trận thuần tiếng Việt (Tensor & Matrix Engine) cho Kyn (`kyn/tensor.py`) — Kyn 1.0.0.

Cung cấp:
- `MảngSố`: Vector 1 chiều hỗ trợ phép toán vector, tích vô hướng, chuẩn hóa L2, min, max, mean.
- `MaTrận`: Ma trận 2 chiều hỗ trợ nạp chồng `@` (nhân ma trận), cộng, trừ, chuyển vị, định thức,
  **nghịch đảo Gauss-Jordan**, **giải hệ phương trình tuyến tính**, nhân vô hướng và đầy đủ
  toán tử hai phía (`__radd__`, `__rsub__`, `__rmul__`, `__truediv__`, `__neg__`, `__eq__`).
- Các hàm kích hoạt AI & thống kê: `sigmoid`, `relu`, `softmax`, `tích_vô_hướng`, `tạo_ma_trận_đơn_vị`.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Union

from ._version import BRIDGE_VERSION

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)

Số = int | float


def _là_số(v: Any) -> bool:
    """Kiểm tra giá trị có phải số vô hướng (int/float, bao gồm bool) hay không."""
    return isinstance(v, (int, float))


class MảngSố:
    """Vector số học 1 chiều với giao diện tiếng Việt hoàn chỉnh."""

    def __init__(self, dữ_liệu: Sequence[Số]) -> None:
        self._dữ_liệu = [float(x) for x in dữ_liệu]

    @property
    def độ_dài(self) -> int:
        return len(self._dữ_liệu)

    def __len__(self) -> int:
        return len(self._dữ_liệu)

    def __getitem__(self, idx: int) -> float:
        return self._dữ_liệu[idx]

    def __setitem__(self, idx: int, val: Số) -> None:
        self._dữ_liệu[idx] = float(val)

    def __iter__(self) -> Iterator[float]:
        return iter(self._dữ_liệu)

    def __repr__(self) -> str:
        return f"MảngSố({self._dữ_liệu})"

    def to_list(self) -> list[float]:
        return list(self._dữ_liệu)

    # ── Phép toán cộng ───────────────────────────────────────────────────

    def __add__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            return MảngSố([x + khác for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            if len(self) != len(khác):
                raise ValueError("Hai vector phải có cùng độ dài để cộng.")
            return MảngSố([a + b for a, b in zip(self._dữ_liệu, khác._dữ_liệu)])
        return NotImplemented

    def __radd__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            return MảngSố([khác + x for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            return khác.__add__(self)
        return NotImplemented

    # ── Phép toán trừ ────────────────────────────────────────────────────

    def __sub__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            return MảngSố([x - khác for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            if len(self) != len(khác):
                raise ValueError("Hai vector phải có cùng độ dài để trừ.")
            return MảngSố([a - b for a, b in zip(self._dữ_liệu, khác._dữ_liệu)])
        return NotImplemented

    def __rsub__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            return MảngSố([khác - x for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            return khác.__sub__(self)
        return NotImplemented

    # ── Phép toán nhân ───────────────────────────────────────────────────

    def __mul__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            return MảngSố([x * khác for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            if len(self) != len(khác):
                raise ValueError("Hai vector phải có cùng độ dài để nhân từng phần tử.")
            return MảngSố([a * b for a, b in zip(self._dữ_liệu, khác._dữ_liệu)])
        return NotImplemented

    def __rmul__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            return MảngSố([khác * x for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            return khác.__mul__(self)
        return NotImplemented

    # ── Phép chia ────────────────────────────────────────────────────────

    def __truediv__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            if khác == 0:
                raise ZeroDivisionError("Không thể chia vector cho 0.")
            return MảngSố([x / khác for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            if len(self) != len(khác):
                raise ValueError("Hai vector phải có cùng độ dài để chia từng phần tử.")
            if any(b == 0 for b in khác._dữ_liệu):
                raise ZeroDivisionError("Vector chia chứa phần tử bằng 0.")
            return MảngSố([a / b for a, b in zip(self._dữ_liệu, khác._dữ_liệu)])
        return NotImplemented

    def __rtruediv__(self, khác: Union["MảngSố", Số]) -> "MảngSố":
        if _là_số(khác):
            if any(x == 0 for x in self._dữ_liệu):
                raise ZeroDivisionError("Vector chứa phần tử bằng 0 ở mẫu số.")
            return MảngSố([khác / x for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            return khác.__truediv__(self)
        return NotImplemented

    # ── Phép toán một ngôi & so sánh ─────────────────────────────────────

    def __neg__(self) -> "MảngSố":
        return MảngSố([-x for x in self._dữ_liệu])

    def __pos__(self) -> "MảngSố":
        return MảngSố(list(self._dữ_liệu))

    def __abs__(self) -> "MảngSố":
        return MảngSố([abs(x) for x in self._dữ_liệu])

    def __eq__(self, khác: object) -> Any:  # type: ignore[override]
        """
        So sánh từng phần tử, trả về vector 1.0 (bằng) / 0.0 (khác).

        Đây là ngữ nghĩa vector hoá giống NumPy, không phải so sánh toàn vector.
        """
        if _là_số(khác):
            return MảngSố([1.0 if x == float(khác) else 0.0 for x in self._dữ_liệu])
        if isinstance(khác, MảngSố):
            if len(self) != len(khác):
                raise ValueError("Hai vector phải có cùng độ dài để so sánh.")
            return MảngSố([
                1.0 if a == b else 0.0
                for a, b in zip(self._dữ_liệu, khác._dữ_liệu)
            ])
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    # ── Tích vô hướng & thống kê ─────────────────────────────────────────

    def tích_vô_hướng(self, khác: "MảngSố") -> float:
        """Tính tích vô hướng (dot product) giữa hai vector."""
        if not isinstance(khác, MảngSố):
            raise TypeError("Tích vô hướng yêu cầu đối số là MảngSố.")
        if len(self) != len(khác):
            raise ValueError("Hai vector phải có cùng độ dài.")
        return sum(a * b for a, b in zip(self._dữ_liệu, khác._dữ_liệu))

    dot = tích_vô_hướng

    def __matmul__(self, khác: "MảngSố") -> float:
        """`v1 @ v2` tương đương tích vô hướng."""
        return self.tích_vô_hướng(khác)

    def tổng(self) -> float:
        return sum(self._dữ_liệu)

    def trung_bình(self) -> float:
        return sum(self._dữ_liệu) / len(self._dữ_liệu) if self._dữ_liệu else 0.0

    def độ_lệch_chuẩn(self) -> float:
        if len(self._dữ_liệu) <= 1:
            return 0.0
        m = self.trung_bình()
        var = sum((x - m) ** 2 for x in self._dữ_liệu) / (len(self._dữ_liệu) - 1)
        return math.sqrt(var)

    def nhỏ_nhất(self) -> float:
        return min(self._dữ_liệu) if self._dữ_liệu else 0.0

    def lớn_nhất(self) -> float:
        return max(self._dữ_liệu) if self._dữ_liệu else 0.0

    def chuẩn_hóa(self) -> "MảngSố":
        """Chuẩn hóa L2 (vector đơn vị độ dài 1)."""
        norm = math.sqrt(sum(x * x for x in self._dữ_liệu))
        if norm == 0:
            return MảngSố(self._dữ_liệu)
        return MảngSố([x / norm for x in self._dữ_liệu])

    def áp_dụng(self, hàm: Callable[[float], float]) -> "MảngSố":
        """Áp dụng một hàm số lên từng phần tử."""
        return MảngSố([hàm(x) for x in self._dữ_liệu])


class MaTrận:
    """Ma trận 2 chiều số học hỗ trợ các phép toán đại số tuyến tính."""

    def __init__(self, dữ_liệu: Sequence[Sequence[Số]]) -> None:
        if not dữ_liệu or not dữ_liệu[0]:
            self._dữ_liệu: list[list[float]] = []
            self.số_hàng = 0
            self.số_cột = 0
            return
        cột_đầu = len(dữ_liệu[0])
        self._dữ_liệu = [[float(v) for v in row] for row in dữ_liệu]
        for row in self._dữ_liệu:
            if len(row) != cột_đầu:
                raise ValueError("Mọi hàng trong ma trận phải có cùng số phần tử.")
        self.số_hàng = len(self._dữ_liệu)
        self.số_cột = cột_đầu

    @property
    def hình_dạng(self) -> tuple[int, int]:
        return (self.số_hàng, self.số_cột)

    shape = hình_dạng

    def __len__(self) -> int:
        return self.số_hàng

    def __iter__(self) -> Iterator[list[float]]:
        return iter(self._dữ_liệu)

    def __getitem__(self, idx: int) -> list[float]:
        return self._dữ_liệu[idx]

    def __setitem__(self, idx: int, giá_trị: Sequence[Số]) -> None:
        if len(giá_trị) != self.số_cột:
            raise ValueError("Hàng mới phải có đúng số cột của ma trận.")
        self._dữ_liệu[idx] = [float(v) for v in giá_trị]

    def __repr__(self) -> str:
        rows_str = ", ".join(str(r) for r in self._dữ_liệu)
        return f"MaTrận([{rows_str}])"

    def to_list(self) -> list[list[float]]:
        return [list(r) for r in self._dữ_liệu]

    # ── Tiện ích nội bộ ──────────────────────────────────────────────────

    def _kiểm_tra_cùng_kích_thước(self, khác: "MaTrận", phép: str) -> None:
        if self.hình_dạng != khác.hình_dạng:
            raise ValueError(
                f"Không thể {phép} hai ma trận khác kích thước: "
                f"{self.hình_dạng} vs {khác.hình_dạng}"
            )

    # ── Phép cộng ────────────────────────────────────────────────────────

    def __add__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        if _là_số(khác):
            return MaTrận([[v + khác for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            self._kiểm_tra_cùng_kích_thước(khác, "cộng")
            return MaTrận([
                [a + b for a, b in zip(r1, r2)]
                for r1, r2 in zip(self._dữ_liệu, khác._dữ_liệu)
            ])
        return NotImplemented

    def __radd__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        if _là_số(khác):
            return MaTrận([[khác + v for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            return khác.__add__(self)
        return NotImplemented

    # ── Phép trừ ─────────────────────────────────────────────────────────

    def __sub__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        if _là_số(khác):
            return MaTrận([[v - khác for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            self._kiểm_tra_cùng_kích_thước(khác, "trừ")
            return MaTrận([
                [a - b for a, b in zip(r1, r2)]
                for r1, r2 in zip(self._dữ_liệu, khác._dữ_liệu)
            ])
        return NotImplemented

    def __rsub__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        if _là_số(khác):
            return MaTrận([[khác - v for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            return khác.__sub__(self)
        return NotImplemented

    # ── Phép nhân ────────────────────────────────────────────────────────

    def __mul__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        """Nhân vô hướng (`A * 2`) hoặc nhân từng phần tử với ma trận cùng kích thước."""
        if _là_số(khác):
            return MaTrận([[v * khác for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            self._kiểm_tra_cùng_kích_thước(khác, "nhân từng phần tử")
            return MaTrận([
                [a * b for a, b in zip(r1, r2)]
                for r1, r2 in zip(self._dữ_liệu, khác._dữ_liệu)
            ])
        return NotImplemented

    def __rmul__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        if _là_số(khác):
            return MaTrận([[khác * v for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            return khác.__mul__(self)
        return NotImplemented

    # ── Phép chia ────────────────────────────────────────────────────────

    def __truediv__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        if _là_số(khác):
            if khác == 0:
                raise ZeroDivisionError("Không thể chia ma trận cho 0.")
            return MaTrận([[v / khác for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            self._kiểm_tra_cùng_kích_thước(khác, "chia từng phần tử")
            if any(b == 0 for hàng in khác._dữ_liệu for b in hàng):
                raise ZeroDivisionError("Ma trận chia chứa phần tử bằng 0.")
            return MaTrận([
                [a / b for a, b in zip(r1, r2)]
                for r1, r2 in zip(self._dữ_liệu, khác._dữ_liệu)
            ])
        return NotImplemented

    def __rtruediv__(self, khác: Union["MaTrận", Số]) -> "MaTrận":
        if _là_số(khác):
            if any(v == 0 for hàng in self._dữ_liệu for v in hàng):
                raise ZeroDivisionError("Ma trận chứa phần tử bằng 0 ở mẫu số.")
            return MaTrận([[khác / v for v in hàng] for hàng in self._dữ_liệu])
        if isinstance(khác, MaTrận):
            return khác.__truediv__(self)
        return NotImplemented

    # ── Phép toán một ngôi & so sánh ─────────────────────────────────────

    def __neg__(self) -> "MaTrận":
        return MaTrận([[-v for v in hàng] for hàng in self._dữ_liệu])

    def __pos__(self) -> "MaTrận":
        return MaTrận(self.to_list())

    def __eq__(self, khác: object) -> Any:  # type: ignore[override]
        """
        So sánh từng phần tử, trả về ma trận 1.0 (bằng) / 0.0 (khác).
        """
        if _là_số(khác):
            return MaTrận([
                [1.0 if v == float(khác) else 0.0 for v in hàng]
                for hàng in self._dữ_liệu
            ])
        if isinstance(khác, MaTrận):
            self._kiểm_tra_cùng_kích_thước(khác, "so sánh")
            return MaTrận([
                [1.0 if a == b else 0.0 for a, b in zip(r1, r2)]
                for r1, r2 in zip(self._dữ_liệu, khác._dữ_liệu)
            ])
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    # ── Nhân ma trận ─────────────────────────────────────────────────────

    def __matmul__(self, khác: Union["MaTrận", MảngSố]) -> Union["MaTrận", MảngSố]:
        """
        Phép nhân ma trận `A @ B` hoặc `MaTrận @ MảngSố` (ma trận nhân vector).
        """
        if isinstance(khác, MảngSố):
            if self.số_cột != khác.độ_dài:
                raise ValueError(
                    f"Số cột của ma trận ({self.số_cột}) phải bằng độ dài vector ({khác.độ_dài})."
                )
            kết_quả_vector = [
                sum(self._dữ_liệu[i][k] * khác[k] for k in range(self.số_cột))
                for i in range(self.số_hàng)
            ]
            return MảngSố(kết_quả_vector)

        if isinstance(khác, MaTrận):
            if self.số_cột != khác.số_hàng:
                raise ValueError(
                    f"Số cột của ma trận 1 ({self.số_cột}) phải bằng "
                    f"số hàng của ma trận 2 ({khác.số_hàng})"
                )
            kết_quả: list[list[float]] = []
            for i in range(self.số_hàng):
                hàng = []
                for j in range(khác.số_cột):
                    s = sum(
                        self._dữ_liệu[i][k] * khác._dữ_liệu[k][j]
                        for k in range(self.số_cột)
                    )
                    hàng.append(s)
                kết_quả.append(hàng)
            return MaTrận(kết_quả)

        return NotImplemented

    def chuyển_vị(self) -> "MaTrận":
        """Trả về ma trận chuyển vị (Transpose: A^T)."""
        if not self._dữ_liệu:
            return MaTrận([])
        mới = [
            [self._dữ_liệu[r][c] for r in range(self.số_hàng)]
            for c in range(self.số_cột)
        ]
        return MaTrận(mới)

    T = property(chuyển_vị)
    transpose = chuyển_vị

    # ── Định thức ────────────────────────────────────────────────────────

    def định_thức(self) -> float:
        """Tính định thức ma trận vuông (Determinant) bằng khử Gauss có chọn pivot."""
        if self.số_hàng != self.số_cột:
            raise ValueError("Chỉ ma trận vuông mới có định thức.")
        n = self.số_hàng
        if n == 0:
            return 1.0
        if n == 1:
            return self._dữ_liệu[0][0]
        if n == 2:
            return (
                self._dữ_liệu[0][0] * self._dữ_liệu[1][1]
                - self._dữ_liệu[0][1] * self._dữ_liệu[1][0]
            )

        A = [list(r) for r in self._dữ_liệu]
        det = 1.0
        for i in range(n):
            pivot = i
            for r in range(i + 1, n):
                if abs(A[r][i]) > abs(A[pivot][i]):
                    pivot = r
            if pivot != i:
                A[i], A[pivot] = A[pivot], A[i]
                det = -det
            if abs(A[i][i]) < 1e-12:
                return 0.0
            det *= A[i][i]
            for r in range(i + 1, n):
                factor = A[r][i] / A[i][i]
                if factor == 0.0:
                    continue
                for c in range(i + 1, n):
                    A[r][c] -= factor * A[i][c]
        return det

    # ── Nghịch đảo & giải hệ phương trình ────────────────────────────────

    def nghịch_đảo(self) -> "MaTrận":
        """
        Tính ma trận nghịch đảo `A^-1` bằng phương pháp khử Gauss-Jordan.

        Thuật toán:
            1. Ghép ma trận đơn vị `[A | I]`.
            2. Khử Gauss-Jordan với chọn pivot từng cột (partial pivoting).
            3. Chuẩn hóa pivot về 1 và khử các phần tử còn lại.

        Trả về:
            Ma trận nghịch đảo cùng kích thước.

        Ngoại lệ:
            ValueError: Nếu ma trận không vuông hoặc không khả nghịch (định thức ~ 0).
        """
        if self.số_hàng != self.số_cột:
            raise ValueError("Chỉ ma trận vuông mới có ma trận nghịch đảo.")
        n = self.số_hàng
        if n == 0:
            return MaTrận([])

        # Ghép [A | I]
        A: list[list[float]] = [
            list(self._dữ_liệu[i]) + [1.0 if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]

        for col in range(n):
            # Chọn pivot có trị tuyệt đối lớn nhất để ổn định số học.
            pivot = max(range(col, n), key=lambda r: abs(A[r][col]))
            if abs(A[pivot][col]) < 1e-12:
                raise ValueError("Ma trận không khả nghịch (pivot bằng 0).")
            if pivot != col:
                A[col], A[pivot] = A[pivot], A[col]

            # Chuẩn hóa hàng pivot.
            hệ_số = A[col][col]
            A[col] = [v / hệ_số for v in A[col]]

            # Khử toàn bộ các hàng khác.
            for r in range(n):
                if r == col:
                    continue
                factor = A[r][col]
                if factor == 0.0:
                    continue
                A[r] = [a - factor * b for a, b in zip(A[r], A[col])]

        return MaTrận([hàng[n:] for hàng in A])

    inverse = nghịch_đảo

    def giải_hệ_phương_trình(
        self, b: Union["MảngSố", "MaTrận", Sequence[Số], Sequence[Sequence[Số]]]
    ) -> Union["MảngSố", "MaTrận"]:
        """
        Giải hệ phương trình tuyến tính `A x = b` bằng khử Gauss-Jordan.

        Tham số:
            b : `MảngSố`, danh sách số (vector) hoặc `MaTrận` / danh sách các hàng.

        Trả về:
            `MảngSố` nếu `b` là vector; `MaTrận` nếu `b` là ma trận nhiều cột.

        Ngoại lệ:
            ValueError: Nếu kích thước không khớp hoặc hệ vô nghiệm / vô số nghiệm.
        """
        n = self.số_hàng
        if self.số_hàng != self.số_cột:
            raise ValueError("Chỉ giải được hệ phương trình với ma trận vuông.")

        trả_về_ma_trận = False
        if isinstance(b, MaTrận):
            if b.số_hàng != n:
                raise ValueError("Số hàng của b phải bằng số hàng của ma trận A.")
            ma_trận_b = [list(hàng) for hàng in b._dữ_liệu]
            trả_về_ma_trận = True
        elif isinstance(b, MảngSố):
            if b.độ_dài != n:
                raise ValueError("Độ dài vector b phải bằng số hàng của ma trận A.")
            ma_trận_b = [[v] for v in b.to_list()]
        else:
            danh_sách = list(b)
            if len(danh_sách) != n:
                raise ValueError("Số phần tử của b phải bằng số hàng của ma trận A.")
            if danh_sách and isinstance(danh_sách[0], (list, tuple)):
                ma_trận_b = [[float(v) for v in hàng] for hàng in danh_sách]  # type: ignore[arg-type]
                trả_về_ma_trận = True
            else:
                ma_trận_b = [[float(v)] for v in danh_sách]

        số_cột_b = len(ma_trận_b[0]) if ma_trận_b else 0
        A: list[list[float]] = [
            list(self._dữ_liệu[i]) + list(ma_trận_b[i]) for i in range(n)
        ]

        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(A[r][col]))
            if abs(A[pivot][col]) < 1e-12:
                raise ValueError("Hệ phương trình vô nghiệm hoặc có vô số nghiệm.")
            if pivot != col:
                A[col], A[pivot] = A[pivot], A[col]

            hệ_số = A[col][col]
            A[col] = [v / hệ_số for v in A[col]]

            for r in range(n):
                if r == col:
                    continue
                factor = A[r][col]
                if factor == 0.0:
                    continue
                A[r] = [a - factor * c for a, c in zip(A[r], A[col])]

        nghiệm = [hàng[n:n + số_cột_b] for hàng in A]
        if trả_về_ma_trận:
            return MaTrận(nghiệm)
        return MảngSố([hàng[0] for hàng in nghiệm])


# ---------------------------------------------------------------------------
# Các hàm kích hoạt AI và sinh ma trận tiện ích
# ---------------------------------------------------------------------------

def tạo_ma_trận_đơn_vị(n: int) -> MaTrận:
    """Tạo ma trận đơn vị cấp n."""
    return MaTrận([[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])


def sigmoid(x: float | MảngSố) -> float | MảngSố:
    """Hàm kích hoạt Sigmoid: 1 / (1 + e^-x)."""
    def fn(v):
        return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, v))))
    if isinstance(x, MảngSố):
        return x.áp_dụng(fn)
    return fn(float(x))


def relu(x: float | MảngSố) -> float | MảngSố:
    """Hàm kích hoạt ReLU: max(0, x)."""
    def fn(v):
        return max(0.0, v)
    if isinstance(x, MảngSố):
        return x.áp_dụng(fn)
    return fn(float(x))


def softmax(vector: MảngSố) -> MảngSố:
    """Hàm kích hoạt Softmax cho phân phối xác suất."""
    d = vector.to_list()
    m = max(d) if d else 0.0
    exp_vals = [math.exp(v - m) for v in d]
    s = sum(exp_vals)
    return MảngSố([v / s for v in exp_vals])
