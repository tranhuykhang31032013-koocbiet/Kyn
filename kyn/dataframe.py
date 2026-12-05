"""
Khung Dữ Liệu Bảng Biểu (DataFrame) tiếng Việt cho Khoa học Dữ liệu trong Kyn (`kyn/dataframe.py`) — Kyn 1.0.0.

Cung cấp:
- `KhungDữLiệu`: Đối tượng bảng dữ liệu 2 chiều tương tự Pandas nhưng thuần stdlib Python.
- Nhập/xuất CSV và **JSON** (`từ_json`, `xuất_json`), lọc, sắp xếp, thống kê mô tả.
- **GroupBy** thực chiến: `nhóm_theo(cột)` với `.tổng()`, `.trung_bình()`, `.đếm()`.
- **Nối bảng** Inner / Left / Right / Outer Join theo khóa (`nối_bảng`).
- Làm sạch dữ liệu: `loại_bỏ_rỗng()` (dropna) và `điền_rỗng()` (fillna).
- Tích hợp vẽ bảng Unicode trực quan.
"""

import csv
import json
import math
import pathlib
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from ._version import BRIDGE_VERSION
from .terminal import BảngDữLiệu

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)

ĐườngDẫnTệp = str | pathlib.Path


def _là_rỗng(giá_trị: Any) -> bool:
    """Kiểm tra giá trị rỗng: None hoặc NaN (float)."""
    if giá_trị is None:
        return True
    return bool(isinstance(giá_trị, float) and math.isnan(giá_trị))


class NhómKhungDữLiệu:
    """
    Đối tượng GroupBy trung gian do :meth:`KhungDữLiệu.nhóm_theo` trả về.

    Các phương thức tổng hợp trả về một `KhungDữLiệu` mới, giữ nguyên thứ tự xuất hiện
    của các nhóm và tự động bỏ qua giá trị rỗng/NaN khi tính toán số học.
    """

    def __init__(self, khung: "KhungDữLiệu", tên_cột: str) -> None:
        if tên_cột not in khung._cột:
            raise KeyError(
                f"Không tìm thấy cột '{tên_cột}'. Các cột có sẵn: {khung.các_cột}"
            )
        self.khung = khung
        self.tên_cột = tên_cột
        self._nhóm: dict[Any, list[int]] = {}
        for i in range(khung.số_hàng):
            khóa = khung._cột[tên_cột][i]
            try:
                self._nhóm.setdefault(khóa, []).append(i)
            except TypeError:
                # Giá trị không băm được (list/dict) -> dùng biểu diễn chuỗi làm khóa.
                self._nhóm.setdefault(repr(khóa), []).append(i)
        self._các_cột_số = [
            c
            for c in khung.các_cột
            if c != tên_cột and khung._là_cột_số(khung._cột[c])
        ]

    def __len__(self) -> int:
        """Số nhóm."""
        return len(self._nhóm)

    def __iter__(self):
        """Lặp qua `(giá_trị_khóa, KhungDữLiệu_con)`."""
        for khóa, các_chỉ_số in self._nhóm.items():
            yield khóa, self.khung._lấy_hàng(các_chỉ_số)

    @property
    def các_nhóm(self) -> list[tuple[Any, "KhungDữLiệu"]]:
        """Danh sách `(khóa, khung_con)` theo thứ tự xuất hiện."""
        return list(self)

    def _tên_cột_tổng_hợp(self, tên_gốc: str) -> str:
        """Tránh trùng tên cột khi tổng hợp."""
        tên = tên_gốc
        while tên in self.khung.các_cột:
            tên = tên + "_nhóm"
        return tên

    def _tổng_hợp(
        self,
        hàm: Callable[[list[float]], float],
        tên_cột_kết_quả: str | None = None,
    ) -> "KhungDữLiệu":
        """Dựng khung dữ liệu tổng hợp theo từng nhóm."""
        tên_cột_kết_quả = tên_cột_kết_quả or self._tên_cột_tổng_hợp("giá_trị")
        dữ_liệu: dict[str, list[Any]] = {self.tên_cột: []}
        for c in self._các_cột_số:
            dữ_liệu[c] = []
        if not self._các_cột_số:
            # Không có cột số: trả về số lượng hàng của mỗi nhóm thay vì tổng vô nghĩa.
            tên_cột_kết_quả = self._tên_cột_tổng_hợp("số_lượng")
            dữ_liệu[tên_cột_kết_quả] = []

        for khóa, các_chỉ_số in self._nhóm.items():
            dữ_liệu[self.tên_cột].append(khóa)
            if not self._các_cột_số:
                dữ_liệu[tên_cột_kết_quả].append(float(len(các_chỉ_số)))
                continue
            for c in self._các_cột_số:
                giá_trị = [
                    self.khung._cột[c][i]
                    for i in các_chỉ_số
                    if not _là_rỗng(self.khung._cột[c][i])
                    and isinstance(self.khung._cột[c][i], (int, float))
                    and not isinstance(self.khung._cột[c][i], bool)
                ]
                dữ_liệu[c].append(hàm([float(v) for v in giá_trị]) if giá_trị else None)
        return KhungDữLiệu(dữ_liệu)

    def tổng(self) -> "KhungDữLiệu":
        """Tổng giá trị các cột số theo từng nhóm."""
        return self._tổng_hợp(sum, "tổng")

    def trung_bình(self) -> "KhungDữLiệu":
        """Trung bình cộng các cột số theo từng nhóm."""
        return self._tổng_hợp(
            lambda ds: sum(ds) / len(ds) if ds else 0.0,
            "trung_bình",
        )

    def đếm(self, tên_cột: str | None = None) -> "KhungDữLiệu":
        """
        Đếm số hàng (hoặc số giá trị không rỗng của `tên_cột`) theo từng nhóm.

        Trả về khung dữ liệu gồm cột khóa và cột `"số_lượng"`.
        """
        if tên_cột is not None and tên_cột not in self.khung._cột:
            raise KeyError(f"Không tìm thấy cột '{tên_cột}' để đếm.")
        tên_kết_quả = "số_lượng"
        while tên_kết_quả in self.khung.các_cột:
            tên_kết_quả += "_nhóm"
        dữ_liệu: dict[str, list[Any]] = {self.tên_cột: [], tên_kết_quả: []}
        for khóa, các_chỉ_số in self._nhóm.items():
            dữ_liệu[self.tên_cột].append(khóa)
            if tên_cột is None:
                dữ_liệu[tên_kết_quả].append(len(các_chỉ_số))
            else:
                dữ_liệu[tên_kết_quả].append(
                    sum(
                        1
                        for i in các_chỉ_số
                        if not _là_rỗng(self.khung._cột[tên_cột][i])
                    )
                )
        return KhungDữLiệu(dữ_liệu)


class KhungDữLiệu:
    """Khung dữ liệu bảng biểu 2 chiều tiếng Việt."""

    def __init__(self, dữ_liệu: dict[str, list[Any]] | None = None) -> None:
        self._cột: dict[str, list[Any]] = {}
        if dữ_liệu:
            độ_dài_chuẩn = None
            for tên_cột, giá_trị in dữ_liệu.items():
                ds = list(giá_trị)
                if độ_dài_chuẩn is None:
                    độ_dài_chuẩn = len(ds)
                elif len(ds) != độ_dài_chuẩn:
                    raise ValueError(
                        f"Cột '{tên_cột}' có độ dài {len(ds)} khác với chuẩn {độ_dài_chuẩn}."
                    )
                self._cột[str(tên_cột)] = ds

    # ─────────────────────────────────────────────────────────────────────
    # Khởi tạo từ nhiều nguồn
    # ─────────────────────────────────────────────────────────────────────

    @classmethod
    def từ_từ_điển(cls, d: dict[str, list[Any]]) -> "KhungDữLiệu":
        return cls(d)

    @classmethod
    def từ_danh_sách(cls, ds: Sequence[dict[str, Any]]) -> "KhungDữLiệu":
        """Khởi tạo từ danh sách các bản ghi từ điển."""
        if not ds:
            return cls({})
        if any(not isinstance(item, dict) for item in ds):
            raise ValueError("từ_danh_sách cần danh sách các bản ghi dạng từ điển.")
        các_cột: list[str] = []
        for item in ds:
            for khóa in item:
                if khóa not in các_cột:
                    các_cột.append(khóa)
        dữ_liệu: dict[str, list[Any]] = {c: [] for c in các_cột}
        for item in ds:
            for c in các_cột:
                dữ_liệu[c].append(item.get(c))
        return cls(dữ_liệu)

    @classmethod
    def từ_csv(cls, đường_dẫn_tệp: ĐườngDẫnTệp) -> "KhungDữLiệu":
        """Đọc tệp CSV vào KhungDữLiệu (tự động parse số khi có thể)."""
        path = pathlib.Path(đường_dẫn_tệp)
        # Không dùng errors="replace": dữ liệu hỏng phải báo lỗi thay vì
        # âm thầm thay ký tự, làm sai lệch bảng.
        with open(path, "r", encoding="utf-8", errors="strict") as f:
            reader = csv.DictReader(f)
            records = list(reader)
        dữ_liệu: dict[str, list[Any]] = {}
        if records:
            for c in records[0]:
                col_vals = []
                for r in records:
                    v = r.get(c, "")
                    try:
                        v_num = float(v)
                        if v_num.is_integer():
                            v_num = int(v_num)
                        col_vals.append(v_num)
                    except (ValueError, TypeError):
                        col_vals.append(v)
                dữ_liệu[c] = col_vals
        return cls(dữ_liệu)

    @classmethod
    def từ_json(cls, đường_dẫn_tệp: ĐườngDẫnTệp) -> "KhungDữLiệu":
        """
        Đọc tệp JSON vào KhungDữLiệu.

        Hỗ trợ ba định dạng phổ biến:
        - Danh sách bản ghi: `[{"a": 1}, {"a": 2}]`
        - Từ điển cột: `{"a": [1, 2], "b": ["x", "y"]}`
        - Bọc trong khóa `data`: `{"data": [...]}`

        Ngoại lệ:
            ValueError: Nếu JSON không có cấu trúc bảng hợp lệ.
        """
        path = pathlib.Path(đường_dẫn_tệp)
        dữ_liệu = json.loads(path.read_text(encoding="utf-8"))
        return cls.từ_đối_tượng_json(dữ_liệu)

    @classmethod
    def từ_đối_tượng_json(cls, dữ_liệu: Any) -> "KhungDữLiệu":
        """Khởi tạo KhungDữLiệu từ đối tượng Python đã `json.loads`."""
        if isinstance(dữ_liệu, list):
            if all(isinstance(item, dict) for item in dữ_liệu):
                return cls.từ_danh_sách(dữ_liệu)
            raise ValueError("Danh sách JSON phải chứa các bản ghi dạng từ điển.")
        if isinstance(dữ_liệu, dict):
            if "data" in dữ_liệu and isinstance(dữ_liệu["data"], list):
                return cls.từ_đối_tượng_json(dữ_liệu["data"])
            if not dữ_liệu:
                return cls({})
            if all(isinstance(v, (list, tuple)) for v in dữ_liệu.values()):
                return cls({str(k): list(v) for k, v in dữ_liệu.items()})
            # Một bản ghi đơn lẻ.
            return cls.từ_danh_sách([dữ_liệu])
        raise ValueError("JSON phải là danh sách bản ghi hoặc từ điển cột.")

    # ─────────────────────────────────────────────────────────────────────
    # Xuất dữ liệu
    # ─────────────────────────────────────────────────────────────────────

    def xuất_csv(self, đường_dẫn_tệp: ĐườngDẫnTệp) -> None:
        """Xuất dữ liệu ra tệp CSV UTF-8."""
        path = pathlib.Path(đường_dẫn_tệp)
        cols = self.các_cột
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            for i in range(self.số_hàng):
                row = [self._cột[c][i] for c in cols]
                writer.writerow(row)

    def xuất_json(
        self,
        đường_dẫn_tệp: ĐườngDẫnTệp,
        kiểu: str = "records",
    ) -> pathlib.Path:
        """
        Xuất dữ liệu ra tệp JSON UTF-8.

        Tham số:
            đường_dẫn_tệp : Đường dẫn tệp đích.
            kiểu          : `"records"` (danh sách bản ghi, mặc định) hoặc
                            `"columns"` (từ điển các cột).

        Trả về:
            `pathlib.Path` của tệp đã ghi.
        """
        path = pathlib.Path(đường_dẫn_tệp)
        if path.parent and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        kiểu_chuẩn = str(kiểu).strip().lower()
        if kiểu_chuẩn in ("records", "danh_sách", "ban_ghi"):
            dữ_liệu: Any = self.thành_bản_ghi()
        elif kiểu_chuẩn in ("columns", "cột", "cot"):
            dữ_liệu = {c: list(self._cột[c]) for c in self.các_cột}
        else:
            raise ValueError("Kiểu JSON chỉ hỗ trợ 'records' hoặc 'columns'.")
        try:
            text = json.dumps(dữ_liệu, ensure_ascii=False, indent=2, allow_nan=False)
        except ValueError as exc:
            raise ValueError(
                "Không thể xuất JSON vì dữ liệu chứa NaN/Infinity; "
                "hãy thay thế hoặc làm sạch trước khi xuất."
            ) from exc
        path.write_text(text + "\n", encoding="utf-8")
        return path

    def thành_bản_ghi(self) -> list[dict[str, Any]]:
        """Chuyển toàn bộ bảng thành danh sách bản ghi từ điển."""
        cols = self.các_cột
        return [
            {c: self._cột[c][i] for c in cols}
            for i in range(self.số_hàng)
        ]

    # ─────────────────────────────────────────────────────────────────────
    # Thuộc tính & truy cập
    # ─────────────────────────────────────────────────────────────────────

    @property
    def các_cột(self) -> list[str]:
        return list(self._cột.keys())

    columns = property(lambda self: self.các_cột)

    @property
    def số_hàng(self) -> int:
        if not self._cột:
            return 0
        first_col = next(iter(self._cột.values()))
        return len(first_col)

    @property
    def số_cột(self) -> int:
        return len(self._cột)

    @property
    def hình_dạng(self) -> tuple:
        return (self.số_hàng, self.số_cột)

    shape = property(lambda self: self.hình_dạng)

    def __len__(self) -> int:
        return self.số_hàng

    def __repr__(self) -> str:
        return (
            f"KhungDữLiệu({self.số_hàng} hàng x {self.số_cột} cột: "
            f"{', '.join(self.các_cột)})"
        )

    def lấy_cột(self, tên_cột: str) -> list[Any]:
        if tên_cột not in self._cột:
            raise KeyError(
                f"Không tìm thấy cột '{tên_cột}'. Các cột có sẵn: {self.các_cột}"
            )
        return list(self._cột[tên_cột])

    def __getitem__(self, tên_cột: str | Sequence[str]) -> Any:
        if isinstance(tên_cột, (list, tuple)):
            if not tên_cột:
                return KhungDữLiệu({})
            return KhungDữLiệu({str(c): self.lấy_cột(str(c)) for c in tên_cột})
        return self.lấy_cột(tên_cột)

    def __setitem__(self, tên_cột: str, dữ_liệu: Sequence[Any]) -> None:
        self.thêm_cột(tên_cột, dữ_liệu)

    def thêm_cột(self, tên_cột: str, dữ_liệu: Sequence[Any]) -> None:
        ds = list(dữ_liệu)
        if self._cột and len(ds) != self.số_hàng:
            raise ValueError(
                f"Dữ liệu cột mới có {len(ds)} hàng, không khớp {self.số_hàng} hàng của bảng."
            )
        self._cột[tên_cột] = ds

    def _lấy_hàng(self, các_chỉ_số: Iterable[int]) -> "KhungDữLiệu":
        """Tạo khung con từ danh sách chỉ số hàng."""
        chỉ_số = list(các_chỉ_số)
        return KhungDữLiệu({
            c: [self._cột[c][i] for i in chỉ_số] for c in self.các_cột
        })

    @staticmethod
    def _là_cột_số(giá_trị: Sequence[Any]) -> bool:
        """Cột được coi là số nếu có ít nhất một giá trị số và mọi giá trị khác rỗng."""
        có_số = False
        for v in giá_trị:
            if _là_rỗng(v):
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return False
            có_số = True
        return có_số

    # ─────────────────────────────────────────────────────────────────────
    # Lọc, sắp xếp, thống kê
    # ─────────────────────────────────────────────────────────────────────

    def lọc(self, hàm_điều_kiện: Callable[[dict[str, Any]], bool]) -> "KhungDữLiệu":
        """Lọc các hàng thỏa mãn hàm điều kiện."""
        cols = self.các_cột
        mới: dict[str, list[Any]] = {c: [] for c in cols}
        for i in range(self.số_hàng):
            row_dict = {c: self._cột[c][i] for c in cols}
            if hàm_điều_kiện(row_dict):
                for c in cols:
                    mới[c].append(row_dict[c])
        return KhungDữLiệu(mới)

    def sắp_xếp_theo(self, tên_cột: str, tăng_dần: bool = True) -> "KhungDữLiệu":
        """Sắp xếp toàn bộ bảng theo giá trị của một cột (giá trị rỗng xuống cuối)."""
        if tên_cột not in self._cột:
            raise KeyError(f"Không có cột '{tên_cột}'")
        cols = self.các_cột
        rows = [
            {c: self._cột[c][i] for c in cols} for i in range(self.số_hàng)
        ]

        non_null_rows = [r for r in rows if not _là_rỗng(r[tên_cột])]
        null_rows = [r for r in rows if _là_rỗng(r[tên_cột])]
        try:
            non_null_rows.sort(key=lambda r: r[tên_cột], reverse=not tăng_dần)
        except TypeError as exc:
            raise ValueError(
                f"Không thể sắp xếp cột '{tên_cột}' vì chứa các kiểu dữ liệu "
                "không so sánh được với nhau."
            ) from exc
        return KhungDữLiệu.từ_danh_sách(non_null_rows + null_rows)

    def thống_kê_mô_tả(self) -> dict[str, dict[str, float]]:
        """Tính các chỉ số thống kê (min, max, trung bình, độ lệch chuẩn) cho các cột số."""
        res: dict[str, dict[str, float]] = {}
        for c in self.các_cột:
            vals = [
                v
                for v in self._cột[c]
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and not _là_rỗng(v)
            ]
            if vals:
                n = len(vals)
                avg = sum(vals) / n
                var = sum((x - avg) ** 2 for x in vals) / (n - 1) if n > 1 else 0.0
                res[c] = {
                    "số_lượng": n,
                    "trung_bình": round(avg, 4),
                    "độ_lệch_chuẩn": round(math.sqrt(var), 4),
                    "nhỏ_nhất": min(vals),
                    "lớn_nhất": max(vals),
                }
        return res

    # ─────────────────────────────────────────────────────────────────────
    # GroupBy
    # ─────────────────────────────────────────────────────────────────────

    def nhóm_theo(self, tên_cột: str) -> NhómKhungDữLiệu:
        """
        Nhóm các hàng theo giá trị của `tên_cột`.

        Trả về đối tượng `NhómKhungDữLiệu` hỗ trợ `.tổng()`, `.trung_bình()`, `.đếm()`.

        Ví dụ::

            df.nhóm_theo("phòng_ban").tổng()
            df.nhóm_theo("phòng_ban").trung_bình()
            df.nhóm_theo("phòng_ban").đếm()
        """
        return NhómKhungDữLiệu(self, tên_cột)

    groupby = nhóm_theo

    # ─────────────────────────────────────────────────────────────────────
    # Nối bảng (Join)
    # ─────────────────────────────────────────────────────────────────────

    def nối_bảng(
        self,
        khác: "KhungDữLiệu",
        khóa: str,
        kiểu: str = "inner",
    ) -> "KhungDữLiệu":
        """
        Nối hai bảng theo một cột khóa chung.

        Tham số:
            khác : KhungDữLiệu bên phải.
            khóa : Tên cột khóa có ở cả hai bảng.
            kiểu : `"inner"` (mặc định), `"left"`, `"right"`, `"outer"` (hỗ trợ bí danh
                   tiếng Việt: `"trong"`, `"trái"`, `"phải"`, `"toàn_bộ"`).

        Trả về:
            KhungDữLiệu mới. Cột trùng tên (ngoài khóa) của bảng phải được đổi tên
            thêm hậu tố `_phải` để không ghi đè dữ liệu bảng trái.
        """
        if not isinstance(khác, KhungDữLiệu):
            raise TypeError("Đối số 'khác' phải là KhungDữLiệu.")
        if khóa not in self._cột:
            raise KeyError(f"Bảng trái không có cột khóa '{khóa}'.")
        if khóa not in khác._cột:
            raise KeyError(f"Bảng phải không có cột khóa '{khóa}'.")

        bí_danh = {
            "inner": "inner", "trong": "inner", "trong_ngoài": "inner",
            "left": "left", "trái": "left", "trai": "left",
            "right": "right", "phải": "right", "phai": "right",
            "outer": "outer", "full": "outer", "toàn_bộ": "outer",
            "toan_bo": "outer", "ngoài": "outer",
        }
        kiểu_chuẩn = bí_danh.get(str(kiểu).strip().lower())
        if kiểu_chuẩn is None:
            raise ValueError(
                "Kiểu nối chỉ hỗ trợ: inner, left, right, outer."
            )

        # Chuẩn bị tên cột phía phải, tránh trùng với bảng trái.
        cột_phải_gốc = [c for c in khác.các_cột if c != khóa]
        ánh_xạ_tên: dict[str, str] = {}
        tên_đã_dùng = set(self.các_cột)
        for c in cột_phải_gốc:
            tên = c
            if tên in tên_đã_dùng:
                tên = f"{c}_phải"
            while tên in tên_đã_dùng:
                tên = f"{tên}_phải"
            ánh_xạ_tên[c] = tên
            tên_đã_dùng.add(tên)

        các_cột_kết_quả = self.các_cột + [ánh_xạ_tên[c] for c in cột_phải_gốc]
        kết_quả: dict[str, list[Any]] = {c: [] for c in các_cột_kết_quả}

        # Chỉ mục bảng phải theo khóa (hỗ trợ khóa trùng lặp).
        chỉ_mục_phải: dict[Any, list[int]] = {}
        for j in range(khác.số_hàng):
            giá_trị_khóa = khác._cột[khóa][j]
            try:
                chỉ_mục_phải.setdefault(giá_trị_khóa, []).append(j)
            except TypeError:
                chỉ_mục_phải.setdefault(repr(giá_trị_khóa), []).append(j)

        def _tra_chỉ_mục(giá_trị: Any) -> list[int]:
            try:
                return chỉ_mục_phải.get(giá_trị, [])
            except TypeError:
                return chỉ_mục_phải.get(repr(giá_trị), [])

        đã_ghép_phải = set()

        def _thêm_hàng(i: int | None, j: int | None) -> None:
            if i is not None:
                for c in self.các_cột:
                    kết_quả[c].append(self._cột[c][i])
            else:
                # Hàng chỉ có ở bảng phải (outer join).
                for c in self.các_cột:
                    kết_quả[c].append(khác._cột[khóa][j] if c == khóa else None)
            for c in cột_phải_gốc:
                kết_quả[ánh_xạ_tên[c]].append(
                    khác._cột[c][j] if j is not None else None
                )

        for i in range(self.số_hàng):
            khóa_i = self._cột[khóa][i]
            các_j = _tra_chỉ_mục(khóa_i)
            if các_j:
                for j in các_j:
                    _thêm_hàng(i, j)
                    đã_ghép_phải.add(j)
            elif kiểu_chuẩn in ("left", "outer"):
                _thêm_hàng(i, None)

        if kiểu_chuẩn in ("right", "outer"):
            for j in range(khác.số_hàng):
                if j not in đã_ghép_phải:
                    _thêm_hàng(None, j)

        return KhungDữLiệu(kết_quả)

    join = nối_bảng

    # ─────────────────────────────────────────────────────────────────────
    # Làm sạch dữ liệu
    # ─────────────────────────────────────────────────────────────────────

    def loại_bỏ_rỗng(self, các_cột: Sequence[str] | None = None) -> "KhungDữLiệu":
        """
        Loại bỏ các hàng chứa giá trị rỗng (`None`/NaN).

        Tham số:
            các_cột : Chỉ xét rỗng trên các cột này (mặc định xét mọi cột).

        Trả về:
            KhungDữLiệu mới đã loại bỏ hàng rỗng.
        """
        cột_xét = list(các_cột) if các_cột is not None else self.các_cột
        for c in cột_xét:
            if c not in self._cột:
                raise KeyError(f"Không có cột '{c}' để kiểm tra rỗng.")
        giữ_lại: list[int] = [
            i
            for i in range(self.số_hàng)
            if all(not _là_rỗng(self._cột[c][i]) for c in cột_xét)
        ]
        return self._lấy_hàng(giữ_lại)

    dropna = loại_bỏ_rỗng

    def điền_rỗng(self, giá_trị: Any | dict[str, Any]) -> "KhungDữLiệu":
        """
        Điền giá trị rỗng (`None`/NaN) bằng giá trị thay thế.

        Tham số:
            giá_trị : Giá trị dùng chung cho mọi cột, hoặc từ điển `{tên_cột: giá_trị}`
                      để điền riêng từng cột.

        Trả về:
            KhungDữLiệu mới đã điền rỗng (không sửa bảng gốc).
        """
        if isinstance(giá_trị, dict):
            for c in giá_trị:
                if c not in self._cột:
                    raise KeyError(f"Không có cột '{c}' để điền rỗng.")
        dữ_liệu_mới: dict[str, list[Any]] = {}
        for c in self.các_cột:
            if isinstance(giá_trị, dict):
                thay_thế = giá_trị.get(c, None)
                có_thay_thế = c in giá_trị
            else:
                thay_thế = giá_trị
                có_thay_thế = True
            dữ_liệu_mới[c] = [
                (thay_thế if (có_thay_thế and _là_rỗng(v)) else v)
                for v in self._cột[c]
            ]
        return KhungDữLiệu(dữ_liệu_mới)

    fillna = điền_rỗng

    # ─────────────────────────────────────────────────────────────────────
    # Hiển thị
    # ─────────────────────────────────────────────────────────────────────

    def in_bảng(self, số_hàng_tối_đa: int = 15) -> None:
        """In bảng dữ liệu ra màn hình với giao diện Unicode đẹp mắt."""
        cols = self.các_cột
        if not cols:
            print("[KhungDữLiệu Rỗng]")
            return
        tbl = BảngDữLiệu(
            cols,
            tiêu_đề_bảng=(
                f"Khung Dữ Liệu ({self.số_hàng} hàng x {self.số_cột} cột)"
            ),
        )
        limit = min(self.số_hàng, số_hàng_tối_đa)
        for i in range(limit):
            tbl.thêm_hàng([self._cột[c][i] for c in cols])
        tbl.in_bảng()
        if self.số_hàng > limit:
            print(f"  ... và còn {self.số_hàng - limit} hàng nữa.")
