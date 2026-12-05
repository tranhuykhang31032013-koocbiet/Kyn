"""
Bộ công cụ xây dựng giao diện đồ họa cửa sổ Desktop tiếng Việt cho Kyn (`kyn/gui.py`) — Kyn 1.0.0.

Dựa trên thư viện chuẩn `tkinter` của Python:
- `ỨngDụngCửaSổ`: Cửa sổ chính của ứng dụng Desktop.
- `Nhãn`: Hiển thị văn bản hoặc hình ảnh.
- `NútBấm`: Nút bấm có gắn hàm xử lý sự kiện.
- `ÔNhập`: Ô nhập liệu 1 dòng.
- `HộpVănBản`: Ô nhập liệu nhiều dòng có thanh cuộn.
- `HộpThoại`: Hiển thị thông báo, cảnh báo, hỏi xác nhận hoặc chọn tệp.

Chế độ headless:
- Bật bằng biến môi trường `KYN_HEADLESS=1`.
- Tự động bật khi không có `DISPLAY`/`WAYLAND_DISPLAY` trên Linux, hoặc khi chạy dưới
  pytest/automation (`PYTEST_CURRENT_TEST`).
- Trong chế độ headless, mọi widget hoạt động như mô hình dữ liệu thuần Python và
  các hộp thoại KHÔNG BAO GIỜ chặn tiến trình (không gọi `input()`, không mở modal).
"""

import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

from ._version import BRIDGE_VERSION

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)


# ─────────────────────────────────────────────────────────────────────────────
# Phát hiện môi trường
# ─────────────────────────────────────────────────────────────────────────────

def _chế_độ_headless() -> bool:
    """Kiểm tra có đang chạy ở chế độ headless (không hiển thị GUI) hay không."""
    giá_trị = os.environ.get("KYN_HEADLESS", "").strip().lower()
    if giá_trị in ("1", "true", "yes", "on", "có"):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    if sys.platform.startswith("linux"):
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            return True
    return False


def _co_ho_tro_gui() -> bool:
    """Kiểm tra môi trường hiện tại có hỗ trợ hiển thị GUI hay không."""
    if _chế_độ_headless():
        return False
    try:
        import tkinter  # noqa: F401
        return True
    except Exception:
        return False


def _cho_phép_hộp_thoại() -> bool:
    """Chỉ cho phép hộp thoại modal khi thật sự có người tương tác."""
    if not _co_ho_tro_gui():
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Cửa sổ ứng dụng
# ─────────────────────────────────────────────────────────────────────────────

class ỨngDụngCửaSổ:
    """Cửa sổ ứng dụng Desktop tiếng Việt."""

    def __init__(
        self,
        tiêu_đề: str = "Ứng Dụng Kyn",
        kích_thước: str = "500x400",
        headless: bool | None = None,
    ) -> None:
        self.tiêu_đề = tiêu_đề
        self.kích_thước = kích_thước
        self.headless = _chế_độ_headless() if headless is None else bool(headless)
        self.root = None
        self._da_khoi_tao = False
        if not self.headless and _co_ho_tro_gui():
            try:
                import tkinter as tk
                self.root = tk.Tk()
                self.root.title(tiêu_đề)
                self.root.geometry(kích_thước)
                self.root.configure(bg="#1e293b")
                self._da_khoi_tao = True
            except Exception:
                self.root = None
                self._da_khoi_tao = False

    def đặt_tiêu_đề(self, tiêu_đề: str) -> None:
        self.tiêu_đề = tiêu_đề
        if self.root:
            self.root.title(tiêu_đề)

    def đặt_kích_thước(self, kích_thước: str) -> None:
        self.kích_thước = kích_thước
        if self.root:
            self.root.geometry(kích_thước)

    def chạy(self) -> None:
        """Khởi chạy vòng lặp sự kiện giao diện (Main Loop)."""
        if self.root:
            self.root.mainloop()
        else:
            print(
                f"[Kyn GUI] Đang chạy mô phỏng cửa sổ '{self.tiêu_đề}' "
                f"({self.kích_thước}) ở chế độ headless."
            )

    def cập_nhật(self) -> None:
        """Cập nhật giao diện một khung hình (dành cho kiểm thử hoặc vòng lặp tùy biến)."""
        if self.root:
            self.root.update_idletasks()
            self.root.update()

    def đóng(self) -> None:
        """Đóng và giải phóng tài nguyên cửa sổ."""
        if self.root:
            try:
                self.root.destroy()
            except Exception as exc:
                print(f"[Kyn GUI] Không hủy được cửa sổ: {exc}", file=sys.stderr)
            self.root = None
            self._da_khoi_tao = False


# ─────────────────────────────────────────────────────────────────────────────
# Widget cơ bản
# ─────────────────────────────────────────────────────────────────────────────

class Nhãn:
    """Thành phần hiển thị văn bản."""

    def __init__(
        self,
        cửa_sổ: ỨngDụngCửaSổ,
        nội_dung: str = "",
        màu_chữ: str = "#f8fafc",
        cỡ_chữ: int = 11,
    ) -> None:
        self.nội_dung = nội_dung
        self.widget = None
        if cửa_sổ.root:
            import tkinter as tk
            self.widget = tk.Label(
                cửa_sổ.root,
                text=nội_dung,
                fg=màu_chữ,
                bg="#1e293b",
                font=("Segoe UI", cỡ_chữ),
                pady=5,
            )
            self.widget.pack()

    def đặt_văn_bản(self, văn_bản: str) -> None:
        self.nội_dung = văn_bản
        if self.widget:
            self.widget.config(text=văn_bản)


class NútBấm:
    """Nút bấm tương tác trên giao diện."""

    def __init__(
        self,
        cửa_sổ: ỨngDụngCửaSổ,
        văn_bản: str = "Bấm vào đây",
        hành_động: Callable | None = None,
        màu_nền: str = "#38bdf8",
    ) -> None:
        self.văn_bản = văn_bản
        self.hành_động = hành_động
        self.widget = None
        if cửa_sổ.root:
            import tkinter as tk
            self.widget = tk.Button(
                cửa_sổ.root,
                text=văn_bản,
                command=hành_động,
                bg=màu_nền,
                fg="#0f172a",
                font=("Segoe UI", 10, "bold"),
                padx=10,
                pady=5,
                relief="flat",
                cursor="hand2",
            )
            self.widget.pack(pady=6)

    def gọi_hành_động(self) -> Any:
        """Kích hoạt hàm xử lý (hữu ích cho kiểm thử headless)."""
        if callable(self.hành_động):
            return self.hành_động()
        return None


class ÔNhập:
    """Ô nhập dữ liệu một dòng."""

    def __init__(self, cửa_sổ: ỨngDụngCửaSổ, độ_rộng: int = 30) -> None:
        self.widget = None
        self._gia_tri_gia_lap = ""
        if cửa_sổ.root:
            import tkinter as tk
            self.widget = tk.Entry(
                cửa_sổ.root,
                width=độ_rộng,
                font=("Segoe UI", 11),
                bg="#0f172a",
                fg="#f8fafc",
                insertbackground="#38bdf8",
                relief="solid",
                bd=1,
            )
            self.widget.pack(pady=5)

    def lấy_văn_bản(self) -> str:
        if self.widget:
            return self.widget.get()
        return self._gia_tri_gia_lap

    def đặt_văn_bản(self, văn_bản: str) -> None:
        self._gia_tri_gia_lap = văn_bản
        if self.widget:
            self.widget.delete(0, "end")
            self.widget.insert(0, văn_bản)

    def xóa(self) -> None:
        self._gia_tri_gia_lap = ""
        if self.widget:
            self.widget.delete(0, "end")


class HộpVănBản:
    """
    Ô nhập liệu nhiều dòng có thanh cuộn dọc.

    Trong chế độ headless, nội dung được lưu trong bộ nhớ và mọi phương thức
    `lấy_văn_bản`, `đặt_văn_bản`, `thêm_dòng`, `xóa` vẫn hoạt động đầy đủ.
    """

    def __init__(
        self,
        cửa_sổ: ỨngDụngCửaSổ,
        độ_rộng: int = 50,
        chiều_cao: int = 8,
        có_thanh_cuộn: bool = True,
    ) -> None:
        self.độ_rộng = độ_rộng
        self.chiều_cao = chiều_cao
        self.khung = None
        self.widget = None
        self.thanh_cuộn = None
        self._nội_dung_gia_lap = ""
        if cửa_sổ.root:
            import tkinter as tk
            self.khung = tk.Frame(cửa_sổ.root, bg="#1e293b")
            self.khung.pack(pady=5, fill="both", expand=True)
            if có_thanh_cuộn:
                self.thanh_cuộn = tk.Scrollbar(self.khung, orient="vertical")
                self.thanh_cuộn.pack(side="right", fill="y")
            self.widget = tk.Text(
                self.khung,
                width=độ_rộng,
                height=chiều_cao,
                font=("Consolas", 11),
                bg="#0f172a",
                fg="#f8fafc",
                insertbackground="#38bdf8",
                wrap="word",
                relief="solid",
                bd=1,
                yscrollcommand=self.thanh_cuộn.set if self.thanh_cuộn else None,
            )
            self.widget.pack(side="left", fill="both", expand=True)
            if self.thanh_cuộn:
                self.thanh_cuộn.config(command=self.widget.yview)

    def lấy_văn_bản(self) -> str:
        """Lấy toàn bộ nội dung (không kèm ký tự xuống dòng tự động cuối)."""
        if self.widget:
            return self.widget.get("1.0", "end-1c")
        return self._nội_dung_gia_lap

    def đặt_văn_bản(self, văn_bản: str) -> None:
        """Thay thế toàn bộ nội dung."""
        self._nội_dung_gia_lap = str(văn_bản)
        if self.widget:
            self.widget.delete("1.0", "end")
            self.widget.insert("1.0", văn_bản)

    def thêm_dòng(self, dòng: str) -> None:
        """Thêm một dòng mới vào cuối nội dung."""
        hiện_tại = self.lấy_văn_bản()
        mới = f"{hiện_tại}\n{dòng}" if hiện_tại else str(dòng)
        self.đặt_văn_bản(mới)
        self.cuộn_xuống_cuối()

    def chèn(self, vị_trí: str, văn_bản: str) -> None:
        """Chèn văn bản tại vị trí con trỏ Tk (ví dụ `"insert"` hoặc `"1.0"`)."""
        self._nội_dung_gia_lap = self.lấy_văn_bản() + str(văn_bản)
        if self.widget:
            self.widget.insert(vị_trí, văn_bản)

    def xóa(self) -> None:
        """Xóa toàn bộ nội dung."""
        self._nội_dung_gia_lap = ""
        if self.widget:
            self.widget.delete("1.0", "end")

    def cuộn_xuống_cuối(self) -> None:
        """Cuộn xuống cuối hộp văn bản."""
        if self.widget:
            self.widget.see("end")


# ─────────────────────────────────────────────────────────────────────────────
# Hộp thoại
# ─────────────────────────────────────────────────────────────────────────────

class HộpThoại:
    """Các hộp thoại thông báo tương tác tiêu chuẩn."""

    # Giá trị mô phỏng cho chế độ headless (có thể gán trong kiểm thử).
    tệp_mô_phỏng: str | None = None

    @staticmethod
    def thông_báo(tiêu_đề: str, nội_dung: str) -> None:
        if _cho_phép_hộp_thoại():
            try:
                from tkinter import messagebox
                messagebox.showinfo(tiêu_đề, nội_dung)
                return
            except Exception as exc:
                print(f"[Kyn GUI] Không mở được thông báo: {exc}", file=sys.stderr)
        print(f"\n💬 [THÔNG BÁO] {tiêu_đề}: {nội_dung}")

    @staticmethod
    def cảnh_báo(tiêu_đề: str, nội_dung: str) -> None:
        if _cho_phép_hộp_thoại():
            try:
                from tkinter import messagebox
                messagebox.showwarning(tiêu_đề, nội_dung)
                return
            except Exception as exc:
                print(f"[Kyn GUI] Không mở được cảnh báo: {exc}", file=sys.stderr)
        print(f"\n⚠ [CẢNH BÁO] {tiêu_đề}: {nội_dung}")

    @staticmethod
    def hỏi_đúng_sai(
        tiêu_đề: str,
        câu_hỏi: str,
        mặc_định: bool = False,
    ) -> bool:
        """
        Hỏi người dùng Đúng/Sai.

        Ở chế độ headless (CI, pytest, không có màn hình), trả về `mặc_định`
        ngay lập tức và KHÔNG BAO GIỜ gọi `input()` gây treo tiến trình.
        """
        if _cho_phép_hộp_thoại():
            try:
                from tkinter import messagebox
                return bool(messagebox.askyesno(tiêu_đề, câu_hỏi))
            except Exception as exc:
                print(
                    f"\n⚠ [HỘP THOẠI] Không mở được hộp thoại ({exc}); "
                    f"dùng mặc định: {mặc_định}",
                    file=sys.stderr,
                )
                return bool(mặc_định)
        # Không có GUI/TTY tương tác: tuyệt đối không gọi input() để tránh treo CI.
        print(
            f"\n❓ [XÁC NHẬN] {tiêu_đề}: {câu_hỏi} "
            f"(headless -> dùng mặc định: {mặc_định})"
        )
        return bool(mặc_định)

    @staticmethod
    def chọn_tệp(
        tiêu_đề: str = "Chọn tệp",
        loại_tệp: Sequence[tuple[str, str]] | None = None,
        thư_mục_ban_đầu: str | None = None,
        giá_trị_mặc_định: str | None = None,
    ) -> str | None:
        """
        Mở hộp thoại chọn tệp để đọc.

        Tham số:
            tiêu_đề            : Tiêu đề cửa sổ chọn tệp.
            loại_tệp           : Danh sách `(mô_tả, mẫu_glob)` như tkinter filetypes.
            thư_mục_ban_đầu    : Thư mục mở đầu.
            giá_trị_mặc_định   : Giá trị trả về khi chạy headless.

        Trả về:
            Đường dẫn tệp được chọn, hoặc `None` nếu huỷ/headless không có mặc định.
        """
        if _cho_phép_hộp_thoại():
            try:
                from tkinter import filedialog
                kết_quả = filedialog.askopenfilename(
                    title=tiêu_đề,
                    filetypes=list(loại_tệp) if loại_tệp else None,
                    initialdir=thư_mục_ban_đầu,
                )
                return kết_quả or None
            except Exception as exc:
                print(f"[Kyn GUI] Không mở được hộp chọn tệp: {exc}", file=sys.stderr)
        if giá_trị_mặc_định is None:
            giá_trị_mặc_định = HộpThoại.tệp_mô_phỏng
        print(
            f"\n📂 [CHỌN TỆP] {tiêu_đề} — chế độ headless, "
            f"trả về: {giá_trị_mặc_định!r}"
        )
        return giá_trị_mặc_định

    @staticmethod
    def chọn_tệp_lưu(
        tiêu_đề: str = "Lưu tệp",
        loại_tệp: Sequence[tuple[str, str]] | None = None,
        thư_mục_ban_đầu: str | None = None,
        giá_trị_mặc_định: str | None = None,
    ) -> str | None:
        """Mở hộp thoại chọn đường dẫn để lưu tệp (headless trả giá trị mặc định)."""
        if _cho_phép_hộp_thoại():
            try:
                from tkinter import filedialog
                kết_quả = filedialog.asksaveasfilename(
                    title=tiêu_đề,
                    filetypes=list(loại_tệp) if loại_tệp else None,
                    initialdir=thư_mục_ban_đầu,
                )
                return kết_quả or None
            except Exception as exc:
                print(f"[Kyn GUI] Không mở được hộp lưu tệp: {exc}", file=sys.stderr)
        if giá_trị_mặc_định is None:
            giá_trị_mặc_định = HộpThoại.tệp_mô_phỏng
        print(
            f"\n💾 [LƯU TỆP] {tiêu_đề} — chế độ headless, "
            f"trả về: {giá_trị_mặc_định!r}"
        )
        return giá_trị_mặc_định
