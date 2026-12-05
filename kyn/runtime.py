"""
Các hàm và cấu trúc dữ liệu hỗ trợ thời gian chạy (Runtime Helpers) của Kyn (`kyn/runtime.py`).

Lưu ý về `làm_tròn_số_thực` (bí danh tương thích ngược: `tính_chuẩn`, `round_float`):
- Hàm này chỉ làm tròn số thực dấu chấm động IEEE 754 đến `digits` chữ số thập phân (mặc định 12)
  để khử sai số biểu diễn nhị phân thường gặp như `0.1 + 0.2 -> 0.3`.
- Đây KHÔNG phải là thư viện tính toán thập phân chính xác tuyệt đối; nếu cần độ chính xác
  tài chính/khoa học tùy ý, hãy sử dụng `decimal.Decimal` hoặc `fractions.Fraction`.
"""

import abc
import asyncio as _asyncio
import collections
import copy as _copy
import csv as _csv
import dataclasses
import datetime as _datetime
import functools
import hashlib as _hashlib
import importlib as _importlib
import json as _json
import logging as _logging
import math as _math
import os as _os
import pathlib as _pathlib
import random as _random
import re as _re
import sqlite3 as _sqlite3
import sys as _sys
import threading as _threading
import time as _time
import typing
import uuid as _uuid
from pathlib import Path as _Path
from typing import Any

# Lazy-loading (Phase 2): các module nặng `ai` (ML), `crypto`, `dataframe`,
# `gui`, `tensor`, `web_framework` KHÔNG được import eager ở đây nữa.
# Tầng core (transpiler/cli/cache...) import `kyn.runtime` sẽ không còn
# kéo theo toàn bộ ML/GUI/crypto. Các tên nặng được nạp lười:
# - `from kyn.runtime import MaTrận` qua `__getattr__` (PEP 562),
# - `inject_runtime_helpers()` gọi `_ensure_heavy_helpers()` khi thực thi script.
# Tương thích 100%: mọi tên công khai vẫn truy cập được như trước.
from .fixes import PYTHON_FIX_HELPERS
from .super_runtime import (
    SUPER_RUNTIME_HELPERS,
)
from .terminal import BảngDữLiệu, ThanhTiếnTrình, in_màu, tô_màu

_HEAVY_EXPORTS: dict[str, tuple[str, str]] = {
    "LớpNơRon": ("kyn.ai", "LớpNơRon"),
    "MạngNơRon": ("kyn.ai", "MạngNơRon"),
    "băm_hmac_sha256": ("kyn.crypto", "băm_hmac_sha256"),
    "băm_md5": ("kyn.crypto", "băm_md5"),
    "băm_sha256": ("kyn.crypto", "băm_sha256"),
    "băm_sha512": ("kyn.crypto", "băm_sha512"),
    "giải_mã_chuỗi": ("kyn.crypto", "giải_mã_chuỗi"),
    "kiểm_tra_độ_mạnh_mật_khẩu": ("kyn.crypto", "kiểm_tra_độ_mạnh_mật_khẩu"),
    "mã_hóa_chuỗi": ("kyn.crypto", "mã_hóa_chuỗi"),
    "sinh_mật_khẩu_an_toàn": ("kyn.crypto", "sinh_mật_khẩu_an_toàn"),
    "tạo_token_jwt": ("kyn.crypto", "tạo_token_jwt"),
    "xác_thực_token_jwt": ("kyn.crypto", "xác_thực_token_jwt"),
    "KhungDữLiệu": ("kyn.dataframe", "KhungDữLiệu"),
    "HộpThoại": ("kyn.gui", "HộpThoại"),
    "HộpVănBản": ("kyn.gui", "HộpVănBản"),
    "Nhãn": ("kyn.gui", "Nhãn"),
    "NútBấm": ("kyn.gui", "NútBấm"),
    "ÔNhập": ("kyn.gui", "ÔNhập"),
    "ỨngDụngCửaSổ": ("kyn.gui", "ỨngDụngCửaSổ"),
    "MaTrận": ("kyn.tensor", "MaTrận"),
    "MảngSố": ("kyn.tensor", "MảngSố"),
    "relu": ("kyn.tensor", "relu"),
    "sigmoid": ("kyn.tensor", "sigmoid"),
    "softmax": ("kyn.tensor", "softmax"),
    "tạo_ma_trận_đơn_vị": ("kyn.tensor", "tạo_ma_trận_đơn_vị"),
    "MáyChủWeb": ("kyn.web_framework", "MáyChủWeb"),
    "PhảnHồi": ("kyn.web_framework", "PhảnHồi"),
    "YêuCầu": ("kyn.web_framework", "YêuCầu"),
    "phản_hồi_html": ("kyn.web_framework", "phản_hồi_html"),
    "phản_hồi_json": ("kyn.web_framework", "phản_hồi_json"),
}


def __getattr__(name: str):  # PEP 562: nạp lười các tên nặng
    """Nạp lười API nặng (ai/crypto/dataframe/gui/tensor/web) khi truy cập."""
    loc = _HEAVY_EXPORTS.get(name)
    if loc is None:
        raise AttributeError(f"module 'kyn.runtime' has no attribute {name!r}")
    module_name, attr = loc
    mod = _importlib.import_module(module_name)
    value = getattr(mod, attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_HEAVY_EXPORTS))

BộĐếm = collections.Counter
TừĐiểnMặcĐịnh = collections.defaultdict
HàngĐợiHaiĐầu = collections.deque
BộGiáTrịĐặtTên = collections.namedtuple

lớp_dữ_liệu = dataclasses.dataclass
bộ_nhớ_đệm_lru = functools.lru_cache
PhươngThứcTrừuTượng = abc.abstractmethod
LớpCơSởTrừuTượng = abc.ABC

# Dạng hàm của phương thức chuỗi, dùng khi cụm tiếng Việt đứng ở vị trí cơ sở (không sau dấu chấm).
in_hoa_toàn_bộ = str.upper


def làm_tròn_số_thực(val: float, digits: int = 12) -> float | int:
    """
    Làm tròn số thực dấu chấm động IEEE 754 đến `digits` chữ số thập phân (mặc định 12)
    nhằm giảm nhiễu biểu diễn nhị phân (ví dụ `0.1 + 0.2 == 0.3`).
    Nếu phần thập phân sau khi làm tròn bằng 0 và đầu vào là số nguyên, giữ nguyên kiểu `int`.
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        rounded = round(val, digits)
        if rounded == 0.0:
            return 0.0
        return rounded
    return val


# Bí danh tiếng Anh và bí danh tương thích ngược v5.0
round_float = làm_tròn_số_thực
tính_chuẩn = làm_tròn_số_thực

RUNTIME_HELPERS: dict[str, Any] = {
    "làm_tròn_số_thực": làm_tròn_số_thực,
    "round_float": round_float,
    "tính_chuẩn": tính_chuẩn,
    "BộĐếm": BộĐếm,
    "TừĐiểnMặcĐịnh": TừĐiểnMặcĐịnh,
    "HàngĐợiHaiĐầu": HàngĐợiHaiĐầu,
    "BộGiáTrịĐặtTên": BộGiáTrịĐặtTên,
    "lớp_dữ_liệu": lớp_dữ_liệu,
    "bộ_nhớ_đệm_lru": bộ_nhớ_đệm_lru,
    "PhươngThứcTrừuTượng": PhươngThứcTrừuTượng,
    "LớpCơSởTrừuTượng": LớpCơSởTrừuTượng,
    "in_hoa_toàn_bộ": in_hoa_toàn_bộ,
}
RUNTIME_HELPERS.update(PYTHON_FIX_HELPERS)
RUNTIME_HELPERS.update(SUPER_RUNTIME_HELPERS)


# ---------------------------------------------------------------------------
# B. Aliases typing tiếng Việt
# ---------------------------------------------------------------------------
Danh_Sách = list
Từ_Điển = dict
Tập_Hợp = set
Bộ = tuple
Tùy_Chọn = typing.Optional
Hợp = typing.Union
Bất_Kỳ = typing.Any
Có_Thể_Lặp = typing.Iterable
Trình_Tạo = typing.Generator
Chuỗi_Ký_Tự = str
Số_Nguyên = int
Số_Thực = float
Giá_Trị_Logic = bool
Không_Có = type(None)
TypeVar_VN = typing.TypeVar
Giao_Thức = typing.Protocol
Chung = typing.Generic


# ---------------------------------------------------------------------------
# C. Cấu trúc dữ liệu cao cấp
# ---------------------------------------------------------------------------

class NgănXếp:
    """Ngăn xếp (Stack) LIFO với giao diện tiếng Việt."""
    def __init__(self): self._ds = []
    def đẩy(self, phần_tử): self._ds.append(phần_tử)
    def lấy(self): return self._ds.pop() if self._ds else None
    def đỉnh(self): return self._ds[-1] if self._ds else None
    def rỗng(self): return len(self._ds) == 0
    def kích_thước(self): return len(self._ds)
    def __repr__(self): return f"NgănXếp({self._ds})"
    push = đẩy
    pop = lấy
    peek = đỉnh
    is_empty = rỗng
    size = kích_thước


class HàngĐợiUT:  # Hàng đợi ưu tiên
    """Hàng đợi ưu tiên (Priority Queue) ổn định (FIFO cho cùng độ ưu tiên, không lỗi khi phần tử không so sánh được)."""
    import heapq as _hq
    def __init__(self):
        self._ds = []
        self._seq = 0
    def thêm(self, ưu_tiên, phần_tử):
        self._seq += 1
        self._hq.heappush(self._ds, (ưu_tiên, self._seq, phần_tử))
    def lấy(self):
        return self._hq.heappop(self._ds)[2] if self._ds else None
    def đỉnh(self):
        return self._ds[0][2] if self._ds else None
    def kích_thước(self):
        return len(self._ds)
    def rỗng(self):
        return len(self._ds) == 0
    def __len__(self):
        return len(self._ds)
    def __repr__(self):
        return f"HàngĐợiUT({[x[2] for x in self._ds]})"
    push = thêm
    pop = lấy
    peek = đỉnh
    size = kích_thước
    is_empty = rỗng


class ĐồThị:
    """Đồ thị (Graph) có hướng với giao diện tiếng Việt."""
    def __init__(self): self._ds = {}
    def thêm_đỉnh(self, đỉnh): self._ds.setdefault(đỉnh, [])
    def thêm_cạnh(self, từ, đến, trọng_số=1):
        self._ds.setdefault(từ, []).append((đến, trọng_số))
    def láng_giềng(self, đỉnh): return self._ds.get(đỉnh, [])
    def các_đỉnh(self): return list(self._ds.keys())
    def bfs(self, bắt_đầu):
        """Duyệt rộng BFS, trả về list đỉnh theo thứ tự thăm."""
        from collections import deque
        thăm, kết_quả = {bắt_đầu}, [bắt_đầu]
        q = deque([bắt_đầu])
        while q:
            đỉnh = q.popleft()
            for láng_giềng, _ in self._ds.get(đỉnh, []):
                if láng_giềng not in thăm:
                    thăm.add(láng_giềng)
                    kết_quả.append(láng_giềng)
                    q.append(láng_giềng)
        return kết_quả
    def dfs(self, bắt_đầu):
        """Duyệt sâu DFS, trả về list đỉnh theo thứ tự thăm."""
        thăm, kết_quả = set(), []
        def _dfs(v):
            thăm.add(v)
            kết_quả.append(v)
            for u, _ in self._ds.get(v, []):
                if u not in thăm:
                    _dfs(u)
        _dfs(bắt_đầu)
        return kết_quả
    add_node = thêm_đỉnh
    add_edge = thêm_cạnh
    neighbors = láng_giềng
    nodes = các_đỉnh


# ---------------------------------------------------------------------------
# D. Thread-safe helpers
# ---------------------------------------------------------------------------

class BiếnAnToàn:
    """Biến được bảo vệ bởi lock cho môi trường đa luồng."""
    def __init__(self, giá_trị_ban_đầu=None):
        self._giá_trị = giá_trị_ban_đầu
        self._khóa = _threading.Lock()

    @property
    def giá_trị(self):
        with self._khóa:
            return self._giá_trị

    @giá_trị.setter
    def giá_trị(self, mới):
        with self._khóa:
            self._giá_trị = mới

    def lấy(self):
        with self._khóa:
            return self._giá_trị

    def đặt(self, mới):
        with self._khóa:
            self._giá_trị = mới

    def cập_nhật(self, hàm):
        """Cập nhật giá trị bằng hàm, an toàn đa luồng."""
        with self._khóa:
            self._giá_trị = hàm(self._giá_trị)

    # Alias hai chiều tương thích với transpiler dot method
    value = giá_trị
    get = lấy
    set = đặt
    update = cập_nhật

    def __repr__(self): return f"BiếnAnToàn({self._giá_trị!r})"


class ĐồngHồBấmGiờ:
    """Đồng hồ bấm giờ đơn giản."""
    def __init__(self):
        self._bắt_đầu = None
        self._kết_thúc = None
    def bắt_đầu(self):
        self._bắt_đầu = _time.perf_counter()
        self._kết_thúc = None
        return self
    def dừng(self):
        self._kết_thúc = _time.perf_counter()
        return self
    @property
    def thời_gian(self):
        if self._bắt_đầu is None:
            return 0.0
        kết = self._kết_thúc or _time.perf_counter()
        return kết - self._bắt_đầu
    start = bắt_đầu
    stop = dừng
    elapsed = thời_gian
    def __repr__(self): return f"ĐồngHồBấmGiờ({self.thời_gian:.4f}s)"
    def __enter__(self): return self.bắt_đầu()
    def __exit__(self, *_): self.dừng()

ĐồHồBấmGiờ = ĐồngHồBấmGiờ


# ---------------------------------------------------------------------------
# E. Decorator tiện ích
# ---------------------------------------------------------------------------

def đo_thời_gian(hàm):
    """Decorator: in thời gian thực thi của hàm."""
    import functools
    import time
    @functools.wraps(hàm)
    def bọc(*args, **kwargs):
        t0 = time.perf_counter()
        kq = hàm(*args, **kwargs)
        print(f"[Kyn] {hàm.__name__} chạy trong {time.perf_counter()-t0:.4f}s")
        return kq
    return bọc


def thử_lại(số_lần=3, trễ=1.0, ngoại_lệ=(Exception,)):
    """Decorator: thử lại hàm khi gặp ngoại lệ."""
    import functools
    import time
    def decorator(hàm):
        @functools.wraps(hàm)
        def bọc(*args, **kwargs):
            for lần in range(số_lần):
                try:
                    return hàm(*args, **kwargs)
                except ngoại_lệ as e:
                    if lần == số_lần - 1:
                        raise
                    print(f"[Kyn] Thử lại {lần+1}/{số_lần} sau {trễ}s: {e}")
                    time.sleep(trễ)
        return bọc
    return decorator


def ghi_nhớ(hàm):
    """Decorator: ghi nhớ kết quả (memoize) không dùng lru_cache."""
    import functools
    bộ_nhớ = {}
    @functools.wraps(hàm)
    def bọc(*args):
        if args not in bộ_nhớ:
            bộ_nhớ[args] = hàm(*args)
        return bộ_nhớ[args]
    bọc.xóa_bộ_nhớ = bộ_nhớ.clear
    return bọc


# ---------------------------------------------------------------------------
# G. Thuật toán và công cụ toán học tối ưu
# ---------------------------------------------------------------------------

ước_chung_lớn_nhất = _math.gcd
bội_chung_nhỏ_nhất = _math.lcm
giai_thừa = _math.factorial
tổ_hợp = _math.comb
chỉnh_hợp = _math.perm


def kiểm_tra_nguyên_tố(n: int) -> bool:
    """Kiểm tra số nguyên tố bằng thuật toán 6k +/- 1 tối ưu."""
    if not isinstance(n, int) or n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def tìm_kiếm_nhị_phân(dãy: typing.Sequence[Any], giá_trị: Any) -> int:
    """Tìm kiếm nhị phân trên dãy đã sắp xếp, trả về chỉ mục hoặc -1."""
    import bisect
    idx = bisect.bisect_left(dãy, giá_trị)
    if idx < len(dãy) and dãy[idx] == giá_trị:
        return idx
    return -1


def sắp_xếp_nhanh(dãy: typing.Iterable[Any]) -> list:
    """Thuật toán QuickSort tiếng Việt."""
    items = list(dãy)
    if len(items) <= 1:
        return items
    pivot = items[len(items) // 2]
    left = [x for x in items if x < pivot]
    mid = [x for x in items if x == pivot]
    right = [x for x in items if x > pivot]
    return sắp_xếp_nhanh(left) + mid + sắp_xếp_nhanh(right)


def fibonacci(n: int) -> int:
    """Tính số Fibonacci thứ n (O(n) thời gian, O(1) không gian)."""
    if n <= 0:
        return 0
    if n == 1:
        return 1
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b


# ---------------------------------------------------------------------------
# H. Khung kiểm thử tích hợp tiếng Việt
# ---------------------------------------------------------------------------

def khẳng_định_bằng(thực_tế: Any, kỳ_vọng: Any, thông_báo: str = "") -> None:
    """Khẳng định hai giá trị bằng nhau."""
    msg = thông_báo or f"Kỳ vọng {kỳ_vọng!r} nhưng thực tế nhận được {thực_tế!r}"
    assert thực_tế == kỳ_vọng, msg


def khẳng_định_đúng(biểu_thức: Any, thông_báo: str = "") -> None:
    """Khẳng định biểu thức là đúng (True)."""
    assert bool(biểu_thức), thông_báo or f"Biểu thức {biểu_thức!r} không phải True"


def khẳng_định_sai(biểu_thức: Any, thông_báo: str = "") -> None:
    """Khẳng định biểu thức là sai (False)."""
    assert not bool(biểu_thức), thông_báo or f"Biểu thức {biểu_thức!r} không phải False"


def khẳng_định_ném_lỗi(loại_lỗi: type, hàm: typing.Callable, *args: Any, **kwargs: Any) -> None:
    """Khẳng định lời gọi hàm sẽ ném ra ngoại lệ chỉ định."""
    try:
        hàm(*args, **kwargs)
    except loại_lỗi:
        return
    except Exception as exc:
        raise AssertionError(
            f"Kỳ vọng ném {loại_lỗi.__name__} nhưng lại ném {type(exc).__name__}: {exc}"
        )
    raise AssertionError(f"Kỳ vọng ném {loại_lỗi.__name__} nhưng hàm chạy không có lỗi.")


class BộKiểmThử:
    """Bộ kiểm thử độc lập cho các tệp mã nguồn Kyn."""

    def __init__(self, tên: str = "Bộ Kiểm Thử Kyn") -> None:
        self.tên = tên
        self.danh_sách_kiểm_thử: list = []

    def thêm(self, hàm_kiểm_thử: typing.Callable) -> None:
        self.danh_sách_kiểm_thử.append(hàm_kiểm_thử)

    def chạy(self) -> bool:
        thành_công = 0
        thất_bại = 0
        print(f"\n🚀 Đang chạy {self.tên} ({len(self.danh_sách_kiểm_thử)} kiểm thử)...")
        for fn in self.danh_sách_kiểm_thử:
            tên_fn = getattr(fn, "__name__", str(fn))
            try:
                fn()
                print(f"  ✅ {tên_fn}")
                thành_công += 1
            except Exception as exc:
                print(f"  ❌ {tên_fn}: {exc}")
                thất_bại += 1
        print(f"📊 Kết quả: {thành_công} đạt, {thất_bại} hỏng / Tổng {len(self.danh_sách_kiểm_thử)}\n")
        return thất_bại == 0

    add = thêm
    append = thêm
    run = chạy


# ---------------------------------------------------------------------------
# I. Nạp sẵn thư viện chuẩn phổ biến
# ---------------------------------------------------------------------------
Đường_Dẫn = _Path
ĐườngDẫn = _Path
Luồng = _threading.Thread
KhóaLuồng = _threading.Lock
SựKiệnLuồng = _threading.Event
Thread = _threading.Thread
Lock = _threading.Lock
RLock = _threading.RLock
Event = _threading.Event
Semaphore = _threading.Semaphore
Connection = _sqlite3.Connection
Cursor = _sqlite3.Cursor
Row = _sqlite3.Row
PurePath = _pathlib.PurePath
kết_nối_cơ_sở_dữ_liệu = _sqlite3.connect
chạy_bất_đồng_bộ = _asyncio.run
nghỉ_bất_đồng_bộ = _asyncio.sleep
tạo_tác_vụ_async = _asyncio.create_task


# ---------------------------------------------------------------------------
# F. Cập nhật RUNTIME_HELPERS với tất cả class/hàm mới (v1.0.0)
# ---------------------------------------------------------------------------
RUNTIME_HELPERS.update({
    # Module chuẩn
    "math": _math,
    "sys": _sys,
    "os": _os,
    "json": _json,
    "time": _time,
    "re": _re,
    "pathlib": _pathlib,
    "Path": _Path,
    "random": _random,
    "datetime": _datetime,
    "asyncio": _asyncio,
    "sqlite3": _sqlite3,
    "threading": _threading,
    "logging": _logging,
    "typing": typing,
    "csv": _csv,
    "hashlib": _hashlib,
    "uuid": _uuid,
    "copy": _copy,
    # Bí danh thư viện & lớp hướng đối tượng
    "Đường_Dẫn": Đường_Dẫn,
    "ĐườngDẫn": ĐườngDẫn,
    "PurePath": PurePath,
    "Luồng": Luồng,
    "Thread": Thread,
    "KhóaLuồng": KhóaLuồng,
    "Lock": Lock,
    "RLock": RLock,
    "SựKiệnLuồng": SựKiệnLuồng,
    "Event": Event,
    "Semaphore": Semaphore,
    "Connection": Connection,
    "Cursor": Cursor,
    "Row": Row,
    "kết_nối_cơ_sở_dữ_liệu": kết_nối_cơ_sở_dữ_liệu,
    "chạy_bất_đồng_bộ": chạy_bất_đồng_bộ,
    "nghỉ_bất_đồng_bộ": nghỉ_bất_đồng_bộ,
    "tạo_tác_vụ_async": tạo_tác_vụ_async,
    # Thuật toán
    "ước_chung_lớn_nhất": ước_chung_lớn_nhất,
    "bội_chung_nhỏ_nhất": bội_chung_nhỏ_nhất,
    "giai_thừa": giai_thừa,
    "tổ_hợp": tổ_hợp,
    "chỉnh_hợp": chỉnh_hợp,
    "kiểm_tra_nguyên_tố": kiểm_tra_nguyên_tố,
    "tìm_kiếm_nhị_phân": tìm_kiếm_nhị_phân,
    "sắp_xếp_nhanh": sắp_xếp_nhanh,
    "fibonacci": fibonacci,
    # Khung kiểm thử
    "khẳng_định_bằng": khẳng_định_bằng,
    "khẳng_định_đúng": khẳng_định_đúng,
    "khẳng_định_sai": khẳng_định_sai,
    "khẳng_định_ném_lỗi": khẳng_định_ném_lỗi,
    "BộKiểmThử": BộKiểmThử,
    # Typing aliases
    "Danh_Sách": Danh_Sách,
    "Từ_Điển": Từ_Điển,
    "Tập_Hợp": Tập_Hợp,
    "Bộ": Bộ,
    "Tùy_Chọn": Tùy_Chọn,
    "Hợp": Hợp,
    "Bất_Kỳ": Bất_Kỳ,
    "Có_Thể_Lặp": Có_Thể_Lặp,
    "Trình_Tạo": Trình_Tạo,
    "Chuỗi_Ký_Tự": Chuỗi_Ký_Tự,
    "Số_Nguyên": Số_Nguyên,
    "Số_Thực": Số_Thực,
    "Giá_Trị_Logic": Giá_Trị_Logic,
    "Không_Có": Không_Có,
    "TypeVar_VN": TypeVar_VN,
    "Giao_Thức": Giao_Thức,
    "Chung": Chung,
    # Cấu trúc dữ liệu cao cấp
    "NgănXếp": NgănXếp,
    "HàngĐợiUT": HàngĐợiUT,
    "ĐồThị": ĐồThị,
    # Thread-safe helpers
    "BiếnAnToàn": BiếnAnToàn,
    "ĐồngHồBấmGiờ": ĐồngHồBấmGiờ,
    "ĐồHồBấmGiờ": ĐồHồBấmGiờ,
    # Decorators
    "đo_thời_gian": đo_thời_gian,
    "thử_lại": thử_lại,
    "ghi_nhớ": ghi_nhớ,
    # Terminal UI & Màu sắc (nhẹ, import eager)
    "ThanhTiếnTrình": ThanhTiếnTrình,
    "BảngDữLiệu": BảngDữLiệu,
    "in_màu": in_màu,
    "tô_màu": tô_màu,
    # Các mục nặng (Tensor/Web/GUI/AI/DataFrame/Crypto) được nạp lười
    # bởi `_ensure_heavy_helpers()` — xem dưới đây.
})

_HEAVY_HELPERS_LOADED = False


def _ensure_heavy_helpers() -> None:
    """Nạp một lần các helper nặng vào `RUNTIME_HELPERS` (lazy, thread-safe ở mức GIL)."""
    global _HEAVY_HELPERS_LOADED
    if _HEAVY_HELPERS_LOADED:
        return
    from .ai import LớpNơRon, MạngNơRon
    from .crypto import (
        băm_hmac_sha256,
        băm_md5,
        băm_sha256,
        băm_sha512,
        giải_mã_chuỗi,
        kiểm_tra_độ_mạnh_mật_khẩu,
        mã_hóa_chuỗi,
        sinh_mật_khẩu_an_toàn,
        tạo_token_jwt,
        xác_thực_token_jwt,
    )
    from .dataframe import KhungDữLiệu
    from .gui import HộpThoại, HộpVănBản, Nhãn, NútBấm, ÔNhập, ỨngDụngCửaSổ
    from .tensor import MaTrận, MảngSố, relu, sigmoid, softmax, tạo_ma_trận_đơn_vị
    from .web_framework import MáyChủWeb, PhảnHồi, YêuCầu, phản_hồi_html, phản_hồi_json

    RUNTIME_HELPERS.update({
        "MảngSố": MảngSố,
        "MaTrận": MaTrận,
        "tạo_ma_trận_đơn_vị": tạo_ma_trận_đơn_vị,
        "sigmoid": sigmoid,
        "relu": relu,
        "softmax": softmax,
        "MáyChủWeb": MáyChủWeb,
        "phản_hồi_json": phản_hồi_json,
        "phản_hồi_html": phản_hồi_html,
        "YêuCầu": YêuCầu,
        "PhảnHồi": PhảnHồi,
        "ỨngDụngCửaSổ": ỨngDụngCửaSổ,
        "Nhãn": Nhãn,
        "NútBấm": NútBấm,
        "ÔNhập": ÔNhập,
        "HộpVănBản": HộpVănBản,
        "HộpThoại": HộpThoại,
        "MạngNơRon": MạngNơRon,
        "LớpNơRon": LớpNơRon,
        "KhungDữLiệu": KhungDữLiệu,
        "băm_sha256": băm_sha256,
        "băm_sha512": băm_sha512,
        "băm_md5": băm_md5,
        "băm_hmac_sha256": băm_hmac_sha256,
        "mã_hóa_chuỗi": mã_hóa_chuỗi,
        "giải_mã_chuỗi": giải_mã_chuỗi,
        "tạo_token_jwt": tạo_token_jwt,
        "xác_thực_token_jwt": xác_thực_token_jwt,
        "sinh_mật_khẩu_an_toàn": sinh_mật_khẩu_an_toàn,
        "kiểm_tra_độ_mạnh_mật_khẩu": kiểm_tra_độ_mạnh_mật_khẩu,
    })
    _HEAVY_HELPERS_LOADED = True


def inject_runtime_helpers(target_globals: dict[str, Any]) -> dict[str, Any]:
    """Bổ sung các hàm/lớp runtime mặc định của Kyn vào từ điển `target_globals`."""
    _ensure_heavy_helpers()
    for k, v in RUNTIME_HELPERS.items():
        target_globals.setdefault(k, v)
    return target_globals
