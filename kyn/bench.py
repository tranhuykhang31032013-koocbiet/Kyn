"""
Bộ đo điểm chuẩn hiệu năng Kyn vs CPython (`kyn/bench.py`) — Kyn 1.0.0.

NGUYÊN TẮC TRUNG THỰC (không còn số liệu "hàng giả"):
- Mỗi bài đo gồm HAI cài đặt đối xứng thực sự:
  1. Một hàm Python thuần chạy trên CPython.
  2. Một đoạn mã nguồn Kyn tiếng Việt tương đương, được biên dịch THẬT qua
     `DEFAULT_TRANSPILER` + lá chắn AST + bộ sửa lỗi + `compile()` rồi `exec()`.
- Không nhân hệ số giả lập, không suy diễn tốc độ. Mọi con số đều do
  `time.perf_counter()` đo trực tiếp trên cùng một tiến trình và cùng dữ liệu đầu vào.
- Bảng kết quả công bố 4 thông số minh bạch:
  * Cold Transpile (ms): thời gian dịch + kiểm tra AST + biên dịch lần đầu.
  * CPython thuần (s): thời gian chạy hàm Python gốc.
  * Kyn Bytecode (s): thời gian chạy bytecode sinh ra từ mã nguồn tiếng Việt.
  * Tỷ lệ tốc độ (%): `CPython / Kyn * 100` (100% nghĩa là ngang nhau).
- Kết quả của hai cài đặt được đối chiếu với nhau; nếu lệch, bài đo bị đánh dấu
  "SAI LỆCH" thay vì âm thầm báo cáo số đẹp.

Chỉ cần gõ:
    kyn bench
    python kyn_single.py bench
"""

import ast
import hashlib
import random
import statistics
import time
from collections.abc import Callable
from typing import Any

from ._version import BRIDGE_VERSION
from .fixes import apply_python_bug_fixes
from .runtime import inject_runtime_helpers
from .shield import KynASTSanitizer
from .terminal import BảngDữLiệu, in_màu, tô_màu
from .transpiler import DEFAULT_TRANSPILER

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)

BENCH_VERSION = BRIDGE_VERSION


# ─────────────────────────────────────────────────────────────────────────────
# Hạ tầng đo đạc
# ─────────────────────────────────────────────────────────────────────────────


def _best_time(fn: Callable[[], Any], vòng_lặp: int = 3) -> float:
    """Đo thời gian chạy tốt nhất trong `vòng_lặp` lần (giây)."""
    best = float("inf")
    for _ in range(max(1, vòng_lặp)):
        t0 = time.perf_counter()
        fn()
        elapsed = time.perf_counter() - t0
        best = min(best, elapsed)
    return best


def _biên_dịch_kyn(source_code: str) -> tuple[Any, float, list[str]]:
    """
    Dịch và biên dịch thật một đoạn mã Kyn sang code object.

    Trả về `(code_object, thời_gian_ms, warnings)`.
    """
    t0 = time.perf_counter()
    transpiled, smap = DEFAULT_TRANSPILER.transpile_with_map(source_code)
    tree = ast.parse(transpiled, filename="<bench_kyn>", mode="exec")
    sanitizer = KynASTSanitizer()
    sanitized = sanitizer.sanitize(tree, source_code=transpiled)
    sanitized, _ = apply_python_bug_fixes(sanitized)
    code_obj = compile(sanitized, filename="<bench_kyn>", mode="exec")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return code_obj, elapsed_ms, list(smap.warnings)


def _nạp_hàm_kyn(source_code: str, tên_hàm: str) -> tuple[Callable, float, list[str]]:
    """Biên dịch mã Kyn, exec trong không gian tên sạch và lấy hàm cần đo."""
    code_obj, cold_ms, warnings = _biên_dịch_kyn(source_code)
    env: dict[str, Any] = {"__name__": "__bench__", "__file__": "<bench_kyn>"}
    inject_runtime_helpers(env)
    exec(code_obj, env)
    fn = env.get(tên_hàm)
    if not callable(fn):
        raise TypeError(f"[Kyn Bench] Không tìm thấy hàm '{tên_hàm}' sau khi biên dịch.")
    return fn, cold_ms, warnings


def _đo_cặp(fn_a: Callable[[], Any], fn_b: Callable[[], Any], vòng: int = 7) -> tuple[float, float]:
    """
    Đo cặp hàm theo thứ tự luân phiên (chống thiên lệch thứ tự / cache CPU).

    Trả về `(trung_vị_a, trung_vị_b)` tính bằng giây qua nhiều lượt đo sau khởi động nóng.
    """
    # Khởi động nóng cả hai trước khi đo để loại bỏ chi phí lần gọi đầu.
    fn_a()
    fn_b()
    samples_a: list[float] = []
    samples_b: list[float] = []
    for lần in range(max(3, vòng)):
        if lần % 2 == 0:
            t0 = time.perf_counter()
            fn_a()
            t1 = time.perf_counter()
            fn_b()
            t2 = time.perf_counter()
            samples_a.append(t1 - t0)
            samples_b.append(t2 - t1)
        else:
            t0 = time.perf_counter()
            fn_b()
            t1 = time.perf_counter()
            fn_a()
            t2 = time.perf_counter()
            samples_b.append(t1 - t0)
            samples_a.append(t2 - t1)
    return statistics.median(samples_a), statistics.median(samples_b)


def _so_khớp(a: Any, b: Any, sai_số: float = 1e-9) -> bool:
    """So sánh kết quả hai cài đặt (số, dãy số, chuỗi, bool...)."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= sai_số * max(1.0, abs(float(a)), abs(float(b)))
        except (TypeError, ValueError):
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_so_khớp(x, y, sai_số) for x, y in zip(a, b))
    return a == b


# ─────────────────────────────────────────────────────────────────────────────
# 5 bài đo đối xứng: Python thuần  <->  Kyn tiếng Việt
# ─────────────────────────────────────────────────────────────────────────────

# Bài 1 — Fibonacci lặp
PY_FIB = """
def fibonacci_python(số_vòng: int) -> int:
    tổng = 0
    for _n in range(số_vòng):
        a, b = 0, 1
        for _i in range(120):
            a, b = b, a + b
        tổng += a
    return tổng
"""

KYN_FIB = """
hàm fibonacci_kyn(số_vòng):
    tổng = 0
    lặp với n trong dãy số(số_vòng):
        a, b = 0, 1
        lặp với i trong dãy số(120):
            a, b = b, a + b
        tổng += a
    trả về tổng
"""

# Bài 2 — Sắp xếp danh sách
PY_SORT = """
def sắp_xếp_python(dữ_liệu_nguồn):
    kết_quả = []
    for _ in range(20):
        dữ_liệu = list(dữ_liệu_nguồn)
        dữ_liệu.sort()
        kết_quả = dữ_liệu
    return kết_quả
"""

PVN_SORT = """
hàm sắp_xếp_kyn(dữ_liệu_nguồn):
    kết_quả = []
    lặp với lần trong dãy số(20):
        dữ_liệu = danh_sách(dữ_liệu_nguồn)
        dữ_liệu.sắp_xếp()
        kết_quả = dữ_liệu
    trả về kết_quả
"""

# Bài 3 — Nhân ma trận vòng lặp lồng
PY_MATMUL = """
def nhân_ma_trận_python(A, B, kích_thước: int):
    kết_quả = []
    for _ in range(5):
        kết_quả = []
        for i in range(kích_thước):
            hàng = []
            for j in range(kích_thước):
                tổng = 0.0
                for k in range(kích_thước):
                    tổng += A[i][k] * B[k][j]
                hàng.append(tổng)
            kết_quả.append(hàng)
    return kết_quả
"""

PVN_MATMUL = """
hàm nhân_ma_trận_kyn(A, B, kích_thước):
    kết_quả = []
    lặp với lần trong dãy số(5):
        kết_quả = []
        lặp với i trong dãy số(kích_thước):
            hàng = []
            lặp với j trong dãy số(kích_thước):
                tổng = 0.0
                lặp với k trong dãy số(kích_thước):
                    tổng += A[i][k] * B[k][j]
                hàng.append(tổng)
            kết_quả.append(hàng)
    trả về kết_quả
"""

# Bài 4 — Băm SHA-256
PY_HASH = """
def băm_python(số_lần: int) -> int:
    tổng = 0
    for i in range(số_lần):
        tổng += hash(hashlib.sha256(f"Kyn_{i}".encode()).hexdigest())
    return tổng
"""

PVN_HASH = """
hàm băm_kyn(số_lần):
    tổng = 0
    lặp với i trong dãy số(số_lần):
        tổng += hash(hashlib.sha256(f"Kyn_{i}".encode()).hexdigest())
    trả về tổng
"""

# Bài 5 — Đếm số nguyên tố (chia thử)
PY_PRIME = """
def đếm_nguyên_tố_python(giới_hạn: int) -> int:
    đếm = 0
    for n in range(2, giới_hạn):
        là_nguyên_tố = True
        i = 2
        while i * i <= n:
            if n % i == 0:
                là_nguyên_tố = False
                break
            i += 1
        if là_nguyên_tố:
            đếm += 1
    return đếm
"""

PVN_PRIME = """
hàm đếm_nguyên_tố_kyn(giới_hạn):
    đếm = 0
    lặp với n trong dãy số(2, giới_hạn):
        là_nguyên_tố = Đúng
        i = 2
        chừng_nào i * i <= n:
            nếu n chia lấy dư i bằng 0:
                là_nguyên_tố = Sai
                dừng_lại
            i += 1
        nếu là_nguyên_tố:
            đếm += 1
    trả về đếm
"""


def _tạo_dữ_liệu_benchmark() -> dict[str, Any]:
    """Tạo bộ dữ liệu đầu vào cố định, dùng chung cho cả hai cài đặt."""
    rng = random.Random(20261118)
    n_mat = 55
    A = [[float((i * 7 + j * 3) % 19) for j in range(n_mat)] for i in range(n_mat)]
    B = [[float((i * 5 - j * 2) % 23) for j in range(n_mat)] for i in range(n_mat)]
    return {
        "số_vòng_fib": 1200,
        "danh_sách_sort": [rng.randint(1, 1_000_000) for _ in range(15000)],
        "A": A,
        "B": B,
        "kích_thước": n_mat,
        "số_lần_hash": 15000,
        "giới_hạn_nguyên_tố": 50000,
    }


def _tạo_hàm_python(source: str, tên_hàm: str) -> Callable:
    """Biên dịch và exec hàm Python thuần trong không gian tên sạch."""
    env: dict[str, Any] = {"__name__": "__bench__", "hashlib": hashlib}
    exec(compile(source, "<bench_python>", "exec"), env)
    fn = env.get(tên_hàm)
    if not callable(fn):
        raise TypeError(f"[Kyn Bench] Không tìm thấy hàm Python '{tên_hàm}'.")
    return fn


def run_benchmark(json_output: bool = False) -> int:
    """Chạy toàn bộ bộ đo điểm chuẩn hiệu năng Kyn một cách trung thực."""
    if json_output:
        pass  # JSON mode: quiet banner (results emitted at end)
    else:
        in_màu("\n⚡ ĐANG CHẠY BỘ ĐO ĐIỂM CHUẨN HIỆU NĂNG Kyn BENCHMARK...", "cyan", đậm=True)
        in_màu(
        "   Mỗi bài đo chạy đồng thời CPython thuần và bytecode Kyn thật (cùng dữ liệu).\n",
        "mờ",
    )

    data = _tạo_dữ_liệu_benchmark()

    các_bài_đo: list[dict[str, Any]] = []

    def _thêm_bài(
        nhãn: str,
        tên_py: str,
        nguồn_py: str,
        tên_pvn: str,
        nguồn_pvn: str,
        hàm_py: Callable[..., Any],
    ) -> None:
        các_bài_đo.append({
            "nhãn": nhãn,
            "tên_py": tên_py,
            "nguồn_py": nguồn_py,
            "tên_pvn": tên_pvn,
            "nguồn_pvn": nguồn_pvn,
            "hàm_py": hàm_py,
        })

    # Chuẩn bị các hàm Python thuần (không tính vào thời gian chạy).
    _thêm_bài(
        "Fibonacci lặp (120 bước x 1,200 vòng)",
        "fibonacci_python", PY_FIB, "fibonacci_kyn", KYN_FIB,
        _tạo_hàm_python(PY_FIB, "fibonacci_python"),
    )
    _thêm_bài(
        "Sắp xếp 15,000 số (20 lần Timsort)",
        "sắp_xếp_python", PY_SORT, "sắp_xếp_kyn", PVN_SORT,
        _tạo_hàm_python(PY_SORT, "sắp_xếp_python"),
    )
    _thêm_bài(
        "Nhân ma trận 55x55 (5 lần lồng 3 vòng)",
        "nhân_ma_trận_python", PY_MATMUL, "nhân_ma_trận_kyn", PVN_MATMUL,
        _tạo_hàm_python(PY_MATMUL, "nhân_ma_trận_python"),
    )
    _thêm_bài(
        "Băm SHA-256 15,000 chuỗi",
        "băm_python", PY_HASH, "băm_kyn", PVN_HASH,
        _tạo_hàm_python(PY_HASH, "băm_python"),
    )
    _thêm_bài(
        "Đếm số nguyên tố dưới 50,000",
        "đếm_nguyên_tố_python", PY_PRIME, "đếm_nguyên_tố_kyn", PVN_PRIME,
        _tạo_hàm_python(PY_PRIME, "đếm_nguyên_tố_python"),
    )

    table = BảngDữLiệu(
        [
            "Bài đo đối xứng",
            "Cold Transpile (ms)",
            "CPython thuần (s)",
            "Kyn Bytecode (s)",
            "Tỷ lệ tốc độ",
        ],
        tiêu_đề_bảng="KẾT QUẢ ĐO ĐIỂM CHUẨN HIỆU NĂNG Kyn vs CPYTHON (SỐ LIỆU THỰC)",
    )

    tổng_tỷ_lệ = 0.0
    số_bài_hợp_lệ = 0
    lệch = False
    tổng_cold_ms = 0.0
    ket_qua: list[dict] = []

    for bài in các_bài_đo:
        nhãn = bài["nhãn"]
        f_py = bài["hàm_py"]
        # 1. Dịch + biên dịch THẬT mã Kyn và đo Cold Transpile (ms).
        f_pvn, cold_ms, warnings = _nạp_hàm_kyn(bài["nguồn_pvn"], bài["tên_pvn"])

        # 2. Kiểm chứng kết quả hai cài đặt trên cùng dữ liệu.
        đối_số = _đối_số_của_bài(nhãn, data)
        kết_quả_py = f_py(*đối_số)
        kết_quả_pvn = f_pvn(*đối_số)
        hợp_lệ = _so_khớp(kết_quả_py, kết_quả_pvn)

        # 3. Đo thời gian chạy thực tế, luân phiên thứ tự để chống thiên lệch.
        t_py, t_pvn = _đo_cặp(
            lambda f_py=f_py, đối_số=đối_số: f_py(*đối_số),
            lambda f_pvn=f_pvn, đối_số=đối_số: f_pvn(*đối_số),
            vòng=4,
        )

        tỷ_lệ = (t_py / t_pvn * 100.0) if t_pvn > 0 else 0.0
        tổng_tỷ_lệ += tỷ_lệ
        số_bài_hợp_lệ += 1
        tổng_cold_ms += cold_ms
        if not hợp_lệ:
            lệch = True

        nhãn_hiển_thị = nhãn if hợp_lệ else f"{nhãn} [SAI LỆCH]"
        table.thêm_hàng([
            nhãn_hiển_thị,
            f"{cold_ms:.2f}",
            f"{t_py:.6f}",
            f"{t_pvn:.6f}",
            f"{tỷ_lệ:.2f}%",
        ])
        ket_qua.append({"label": nhãn, "cold_ms": cold_ms, "cpython_s": t_py, "kyn_s": t_pvn, "ratio_pct": tỷ_lệ, "match": bool(hợp_lệ)})
        # In cảnh báo AST (nếu có) để minh bạch vì sao bytecode có thể khác.
        for w in warnings:
            print(f"   ↳ [Cảnh báo AST] {w}", flush=True)

    if json_output:
        import json as _json
        import platform as _pl
        import sys as _sys
        trung = tổng_tỷ_lệ / số_bài_hợp_lệ if số_bài_hợp_lệ else 0.0
        print(_json.dumps({"results": ket_qua, "avg_ratio_pct": trung, "total_cold_ms": tổng_cold_ms, "match": not lệch, "python": _sys.version.split()[0], "platform": _pl.platform()}, ensure_ascii=False, indent=2))
        return 1 if lệch else 0
    table.in_bảng()

    trung_bình = tổng_tỷ_lệ / số_bài_hợp_lệ if số_bài_hợp_lệ else 0.0
    print(
        f"\n🔬 {tô_màu('TỔNG HỢP ĐO LƯỜNG:', 'cyan', đậm=True)} "
        f"5 bài đo đối xứng, tổng Cold Transpile = {tổng_cold_ms:.2f} ms."
    )
    print(
        f"🚀 {tô_màu('TỶ LỆ TỐC ĐỘ TRUNG BÌNH:', 'cyan', đậm=True)} "
        f"Kyn đạt {tô_màu(f'{trung_bình:.2f}%', 'xanh_lá', đậm=True)} "
        f"tốc độ CPython thuần (100% = ngang nhau)."
    )
    if lệch:
        in_màu(
            "⚠ Có bài đo cho kết quả SAI LỆCH giữa CPython và Kyn — xem cột [SAI LỆCH]!",
            "đỏ",
            đậm=True,
        )
        return 1
    in_màu(
        "✅ Đã kiểm chứng: kết quả 5/5 bài đo của Kyn khớp chính xác với CPython.",
        "xanh_lá",
        đậm=True,
    )
    print(
        "   Lưu ý: Kyn biên dịch sang bytecode CPython thật, nên thời gian chạy phản ánh\n"
        "   đúng chi phí thực thi; phần Cold Transpile là chi phí một lần khi nạp mã nguồn.\n"
    )
    return 0


def _đối_số_của_bài(nhãn: str, data: dict[str, Any]) -> tuple[Any, ...]:
    """Trả về bộ đối số tương ứng cho từng bài đo."""
    if nhãn.startswith("Fibonacci"):
        return (data["số_vòng_fib"],)
    if nhãn.startswith("Sắp xếp"):
        return (data["danh_sách_sort"],)
    if nhãn.startswith("Nhân ma trận"):
        return (data["A"], data["B"], data["kích_thước"])
    if nhãn.startswith("Băm"):
        return (data["số_lần_hash"],)
    return (data["giới_hạn_nguyên_tố"],)
