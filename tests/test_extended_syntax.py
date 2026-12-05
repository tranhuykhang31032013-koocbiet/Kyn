"""
Bộ kiểm thử toàn diện cho Kyn v8.0.0 — "Apex Super-Python Edition" (`tests/test_v80_apex.py`).

Kiểm chứng:
1. Toàn bộ bản vá lỗi cốt lõi phát hiện từ kiểm toán v7.3.0 (optimizer, fixes, shield, runtime, cli).
2. Cú pháp siêu cấp v8.0: pipeline `|>`, null-safe `?.`/`?[`/`??`/`??=`, range `..`/`..=`,
   `lazy import`/`nhập lười`, `defer`/`trì_hoãn`, `const`/`hằng`, `repeat`/`unless`/`until`.
3. Backport Python 3.15 (10/2026): `frozendict` (PEP 814), `sentinel` (PEP 661), `lazy import` (PEP 810).
4. Xử lý lỗi đại số kiểu Rust: `Result` (`Ok`/`Err`), `Option` (`Some`/`Nothing`), `@bắt_kết_quả`.
5. Tối ưu đệ quy đuôi thực thụ `@tco` / `@tối_ưu_đuôi` (độ sâu > 5.000, không RecursionError).
6. Kiểm tra kiểu thời gian chạy `@ép_kiểu` & Hợp đồng thiết kế `@hợp_đồng`.
7. Reactive Signals (`TínHiệu`, `TínhToán`, `HiệuỨng`, `gộp_cập_nhật`).
8. Luồng dữ liệu lười & song song (`Stream` / `LuồngDữLiệu`).
"""

import ast
import pathlib
import subprocess
import sys

import pytest

from kyn.cli import check_kyn_source, execute_kyn_source
from kyn.fixes import apply_python_bug_fixes
from kyn.optimizer import optimize_ast
from kyn.runtime import HàngĐợiUT
from kyn.super_runtime import (
    Err,
    HiệuỨng,
    LuồngDữLiệu,
    LỗiHợpĐồng,
    Nothing,
    Ok,
    Some,
    Stream,
    ThànhCông,
    TínHiệu,
    TínhToán,
    TừĐiểnBấtBiến,
    bắt_kết_quả,
    frozendict,
    gộp_cập_nhật,
    hợp_đồng,
    sentinel,
    ép_kiểu,
)

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


# =============================================================================
# 1. Kiểm thử hồi quy cho các lỗi cốt lõi đã vá từ v7.3.0
# =============================================================================

def test_fix_optimizer_boolop_preserves_falsy_non_bool_and_exceptions() -> None:
    """`0 and False` phải trả về `0` (không phải `False`), `(1/0) and False` phải ném ZeroDivisionError."""
    tree = ast.parse("x = 0\ny = x and False\nz = '' and False\nw = (10 if True else 20)\n")
    opt_tree, _ = optimize_ast(tree)
    ns: dict = {}
    exec(compile(opt_tree, "<opt_bool>", "exec"), ns)
    assert ns["y"] == 0 and type(ns["y"]) is int
    assert ns["z"] == ""
    assert ns["w"] == 10

    tree_exc = ast.parse("y = (1 / 0) and False\n")
    opt_exc, _ = optimize_ast(tree_exc)
    with pytest.raises(ZeroDivisionError):
        exec(compile(opt_exc, "<opt_exc>", "exec"), {})


def test_fix_chained_none_compare_and_no_false_float_warning() -> None:
    """`a == b != None` chỉ đổi `!= None` sang `is not None`; `x < 2.0` không cảnh báo `==`."""
    tree = ast.parse("a = [1]\nb = [1]\nr1 = (a == b != None)\nr2 = (None == None)\n")
    fixed, _ = apply_python_bug_fixes(tree)
    ns: dict = {}
    exec(compile(fixed, "<cmp>", "exec"), ns)
    assert ns["r1"] is True
    assert ns["r2"] is True

    tree_lt = ast.parse("x = 1.5\nif x < 2.0:\n    pass\n")
    _, warns = apply_python_bug_fixes(tree_lt)
    assert not any("So sánh số thực" in w for w in warns)


def test_fix_percent_string_concat_in_loop_no_nameerror() -> None:
    """`s += '%s' % i` trong vòng lặp không còn crash NameError (`KynBugFixer`)."""
    tree = ast.parse("s = ''\nfor i in range(3):\n    s += '%s' % i\n")
    _, warns = apply_python_bug_fixes(tree)
    assert any("nối chuỗi" in w for w in warns)


def test_fix_loop_closure_with_star_args() -> None:
    """`lambda *args: (i, args)` trong vòng lặp không bị chiếm mất tham số vị trí."""
    src = (
        "fs = []\n"
        "for i in range(3):\n"
        "    fs.append(lambda *args: (i, args))\n"
        "res = [f(99, 100) for f in fs]\n"
    )
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["res"] == [(0, (99, 100)), (1, (99, 100)), (2, (99, 100))]


def test_fix_priority_queue_tiebreaker_and_stopwatch_runtime() -> None:
    """`HàngĐợiUT` không crash khi 2 dict có cùng độ ưu tiên; `ĐồngHồBấmGiờ` có sẵn trong runtime."""
    q = HàngĐợiUT()
    q.thêm(1, {"task": "A"})
    q.thêm(1, {"task": "B"})
    q.thêm(0, {"task": "URGENT"})
    assert q.lấy() == {"task": "URGENT"}
    assert q.lấy() == {"task": "A"}
    assert q.lấy() == {"task": "B"}

    ns: dict = {}
    assert execute_kyn_source("sw = ĐồngHồBấmGiờ()\nsw.bắt_đầu()\nsw.dừng()\nt = sw.thời_gian\n", custom_globals=ns, use_cache=False)
    assert ns["t"] >= 0.0


# =============================================================================
# 2. Cú pháp siêu cấp: Pipeline |>, Null-safe ?./?[/??/??=, Ranges ../..=
# =============================================================================

def test_v8_pipeline_operator_simple_partial_and_placeholder() -> None:
    src = """
hàm nhân_đôi(x):
    trả về x * 2

hàm trừ_số(a, b):
    trả về a - b

k1 = 5 |> nhân_đôi |> (lambda v: v + 3)
k2 = 10 |> trừ_số(3)
k3 = 10 |> trừ_số(100, _)
k4 = "  xin chào kyn  " |> str.strip |> str.upper
s_giữ_nguyên = "a |> b |> c"
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["k1"] == 13
    assert ns["k2"] == 7
    assert ns["k3"] == 90
    assert ns["k4"] == "XIN CHÀO KYN"
    assert ns["s_giữ_nguyên"] == "a |> b |> c"


def test_v8_null_safe_chaining_and_lazy_coalescing() -> None:
    src = """
lớp HồSơ:
    hàm khởi_tạo(bản_thân, thành_phố):
        bản_thân.thành_phố = thành_phố

lớp NgườiDùng:
    hàm khởi_tạo(bản_thân, hồ_sơ):
        bản_thân.hồ_sơ = hồ_sơ

u1 = NgườiDùng(HồSơ("Ninh Bình"))
u2 = NgườiDùng(None)
u3 = None

c1 = u1?.hồ_sơ?.thành_phố ?? "Không rõ"
c2 = u2?.hồ_sơ?.thành_phố ?? "Không rõ"
c3 = u3?.hồ_sơ?.thành_phố ?? "Mặc định"

dữ_liệu = {"ds": [{"tên": "An"}]}
t1 = dữ_liệu?["ds"]?[0]?["tên"] ?? "?"
t2 = dữ_liệu?["ds"]?[99]?["tên"] ?? "Trống"

# Kiểm tra tính lười và bảo toàn giá trị falsy (0, "", False, [])
gọi_dự_phòng = []
hàm tạo_mặc_định():
    gọi_dự_phòng.append(1)
    trả về 999

v_zero = 0 ?? tạo_mặc_định()
v_empty = "" ?? tạo_mặc_định()
v_false = False ?? tạo_mặc_định()
v_none = None ?? tạo_mặc_định()

biến_a = None
biến_a ??= 42
biến_b = 0
biến_b ??= 99
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["c1"] == "Ninh Bình"
    assert ns["c2"] == "Không rõ"
    assert ns["c3"] == "Mặc định"
    assert ns["t1"] == "An"
    assert ns["t2"] == "Trống"
    assert ns["v_zero"] == 0
    assert ns["v_empty"] == ""
    assert ns["v_false"] is False
    assert ns["v_none"] == 999
    assert len(ns["gọi_dự_phòng"]) == 1  # chỉ gọi đúng 1 lần cho v_none!
    assert ns["biến_a"] == 42
    assert ns["biến_b"] == 0


def test_v8_range_literals_and_control_flow_sugar() -> None:
    src = """
r1 = list(1..5)
r2 = list(1..=5)
el = ...
f_val = 1.5

đếm_lặp = 0
lặp_lại 4:
    đếm_lặp += 1

kq_unless = 0
trừ_khi 2 > 5:
    kq_unless = 77

n = 0
cho_đến n == 5:
    n += 1
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["r1"] == [1, 2, 3, 4]
    assert ns["r2"] == [1, 2, 3, 4, 5]
    assert ns["el"] is Ellipsis
    assert ns["f_val"] == 1.5
    assert ns["đếm_lặp"] == 4
    assert ns["kq_unless"] == 77
    assert ns["n"] == 5


# =============================================================================
# 3. Backport Python 3.15: frozendict, sentinel, lazy import
# =============================================================================

def test_v8_python315_backports_frozendict_sentinel_lazy_import() -> None:
    fd1 = frozendict({"a": 1, "b": 2})
    fd2 = TừĐiểnBấtBiến({"b": 2, "a": 1})
    assert fd1 == fd2
    assert hash(fd1) == hash(fd2)
    assert {fd1: "ok"}[fd2] == "ok"
    fd3 = fd1 | {"c": 3}
    assert fd3["c"] == 3 and "c" not in fd1
    with pytest.raises(TypeError):
        fd1["a"] = 99  # type: ignore[index]

    s1 = sentinel("MISSING_V8")
    s2 = sentinel("MISSING_V8")
    assert s1 is not s2
    assert bool(s1) is True
    assert repr(s1) == "<MISSING_V8>"

    src = """
nhập lười json như j_lazy
trước_khi_dùng = j_lazy.đã_nạp
chuỗi = j_lazy.dumps({"k": 1})
sau_khi_dùng = j_lazy.đã_nạp
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["trước_khi_dùng"] is False
    assert ns["chuỗi"] == '{"k": 1}'
    assert ns["sau_khi_dùng"] is True


# =============================================================================
# 4. Go-style defer, Compile-time const, True TCO
# =============================================================================

def test_v8_defer_lifo_on_return_and_exception() -> None:
    src = """
nhật_ký = []

hàm chạy_bình_thường():
    \"\"\"Giữ nguyên docstring.\"\"\"
    trì_hoãn nhật_ký.append("đóng_1")
    nhật_ký.append("thân")
    trì_hoãn nhật_ký.append("đóng_2")
    trả về "xong"

hàm chạy_có_lỗi():
    defer nhật_ký.append("dọn_sau_lỗi_1")
    defer nhật_ký.append("dọn_sau_lỗi_2")
    nâng ValueError("bùng nổ")

kq = chạy_bình_thường()
doc = chạy_bình_thường.__doc__
lỗi_bắt_được = None
thử:
    chạy_có_lỗi()
ngoại_trừ ValueError như e:
    lỗi_bắt_được = str(e)
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["kq"] == "xong"
    assert ns["doc"] == "Giữ nguyên docstring."
    assert ns["lỗi_bắt_được"] == "bùng nổ"
    assert ns["nhật_ký"] == ["thân", "đóng_2", "đóng_1", "dọn_sau_lỗi_2", "dọn_sau_lỗi_1"]


def test_v8_compile_time_const_guard() -> None:
    ok_src = "hằng PI = 3.14159\nkq = PI * 2\n"
    ns: dict = {}
    assert execute_kyn_source(ok_src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["kq"] > 6.28

    bad_src = "const MAX_CONN = 100\nMAX_CONN = 200\n"
    ok, _, _, _, err = check_kyn_source(bad_src, filename="<const_test>")
    assert not ok
    assert err is not None and "MAX_CONN" in err

    bad_aug = "hằng X = 10\nX += 1\n"
    ok2, _, _, _, err2 = check_kyn_source(bad_aug, filename="<const_aug>")
    assert not ok2 and err2 is not None


def test_v8_true_tail_call_optimization_deep_recursion() -> None:
    src = """
@tối_ưu_đuôi
hàm tính_tổng(n, tích_lũy=0):
    nếu n == 0:
        trả về tích_lũy
    trả về tính_tổng(n - 1, tích_lũy + n)

@tco
hàm giai_thừa_đuôi(n, acc=1):
    trả về acc nếu n <= 1 không thì giai_thừa_đuôi(n - 1, acc * n)

kq_tong = tính_tổng(10000)
kq_gt = giai_thừa_đuôi(1500)
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["kq_tong"] == 10000 * 10001 // 2
    assert ns["kq_gt"] > 10**4000


# =============================================================================
# 5. Rust Result/Option, @enforce_types, @contract, Reactive Signals, Stream
# =============================================================================

def test_v8_rust_result_and_option_with_match_case() -> None:
    @bắt_kết_quả
    def chia(a: int, b: int) -> float:
        return a / b

    r_ok = chia(10, 2).map(lambda x: x * 3)
    assert r_ok.thành_công() and r_ok.mở() == 15.0

    r_err = chia(10, 0).map(lambda x: x * 3)
    assert r_err.thất_bại() and r_err.mở_hoặc(-1.0) == -1.0

    match ThànhCông(42):
        case Ok(v):
            matched = v
        case Err(_):
            matched = -1
    assert matched == 42

    opt = Some(10).filter(lambda x: x > 5).map(lambda x: x + 1)
    assert opt.is_some() and opt.unwrap() == 11
    assert Some(2).filter(lambda x: x > 5) is Nothing
    assert Nothing.unwrap_or("fallback") == "fallback"


def test_v8_enforce_types_and_contracts() -> None:
    @ép_kiểu
    def cộng_ds(ds: list[int], hệ_số: int = 1) -> int:
        return sum(ds) * hệ_số

    assert cộng_ds([1, 2, 3], 2) == 12
    with pytest.raises(TypeError):
        cộng_ds([1, "hai"], 2)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        cộng_ds([1, 2], True)  # bool không được lọt qua kiểm tra int!

    @hợp_đồng(tiền=lambda x: x >= 0, hậu=lambda kq: kq >= 0, mô_tả="căn bậc hai")
    def căn(x: float) -> float:
        return x ** 0.5

    assert căn(9.0) == 3.0
    with pytest.raises(LỗiHợpĐồng):
        căn(-4.0)


def test_v8_reactive_signals_and_batching() -> None:
    giá = TínHiệu(100)
    số_lượng = TínHiệu(2)
    tổng = TínhToán(lambda: giá() * số_lượng())

    lịch_sử: list[int] = []
    ef = HiệuỨng(lambda: lịch_sử.append(tổng()))
    assert lịch_sử == [200]

    giá.đặt(150)
    assert lịch_sử == [200, 300]

    # Batch cập nhật cả hai tín hiệu -> Effect chỉ chạy thêm đúng 1 lần!
    with gộp_cập_nhật():
        giá.đặt(200)
        số_lượng.đặt(5)
    assert tổng() == 1000
    assert lịch_sử == [200, 300, 1000]

    ef.hủy()
    giá.đặt(999)
    assert lịch_sử == [200, 300, 1000]


def test_v8_fluent_lazy_and_parallel_stream() -> None:
    kq = (
        LuồngDữLiệu(range(1, 20))
        .lọc(lambda x: x % 2 == 1)
        .ánh_xạ(lambda x: x * x)
        .bỏ_qua(1)
        .lấy(4)
        .thu_thập()
    )
    assert kq == [9, 25, 49, 81]

    assert Stream([1, 2, 2, 3, 1]).distinct().collect() == [1, 2, 3]
    assert Stream([1, 2, 3, 4, 5]).chunk(2).collect() == [[1, 2], [3, 4], [5]]
    assert Stream([1, 2, 3, 4]).window(3).collect() == [(1, 2, 3), (2, 3, 4)]
    assert Stream([1, 2, 3, 4]).parallel_map(lambda x: x * 10, workers=2).collect() == [10, 20, 30, 40]
    assert Stream(["an", "anh", "ba"]).group_by(lambda s: s[0]) == {"a": ["an", "anh"], "b": ["ba"]}


def test_v8_single_file_bundle_runs_apex_features(tmp_path: pathlib.Path) -> None:
    single = tmp_path / "kyn_single.py"
    subprocess.run(
        [sys.executable, str(ROOT_DIR / "scripts" / "build_single.py"), str(single)],
        check=True,
        capture_output=True,
        timeout=30,
    )
    code = (
        "const K = 5\n"
        "kq = [1, 2, 3] |> Stream |> (lambda s: s.ánh_xạ(lambda x: x * K).tổng())\n"
        "u = None\n"
        "in(kq, u?.x ?? 'OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, str(single), "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "30 OK" in proc.stdout
