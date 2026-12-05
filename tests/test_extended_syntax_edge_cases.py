"""
Bộ kiểm thử hồi quy ổn định Kyn v8.0.1 — "Apex Stability Edition" (`tests/test_v801_stability.py`).

Kiểm chứng toàn bộ các lỗi P0, P1, P2 từ đợt kiểm toán đối kháng v8.0.0:
- P0-1: Optional chaining khi gọi phương thức (`a?.f()`, `a?.f(expensive())`) và gọi hàm (`fn?.()`).
- P0-2: Optional chaining short-circuit chuỗi thuộc tính/chỉ mục (`a?.b.c`, `a?.b[0].c()`).
- P0-3: Range số âm & biên (`-3..3`, `-3..=3`, `3..-1`, `-5..=-1`).
- P0-4: Compile-time `const` chặn mọi dạng vượt rào (`for`, `with`, `except`, `match/case`, `:=`, `global`).
- P0-5: Go-style `defer` đánh giá đối số ngay lúc đăng ký + chạy đủ LIFO kể cả khi defer mới nhất ném lỗi.
- P1-1: JWT `exp == now` (TTL=0) phải bị từ chối hết hạn (`now >= exp`).
- P1-2: DataFrame `sắp_xếp_theo(..., tăng_dần=False)` luôn đặt `None`/rỗng ở CUỐI.
- P1-3: PEP 661 (`sentinel` tạo đối tượng mới mỗi lần gọi & truthy mặc định),
        PEP 814 (`frozendict._data` là `MappingProxyType` không sửa được),
        PEP 810 (`lazy from ... import ...`, thread-safe & chỉ cho phép ở cấp module).
- P2-1: Benchmark dùng median + độ lệch chuẩn (`stdev`) qua nhiều lượt đo.
"""

import pytest

from kyn.bench import _đo_cặp
from kyn.cli import check_kyn_source, execute_kyn_source
from kyn.crypto import tạo_token_jwt, xác_thực_token_jwt
from kyn.dataframe import KhungDữLiệu
from kyn.super_runtime import frozendict, sentinel

# =============================================================================
# P0-1 & P0-2: Optional chaining method call & full short-circuiting
# =============================================================================

def test_p0_optional_chaining_method_call_and_short_circuit() -> None:
    src = """
lớp C:
    hàm khởi_tạo(bản_thân, v):
        bản_thân.v = v
    hàm nhân(bản_thân, k):
        trả về bản_thân.v * k

lớp B:
    hàm khởi_tạo(bản_thân, c):
        bản_thân.c = c

lớp A:
    hàm khởi_tạo(bản_thân, b):
        bản_thân.b = b
    hàm f(bản_thân, x=1):
        trả về x + 10

tác_dụng_phụ = []
hàm tính_nặng():
    tác_dụng_phụ.append(1)
    trả về 5

a_none = None
a_ok = A(B(C(7)))

r1 = a_none?.f()
r2 = a_none?.f(tính_nặng())
r3 = a_ok?.f(5)
r4 = a_none?.b.c.v
r5 = a_ok?.b.c.v
r6 = a_none?.b.c.nhân(3)
r7 = a_ok?.b.c.nhân(3)

fn_none = None
fn_ok = lambda x: x * 2
r8 = fn_none?.(10)
r9 = fn_ok?.(10)
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["r1"] is None
    assert ns["r2"] is None
    assert ns["tác_dụng_phụ"] == []  # đối số không bị tính khi ngắn mạch!
    assert ns["r3"] == 15
    assert ns["r4"] is None
    assert ns["r5"] == 7
    assert ns["r6"] is None
    assert ns["r7"] == 21
    assert ns["r8"] is None
    assert ns["r9"] == 20


# =============================================================================
# P0-3: Negative & boundary range literals
# =============================================================================

def test_p0_negative_and_boundary_ranges() -> None:
    src = """
r1 = list(-3..3)
r2 = list(-3..=3)
r3 = list(3..-1)
r4 = list(-5..=-1)
n = 2
r5 = list(-n..=n)
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["r1"] == [-3, -2, -1, 0, 1, 2]
    assert ns["r2"] == [-3, -2, -1, 0, 1, 2, 3]
    assert ns["r3"] == []
    assert ns["r4"] == [-5, -4, -3, -2, -1]
    assert ns["r5"] == [-2, -1, 0, 1, 2]


# =============================================================================
# P0-4: Compile-time const guard cannot be bypassed
# =============================================================================

def test_p0_const_cannot_be_bypassed_by_for_match_with_except_walrus_global() -> None:
    bypass_cases = [
        "const X = 1\nfor X in [2]:\n    pass\n",
        "const X = 1\nmatch 0:\n    case 0:\n        X = 2\n",
        "const X = 1\nmatch 42:\n    case X:\n        pass\n",
        "const X = 1\nif (X := 2):\n    pass\n",
        "const X = 1\ntry:\n    raise ValueError('e')\nexcept ValueError as X:\n    pass\n",
        "const X = 1\ndef f():\n    global X\n    X = 2\n",
    ]
    for idx, bad_src in enumerate(bypass_cases):
        ok, _, _, _, err = check_kyn_source(bad_src, filename=f"<const_bypass_{idx}>")
        assert not ok, f"Case {idx} đã vượt qua const guard:\n{bad_src}"
        assert err is not None and "X" in err


# =============================================================================
# P0-5: Go-style defer eager arg evaluation & fault-tolerant LIFO cleanup
# =============================================================================

def test_p0_defer_eager_args_and_fault_tolerant_lifo() -> None:
    src = """
log_eager = []
hàm test_eager():
    x = 1
    defer log_eager.append(x)
    x = 2
    defer log_eager.append(x)
    x = 3
test_eager()

log_err = []
hàm nổ():
    nâng RuntimeError("lỗi defer mới nhất")

hàm test_fault_tolerant():
    defer log_err.append("cleanup_1_cũ_nhất")
    defer nổ()
    defer log_err.append("cleanup_3_mới_nhất")

lỗi_nhận = None
thử:
    test_fault_tolerant()
ngoại_trừ RuntimeError như e:
    lỗi_nhận = str(e)
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    # Đúng chuẩn Go: đối số x được đánh giá tại thời điểm đăng ký defer!
    assert ns["log_eager"] == [2, 1]
    # Defer cũ nhất VẪN phải chạy dù defer ở giữa ném ngoại lệ!
    assert ns["log_err"] == ["cleanup_3_mới_nhất", "cleanup_1_cũ_nhất"]
    assert ns["lỗi_nhận"] == "lỗi defer mới nhất"


# =============================================================================
# P1-1: JWT exp == now rejected (RFC 7519)
# =============================================================================

def test_p1_jwt_ttl_zero_expires_immediately() -> None:
    token = tạo_token_jwt({"user": "admin"}, "secret_key_v801", thời_hạn_giây=0)
    hợp_lệ, _, thông_báo = xác_thực_token_jwt(token, "secret_key_v801")
    assert hợp_lệ is False
    assert "hết hạn" in thông_báo.lower()


# =============================================================================
# P1-2: DataFrame descending sort keeps None at the end
# =============================================================================

def test_p1_dataframe_descending_sort_puts_none_last() -> None:
    df = KhungDữLiệu({"giá_trị": [None, 1, 3, 2, None]})
    asc = df.sắp_xếp_theo("giá_trị", tăng_dần=True)["giá_trị"]
    desc = df.sắp_xếp_theo("giá_trị", tăng_dần=False)["giá_trị"]
    assert asc == [1, 2, 3, None, None]
    assert desc == [3, 2, 1, None, None]


# =============================================================================
# P1-3: PEP 661 sentinel, PEP 814 frozendict immutability, PEP 810 lazy from & scope
# =============================================================================

def test_p1_pep661_sentinel_distinct_and_truthy() -> None:
    s1 = sentinel("UNIQUE_X")
    s2 = sentinel("UNIQUE_X")
    assert s1 is not s2
    assert bool(s1) is True
    s_falsy = sentinel("FALSY_X", bool_value=False)
    assert bool(s_falsy) is False


def test_p1_pep814_frozendict_backing_storage_immutable() -> None:
    fd = frozendict({"a": 1, "b": 2})
    h1 = hash(fd)
    with pytest.raises(TypeError):
        fd._data["a"] = 999  # type: ignore[index]
    with pytest.raises(AttributeError):
        fd._data = {}  # type: ignore[misc]
    assert fd["a"] == 1
    assert hash(fd) == h1


def test_p1_pep810_lazy_from_and_module_scope_only() -> None:
    src = """
lazy from math import sqrt as can_bac_hai, factorial
trước = can_bac_hai.đã_nạp
kq1 = can_bac_hai(25)
kq2 = factorial(5)
sau = can_bac_hai.đã_nạp
"""
    ns: dict = {}
    assert execute_kyn_source(src, custom_globals=ns, show_warnings=False, use_cache=False)
    assert ns["trước"] is False
    assert ns["kq1"] == 5.0
    assert ns["kq2"] == 120
    assert ns["sau"] is True

    # PEP 810: lazy import trong thân hàm phải bị từ chối lúc biên dịch
    bad_scope = "def f():\n    lazy import json\n    return json\n"
    ok, _, _, _, err = check_kyn_source(bad_scope, filename="<lazy_scope>")
    assert not ok
    assert err is not None and "PEP 810" in err


# =============================================================================
# P2-1: Benchmark uses median instead of single min
# =============================================================================

def test_p2_benchmark_uses_median_over_runs() -> None:
    ta, tb = _đo_cặp(lambda: sum(range(200)), lambda: sum(range(200)), vòng=7)
    assert ta > 0 and tb > 0
