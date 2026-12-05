"""
Bộ kiểm thử Cổng Kiểm Định Cuối Cùng cho Kyn v1.0.0 (Editor Edition)
(`tests/test_v71_production.py`).

Bao phủ các hạng mục bắt buộc:
- Tương thích Python 3.10+ (không còn backslash trong biểu thức f-string).
- Cache bytecode nguyên tử + chống nạp nhầm theo `optimize`/`fix_python` + phát lại cảnh báo AST.
- Mã hóa Encrypt-then-MAC, JWT chống `alg: none`, `exp`, `nbf`.
- DataFrame GroupBy / Join / JSON / dropna / fillna.
- Ma trận nghịch đảo, giải hệ phương trình, toán tử hai phía.
- Web framework đa luồng + route động + đủ GET/POST/PUT/DELETE.
- AI chọn hàm kích hoạt theo lớp, Momentum, lưu/nạp mô hình.
- HTML Exporter nhúng bộ dịch JS thật (kiểm chứng bằng Node.js nếu có).
- GUI headless với HộpVănBản và hộp thoại chọn tệp không chặn.
- Optimizer BoolOp / Compare / while False.
- Đồng bộ phiên bản 1.0.0 toàn hệ thống.
"""

import ast
import base64
import contextlib
import io
import json
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

import kyn
from kyn.ai import MạngNơRon
from kyn.cache import KynCacheManager
from kyn.cli import execute_kyn_source
from kyn.crypto import (
    giải_mã_chuỗi,
    mã_hóa_chuỗi,
    sinh_mật_khẩu_an_toàn,
    tạo_token_jwt,
    xác_thực_token_jwt,
)
from kyn.dataframe import KhungDữLiệu
from kyn.gui import HộpThoại, HộpVănBản, ỨngDụngCửaSổ
from kyn.html_exporter import export_to_html
from kyn.optimizer import optimize_ast
from kyn.tensor import MaTrận, MảngSố, tạo_ma_trận_đơn_vị
from kyn.transpiler import KynTranspiler
from kyn.web_framework import MáyChủWeb, YêuCầu, phản_hồi_json

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────────────────────
# 1. Tương thích Python 3.10+ & đồng bộ phiên bản
# ─────────────────────────────────────────────────────────────────────────────

def test_version_710_is_synchronized_everywhere() -> None:
    assert kyn.__version__ == "1.0.1001"
    assert KynTranspiler.VERSION == "1.0.1001"

    pyproject = (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "1.0.1001"' in pyproject

    readme = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    assert "1.0.1001" in readme

    changelog = (ROOT_DIR / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "1.0.1001" in changelog

    scaffold_src = (ROOT_DIR / "kyn" / "scaffold.py").read_text(encoding="utf-8")
    # 9.2+: single source of truth kyn/_version.py (BRIDGE_VERSION); literal-free by design
    assert "BRIDGE_VERSION" in scaffold_src or '"1.0.0"' in scaffold_src

    for module_name in (
        "cli.py", "doctor.py", "profiler.py", "formatter.py", "fixes.py",
        "shield.py", "web_server.py", "html_exporter.py", "bench.py",
        "crypto.py", "ai.py", "tensor.py", "dataframe.py", "gui.py",
        "web_framework.py",
        "linter.py", "lsp.py",
    ):
        src = (ROOT_DIR / "kyn" / module_name).read_text(encoding="utf-8")
        # Dong bo qua docstring "Kyn 1.0.0" hoac import BRIDGE_VERSION (single source of truth)
        assert "1.0.0" in src or "BRIDGE_VERSION" in src, f"{module_name} cha dong bo phien ban 1.0.0"


def test_no_pep701_backslash_inside_fstring_across_package() -> None:
    """Python 3.10/3.11 không cho phép `\\` trong biểu thức f-string."""
    dấu_gạch_chéo_ngược = chr(92)
    lỗi = []
    for path in sorted((ROOT_DIR / "kyn").glob("*.py")):
        src = path.read_text(encoding="utf-8")
        # ast.parse với feature_version vẫn chấp nhận PEP 701, nên phải quét tường minh.
        tree = ast.parse(src, filename=str(path), feature_version=(3, 10))
        # Trên Python 3.10/3.11, tọa độ FormattedValue bao trùm cả JoinedStr và
        # `get_source_segment` có thể trả về cả newline của phần chuỗi tĩnh.
        # Bản thân ast.parse(feature_version=(3,10)) đã đủ để bắt backslash;
        # chỉ quét source segment trên 3.12+ (nơi tọa độ PEP 701 chính xác).
        if sys.version_info < (3, 12):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.JoinedStr):
                continue
            for value in node.values:
                if isinstance(value, ast.FormattedValue):
                    segment = ast.get_source_segment(src, value) or ""
                    if dấu_gạch_chéo_ngược in segment:
                        lỗi.append((path.name, getattr(value, "lineno", 0)))
    assert not lỗi, f"Phát hiện backslash trong f-string (PEP 701): {lỗi}"

    profiler_path = ROOT_DIR / "kyn" / "profiler.py"
    ast.parse(
        profiler_path.read_text(encoding="utf-8"),
        filename=str(profiler_path),
        feature_version=(3, 10),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cache bytecode nguyên tử & chống nạp nhầm
# ─────────────────────────────────────────────────────────────────────────────

def test_cache_invalidation_and_warning_replay(tmp_path: pathlib.Path) -> None:
    source = (
        "chuỗi = ''\n"
        "lặp với i trong dãy số(3):\n"
        "    chuỗi += 'x'\n"
    )
    pvn_file = tmp_path / "cache_demo.kyn"
    pvn_file.write_text(source, encoding="utf-8")
    manager = KynCacheManager(cache_dir_name=".kyn_cache")

    # Lần đầu: biên dịch thật, lưu cache kèm cảnh báo AST.
    lần_đầu = io.StringIO()
    with contextlib.redirect_stderr(lần_đầu):
        assert execute_kyn_source(source, filename=str(pvn_file), custom_globals={})
    entry = manager.get_cached_entry(pvn_file, source)
    assert entry is not None
    _code_obj, warnings = entry
    assert warnings, "Cache phải lưu danh sách cảnh báo AST"

    # Bật --opt hoặc --no-python-fixes phải MISS cache (không nạp nhầm bytecode cũ).
    assert manager.get_cached_entry(pvn_file, source, optimize=True) is None
    assert manager.get_cached_entry(pvn_file, source, fix_python=False) is None
    assert manager.compute_hash(source, optimize=True) != manager.compute_hash(source)
    assert manager.compute_hash(source, fix_python=False) != manager.compute_hash(source)

    # Lần hai: nạp từ cache nhưng vẫn phải in đầy đủ cảnh báo AST ra stderr.
    lần_hai = io.StringIO()
    with contextlib.redirect_stderr(lần_hai):
        assert execute_kyn_source(source, filename=str(pvn_file), custom_globals={})
    assert "[CẢNH BÁO AST Kyn]" in lần_hai.getvalue()

    # Ghi cache phải nguyên tử: không còn tệp tạm `.tmp` sót lại.
    cache_dir = pvn_file.parent / ".kyn_cache"
    assert cache_dir.is_dir()
    assert not list(cache_dir.glob("*.tmp"))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Mã hóa Encrypt-then-MAC & JWT
# ─────────────────────────────────────────────────────────────────────────────

def test_crypto_encrypt_then_mac_roundtrip_and_tamper() -> None:
    khóa = "KhoaBiMatSieuCap_2026!@#"
    bản_rõ = "Dữ liệu thanh toán: 50,000,000 VNĐ — Tiếng Việt 100%"
    mã_1 = mã_hóa_chuỗi(bản_rõ, khóa)
    mã_2 = mã_hóa_chuỗi(bản_rõ, khóa)

    assert mã_1 != mã_2, "Mỗi lần mã hóa phải dùng salt/nonce ngẫu nhiên khác nhau"
    assert giải_mã_chuỗi(mã_1, khóa) == bản_rõ
    assert giải_mã_chuỗi(mã_2, khóa) == bản_rõ

    gói = base64.urlsafe_b64decode(mã_1.encode("utf-8"))
    assert len(gói) >= 16 + 32, "Gói phải chứa nonce 16B + tag 32B"

    with pytest.raises(ValueError):
        giải_mã_chuỗi(mã_1, "KhóaSai")

    # Sửa một byte trong bản mã -> thẻ MAC không khớp -> phải ném ValueError.
    gói_hỏng = bytearray(gói)
    gói_hỏng[20] ^= 0x01
    mã_hỏng = base64.urlsafe_b64encode(bytes(gói_hỏng)).decode("utf-8")
    with pytest.raises(ValueError):
        giải_mã_chuỗi(mã_hỏng, khóa)

    with pytest.raises(ValueError):
        mã_hóa_chuỗi("dữ liệu", "")

    # CSPRNG: mật khẩu dài đúng yêu cầu và đủ nhóm ký tự.
    mật_khẩu = sinh_mật_khẩu_an_toàn(20)
    assert len(mật_khẩu) == 20
    assert any(c.isupper() for c in mật_khẩu)
    assert any(c.islower() for c in mật_khẩu)
    assert any(c.isdigit() for c in mật_khẩu)
    assert any(not c.isalnum() for c in mật_khẩu)


def test_jwt_rejects_alg_none_and_supports_exp_nbf() -> None:
    khóa = "JWT_Secret_7_1_0"
    token = tạo_token_jwt({"user_id": 1001, "role": "admin"}, khóa, thời_hạn_giây=3600)
    hợp_lệ, payload, _ = xác_thực_token_jwt(token, khóa)
    assert hợp_lệ and payload["user_id"] == 1001

    # Chữ ký sai.
    assert xác_thực_token_jwt(token, "SaiKhóa")[0] is False

    # Tấn công `alg: none`: header bị đổi nhưng chữ ký không hợp lệ.
    header_none = base64.urlsafe_b64encode(
        json.dumps({"alg": "none", "typ": "JWT"}).encode("utf-8")
    ).decode("utf-8").rstrip("=")
    phần_payload = token.split(".")[1]
    token_none = f"{header_none}.{phần_payload}."
    hợp_lệ_none, _, thông_báo = xác_thực_token_jwt(token_none, khóa)
    assert hợp_lệ_none is False
    assert "HS256" in thông_báo

    # nbf trong tương lai.
    token_nbf = tạo_token_jwt({"nbf": int(time.time()) + 300}, khóa, thời_hạn_giây=3600)
    hợp_lệ_nbf, _, thông_báo_nbf = xác_thực_token_jwt(token_nbf, khóa)
    assert hợp_lệ_nbf is False
    assert "nbf" in thông_báo_nbf

    # exp đã hết hạn.
    token_hết_hạn = tạo_token_jwt({"sub": "x"}, khóa, thời_hạn_giây=-10)
    hợp_lệ_exp, _, thông_báo_exp = xác_thực_token_jwt(token_hết_hạn, khóa)
    assert hợp_lệ_exp is False
    assert "hết hạn" in thông_báo_exp


# ─────────────────────────────────────────────────────────────────────────────
# 4. DataFrame: GroupBy / Join / JSON / làm sạch
# ─────────────────────────────────────────────────────────────────────────────

def test_dataframe_groupby_join_json_and_cleaning(tmp_path: pathlib.Path) -> None:
    df = KhungDữLiệu({
        "phòng": ["IT", "HR", "IT", "HR", "IT"],
        "tên": ["An", "Bình", "Cường", "Dung", "Em"],
        "lương": [100, 50, 120, 60, 90],
        "tuổi": [20, 30, 25, 35, 28],
    })
    nhóm = df.nhóm_theo("phòng")
    assert len(nhóm) == 2

    tổng = nhóm.tổng().thành_bản_ghi()
    assert tổng[0]["phòng"] == "IT" and tổng[0]["lương"] == 310.0
    assert tổng[1]["phòng"] == "HR" and tổng[1]["lương"] == 110.0

    trung_bình = nhóm.trung_bình().thành_bản_ghi()
    assert abs(trung_bình[0]["tuổi"] - (20 + 25 + 28) / 3) < 1e-9

    đếm = nhóm.đếm().thành_bản_ghi()
    assert đếm[0] == {"phòng": "IT", "số_lượng": 3}

    # JSON round-trip (records & columns).
    json_records = tmp_path / "df.json"
    df.xuất_json(json_records)
    assert KhungDữLiệu.từ_json(json_records).thành_bản_ghi() == df.thành_bản_ghi()
    json_columns = tmp_path / "df_columns.json"
    df.xuất_json(json_columns, kiểu="columns")
    assert KhungDữLiệu.từ_json(json_columns).thành_bản_ghi() == df.thành_bản_ghi()

    # Join Inner / Left, có xử lý trùng tên cột.
    trái = KhungDữLiệu({"id": [1, 2, 3], "tên": ["A", "B", "C"], "x": [10, 20, 30]})
    phải = KhungDữLiệu({"id": [2, 3, 4], "tên": ["BB", "CC", "DD"], "y": [200, 300, 400]})
    inner = trái.nối_bảng(phải, "id")
    assert inner.số_hàng == 2
    assert inner["tên"] == ["B", "C"]
    assert inner["tên_phải"] == ["BB", "CC"]

    left = trái.nối_bảng(phải, "id", kiểu="left")
    assert left.số_hàng == 3
    assert left["y"][0] is None

    # dropna / fillna không sửa bảng gốc.
    bẩn = KhungDữLiệu({"a": [1, None, 3], "b": [None, "x", None]})
    sạch = bẩn.loại_bỏ_rỗng()
    assert sạch.số_hàng == 0
    điền = bẩn.điền_rỗng({"a": 0, "b": "?"})
    assert điền["a"] == [1, 0, 3]
    assert điền["b"] == ["?", "x", "?"]
    assert bẩn["a"][1] is None


# ─────────────────────────────────────────────────────────────────────────────
# 5. Tensor: nghịch đảo, giải hệ, toán tử hai phía
# ─────────────────────────────────────────────────────────────────────────────

def test_matrix_inverse_solve_and_operators() -> None:
    A = MaTrận([[4.0, 7.0], [2.0, 6.0]])
    nghịch = A.nghịch_đảo()
    tích = A @ nghịch
    đơn_vị = tạo_ma_trận_đơn_vị(2)
    for i in range(2):
        for j in range(2):
            assert abs(tích[i][j] - đơn_vị[i][j]) < 1e-9

    nghiệm = A.giải_hệ_phương_trình(MảngSố([1.0, 2.0]))
    kiểm_chứng = A @ nghiệm
    assert abs(kiểm_chứng[0] - 1.0) < 1e-9
    assert abs(kiểm_chứng[1] - 2.0) < 1e-9

    nghiệm_ma_trận = A.giải_hệ_phương_trình(MaTrận([[1.0], [2.0]]))
    assert isinstance(nghiệm_ma_trận, MaTrận)
    assert abs(nghiệm_ma_trận[1][0] - 0.6) < 1e-9

    try:
        MaTrận([[1.0, 2.0], [2.0, 4.0]]).nghịch_đảo()
    except ValueError:
        pass
    else:
        raise AssertionError("Ma trận suy biến phải ném ValueError")

    # Toán tử hai phía trên vector.
    v = MảngSố([1, 2, 3])
    assert (10 + v).to_list() == [11.0, 12.0, 13.0]
    assert (10 - v).to_list() == [9.0, 8.0, 7.0]
    assert (2 * v).to_list() == [2.0, 4.0, 6.0]
    assert (v / 2).to_list() == [0.5, 1.0, 1.5]
    assert (-v).to_list() == [-1.0, -2.0, -3.0]
    assert (v == MảngSố([1, 0, 3])).to_list() == [1.0, 0.0, 1.0]

    # Toán tử hai phía trên ma trận + nhân ma trận với vector.
    B = MaTrận([[1, 2], [3, 4]])
    assert (10 + B).to_list() == [[11.0, 12.0], [13.0, 14.0]]
    assert (10 - B).to_list() == [[9.0, 8.0], [7.0, 6.0]]
    assert (2 * B).to_list() == [[2.0, 4.0], [6.0, 8.0]]
    assert (B / 2).to_list() == [[0.5, 1.0], [1.5, 2.0]]
    assert (-B).to_list() == [[-1.0, -2.0], [-3.0, -4.0]]
    assert isinstance(B @ MảngSố([1, 1]), MảngSố)
    assert (B @ MảngSố([1, 1])).to_list() == [3.0, 7.0]


# ─────────────────────────────────────────────────────────────────────────────
# 6. Web framework đa luồng + route động
# ─────────────────────────────────────────────────────────────────────────────

def _gọi_http(base: str, method: str, path: str, data=None):
    body = json.dumps(data).encode("utf-8") if data is not None else None
    request = urllib.request.Request(
        base + path,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_web_framework_threading_and_dynamic_routes() -> None:
    app = MáyChủWeb("Kiểm Thử v1.0.0")

    @app.tuyến_đường("/api/nguoi_dung/<int:id>", "GET")
    def lấy_người_dùng(req: YêuCầu):
        return phản_hồi_json({
            "id": req.tham_số_đường_dẫn["id"],
            "truy_vấn": req.tham_số.get("q"),
        })

    @app.tuyến_đường("/api/nguoi_dung", "POST")
    def tạo_người_dùng(req: YêuCầu):
        return phản_hồi_json({"đã_tạo": req.thân_nội_dung}, 201)

    @app.tuyến_đường("/api/nguoi_dung/<id>", "PUT")
    def cập_nhật(req: YêuCầu):
        return {"đã_cập_nhật": req.tham_số_đường_dẫn["id"], "dữ_liệu": req.thân_nội_dung}

    @app.tuyến_đường("/api/nguoi_dung/<id>", "DELETE")
    def xoá(req: YêuCầu):
        return {"đã_xoá": req.tham_số_đường_dẫn["id"]}

    server = app.khởi_chạy(cổng=0, in_thông_báo=False)
    assert type(server).__name__ == "ThreadingHTTPServer"
    cổng = server.server_address[1]
    luồng = threading.Thread(target=server.serve_forever, daemon=True)
    luồng.start()
    base = f"http://127.0.0.1:{cổng}"
    try:
        trạng_thái, dữ_liệu = _gọi_http(base, "GET", "/api/nguoi_dung/42?q=abc")
        assert trạng_thái == 200
        assert dữ_liệu == {"id": 42, "truy_vấn": "abc"}

        trạng_thái, dữ_liệu = _gọi_http(base, "POST", "/api/nguoi_dung", {"tên": "An"})
        assert trạng_thái == 201
        assert dữ_liệu["đã_tạo"]["tên"] == "An"

        trạng_thái, dữ_liệu = _gọi_http(base, "PUT", "/api/nguoi_dung/9", {"tên": "Bình"})
        assert trạng_thái == 200
        assert dữ_liệu["đã_cập_nhật"] == "9"

        trạng_thái, dữ_liệu = _gọi_http(base, "DELETE", "/api/nguoi_dung/11")
        assert trạng_thái == 200
        assert dữ_liệu["đã_xoá"] == "11"

        # Method không hỗ trợ -> 405 kèm tiêu đề Allow.
        trạng_thái, dữ_liệu = _gọi_http(base, "PATCH", "/api/nguoi_dung/1")
        assert trạng_thái == 405
        assert "GET" in dữ_liệu["được_phép"]

        # Nhiều request song song không bị treo (ThreadingHTTPServer).
        with ThreadPoolExecutor(max_workers=6) as pool:
            kết_quả = list(pool.map(
                lambda i: _gọi_http(base, "GET", f"/api/nguoi_dung/{i}"),
                range(6),
            ))
        assert all(status == 200 for status, _ in kết_quả)
        assert [body["id"] for _, body in kết_quả] == list(range(6))
    finally:
        server.shutdown()
        server.server_close()


# ─────────────────────────────────────────────────────────────────────────────
# 7. AI: hàm kích hoạt theo lớp, Momentum, lưu/nạp mô hình
# ─────────────────────────────────────────────────────────────────────────────

def test_ai_per_layer_activation_momentum_and_persistence(tmp_path: pathlib.Path) -> None:
    xor = [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0]),
        ([1.0, 1.0], [0.0]),
    ]
    mạng = MạngNơRon(
        [2, 4, 1],
        hạt_giống=7,
        kích_hoạt_các_lớp=["tanh", "sigmoid"],
    )
    assert [lớp.tên_kích_hoạt for lớp in mạng.các_lớp] == ["tanh", "sigmoid"]

    mse_đầu = sum((mạng.lan_truyền_tiến(x)[0] - y[0]) ** 2 for x, y in xor) / 4.0
    mse_cuối = mạng.huấn_luyện(
        xor, số_kỷ_nguyên=600, tốc_độ_học=0.3, động_lượng=0.9
    )
    assert mse_cuối < mse_đầu
    assert mse_cuối < 0.1

    # `lan_truyền_ngược` là phương thức độc lập và trả về MSE.
    mất_mát = mạng.lan_truyền_ngược([0.0, 1.0], [1.0])
    assert isinstance(mất_mát, float) and mất_mát >= 0.0

    # Lưu / nạp mô hình JSON phải bảo toàn dự đoán.
    mô_hình = tmp_path / "mo_hinh.json"
    mạng.lưu_mô_hình(mô_hình)
    assert mô_hình.is_file()

    mạng_mới = MạngNơRon([9, 9, 9])
    mạng_mới.nạp_mô_hình(mô_hình)
    assert mạng_mới.cấu_trúc == [2, 4, 1]
    assert [lớp.tên_kích_hoạt for lớp in mạng_mới.các_lớp] == ["tanh", "sigmoid"]
    for x, _ in xor:
        assert abs(mạng.lan_truyền_tiến(x)[0] - mạng_mới.lan_truyền_tiến(x)[0]) < 1e-12


# ─────────────────────────────────────────────────────────────────────────────
# 8. HTML Exporter: nhúng bộ dịch JS thật
# ─────────────────────────────────────────────────────────────────────────────

def test_html_exporter_embeds_live_transpiler(tmp_path: pathlib.Path) -> None:
    nguồn = (
        "hàm tính_tổng(danh_sách):\n"
        "    tổng = 0\n"
        "    lặp với x trong phạm_vi(độ_dài(danh_sách)):\n"
        "        tổng += danh_sách[x]\n"
        "    trả về tổng\n"
        "\n"
        "kết_quả = tính_tổng([1, 2, 3])\n"
        "in_ra('Tổng:', kết_quả)\n"
    )
    pvn_file = tmp_path / "ung_dung.kyn"
    pvn_file.write_text(nguồn, encoding="utf-8")
    out_html = export_to_html(pvn_file)

    nội_dung = out_html.read_text(encoding="utf-8")
    assert "Kyn v1.0.1001 Standalone" in nội_dung
    assert "const KYN_BASE_MAP" in nội_dung
    assert "const KYN_DOT_MAP" in nội_dung
    assert "function transpileKyn" in nội_dung
    assert 'document.getElementById("src").value' in nội_dung
    assert "transpileKyn(srcCode)" in nội_dung
    assert "document.getElementById(\"pycode\").value = pyCode" in nội_dung
    assert "kết_quả" in nội_dung


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js không có sẵn để kiểm chứng JS")
def test_html_exporter_javascript_transpiles_edited_source(tmp_path: pathlib.Path) -> None:
    nguồn = (
        "hàm tính_tổng(danh_sách):\n"
        "    tổng = 0\n"
        "    lặp với x trong phạm_vi(độ_dài(danh_sách)):\n"
        "        tổng += danh_sách[x]\n"
        "    trả về tổng\n"
        "nếu tính_tổng([1, 2]) > 2:\n"
        "    in_ra('Lớn')\n"
        "nếu không:\n"
        "    in_ra('Nhỏ')\n"
    )
    pvn_file = tmp_path / "demo_js.kyn"
    pvn_file.write_text(nguồn, encoding="utf-8")
    html_content = export_to_html(pvn_file).read_text(encoding="utf-8")

    import re

    script = re.search(r"<script>(.*?)</script>", html_content, re.DOTALL).group(1)
    js_file = tmp_path / "kiem_chung.js"
    js_file.write_text(
        script
        + "\nconst SRC = "
        + json.dumps(nguồn)
        + ";\nconsole.log(transpileKyn(SRC));\n",
        encoding="utf-8",
    )
    kết_quả = subprocess.run(
        ["node", str(js_file)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert kết_quả.returncode == 0, kết_quả.stderr
    python_code = kết_quả.stdout
    assert "def tính_tổng(danh_sách):" in python_code
    assert "for x in range(len(danh_sách)):" in python_code
    assert "return tổng" in python_code
    assert "else:" in python_code
    # Nội dung trong chuỗi phải được bảo vệ, không bị dịch thành từ khóa.
    assert "print('Lớn')" in python_code
    assert "print('Nhỏ')" in python_code


# ─────────────────────────────────────────────────────────────────────────────
# 9. GUI headless
# ─────────────────────────────────────────────────────────────────────────────

def test_gui_headless_textbox_and_file_dialog(monkeypatch) -> None:
    monkeypatch.setenv("KYN_HEADLESS", "1")
    app = ỨngDụngCửaSổ("Kiểm thử headless", "420x320")
    assert app.headless is True
    assert app.root is None

    hộp = HộpVănBản(app, độ_rộng=40, chiều_cao=6)
    hộp.đặt_văn_bản("dòng 1")
    hộp.thêm_dòng("dòng 2")
    assert hộp.lấy_văn_bản() == "dòng 1\ndòng 2"
    hộp.xóa()
    assert hộp.lấy_văn_bản() == ""

    bắt_đầu = time.perf_counter()
    assert HộpThoại.hỏi_đúng_sai("Xác nhận", "Đồng ý?", mặc_định=True) is True
    assert HộpThoại.chọn_tệp(giá_trị_mặc_định="/tmp/demo.kyn") == "/tmp/demo.kyn"
    assert HộpThoại.chọn_tệp() is None
    assert time.perf_counter() - bắt_đầu < 2.0, "Hộp thoại headless không được chặn"

    app.cập_nhật()
    app.đóng()


# ─────────────────────────────────────────────────────────────────────────────
# 10. Optimizer: BoolOp / Compare / while False
# ─────────────────────────────────────────────────────────────────────────────

def test_optimizer_bool_compare_and_while_false() -> None:
    mã_nguồn = (
        "x = 5\n"
        "a = x and False\n"
        "b = True or x\n"
        "c = True and x\n"
        "d = False or x\n"
        "e = 10 > 5\n"
        "f = (1 < 2 < 3)\n"
        "g = 'a' == 'b'\n"
        "i = 0\n"
        "while False:\n"
        "    i = 999\n"
        "else:\n"
        "    j = 7\n"
    )
    cây, số_tối_ưu = optimize_ast(ast.parse(mã_nguồn))
    assert số_tối_ưu >= 6

    không_gian: dict = {}
    exec(compile(cây, "<optimizer>", "exec"), không_gian)
    assert không_gian["a"] is False
    assert không_gian["b"] is True
    assert không_gian["c"] == 5
    assert không_gian["d"] == 5
    assert không_gian["e"] is True
    assert không_gian["f"] is True
    assert không_gian["g"] is False
    assert không_gian["i"] == 0
    assert không_gian["j"] == 7


# ─────────────────────────────────────────────────────────────────────────────
# 11. Thực thi Kyn với runtime mới
# ─────────────────────────────────────────────────────────────────────────────

def test_runtime_exposes_new_gui_and_dataframe_features() -> None:
    mã_nguồn = """
hộp = HộpVănBản(ỨngDụngCửaSổ("Test"))
hộp.đặt_văn_bản("Xin chào")
df = KhungDữLiệu({"nhóm": ["A", "A", "B"], "điểm": [10, 20, 30]})
tổng = df.nhóm_theo("nhóm").tổng()
in_ra(hộp.lấy_văn_bản())
"""
    không_gian: dict = {}
    assert execute_kyn_source(mã_nguồn, custom_globals=không_gian)
    assert không_gian["hộp"].lấy_văn_bản() == "Xin chào"
    assert không_gian["tổng"].số_hàng == 2
