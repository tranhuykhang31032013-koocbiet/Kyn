"""
Bộ kiểm thử gia cố sâu cho Kyn v7.3.0 (`tests/test_v72_hardening.py`).

Tập trung vào các lỗi thực tế đã được đại tu:
- Xung đột từ điển `in` (toán tử Python) vs `in(...)` (print).
- Reverse transpiler: round-trip ngữ nghĩa, bảo toàn định danh người dùng.
- Linter tĩnh: bẫy ngữ nghĩa, an ninh, import thừa, builtin shadowing.
- Web IDE: giới hạn body, JSON lỗi, 405/404, route hợp lệ.
- Cache: tệp hỏng tự xóa, thống kê và prune.
- Demo GUI chạy headless.
"""

import contextlib
import http.client
import io
import json
import os
import pathlib
import sys
import threading
import time

from kyn.cache import KynCacheManager
from kyn.cli import check_kyn_source, execute_kyn_source
from kyn.linter import CẢNH_BÁO, LỖI, lint_source
from kyn.transpiler import python_to_kyn
from kyn.web_server import start_web_ide

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


def _chạy_bắt_stdout(mã_kyn: str, filename: str = "<test>") -> str:
    """Thực thi mã Kyn và trả về stdout đã bắt."""
    bộ_đệm = io.StringIO()
    with contextlib.redirect_stdout(bộ_đệm):
        ok = execute_kyn_source(mã_kyn, filename=filename, custom_globals={})
    assert ok
    return bộ_đệm.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# 1. Toán tử `in` vs print `in(...)`
# ─────────────────────────────────────────────────────────────────────────────

def test_python_in_operator_is_not_translated_to_print() -> None:
    mã = "for x in [1, 2, 3]:\n    in_ra(x)\n"
    ok, code, *_ = check_kyn_source(mã)
    assert ok
    assert "for x in [1, 2, 3]:" in code
    assert "print(x)" in code
    assert "print [1, 2, 3]" not in code

    mã_so_sánh = (
        "a = [1, 2]\n"
        "in_ra(1 in a, 3 not in a)\n"
        "b = [x for x in a if x in a]\n"
        "in_ra(b)\n"
    )
    ok, code, *_ = check_kyn_source(mã_so_sánh)
    assert ok
    assert "1 in a, 3 not in a" in code
    assert "for x in a if x in a" in code
    assert _chạy_bắt_stdout(mã_so_sánh) == "True True\n[1, 2]\n"


def test_in_call_still_prints() -> None:
    assert _chạy_bắt_stdout('in("Xin chào")\n') == "Xin chào\n"
    assert _chạy_bắt_stdout('in ra("Xin chào")\n') == "Xin chào\n"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Reverse transpiler
# ─────────────────────────────────────────────────────────────────────────────

def test_reverse_roundtrip_preserves_semantics() -> None:
    cases = {
        "control": (
            "x = 3\n"
            "if x > 2:\n"
            "    print('big')\n"
            "elif x == 2:\n"
            "    print('two')\n"
            "else:\n"
            "    print('small')\n"
            "for i in range(3):\n"
            "    print(i)\n"
            "else:\n"
            "    print('done')\n"
        ),
        "membership": (
            "a = [1, 2, 3]\n"
            "print(1 in a, 4 not in a, None is None, None is not 1)\n"
            "print([x for x in a if x not in [2]])\n"
        ),
        "functions": (
            "def add(a, b=2, *args, **kwargs):\n"
            "    return a + b + sum(args) + sum(kwargs.values())\n"
            "print(add(1, 3, 4, 5, k=6))\n"
        ),
        "classes": (
            "class Animal:\n"
            "    def __init__(self, name):\n"
            "        self.name = name\n"
            "    def speak(self):\n"
            "        return self.name\n"
            "class Dog(Animal):\n"
            "    def speak(self):\n"
            "        return super().speak() + ' woof'\n"
            "print(Dog('Rex').speak())\n"
        ),
    }
    for name, py in cases.items():
        pvn = python_to_kyn(py)
        ok, code, *_ = check_kyn_source(pvn)
        assert ok, f"{name}: {code}\n--- Kyn ---\n{pvn}"
        bộ_đệm_py, bộ_đệm_vn = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(bộ_đệm_py):
            exec(compile(py, f"<py_{name}>", "exec"), {})
        with contextlib.redirect_stdout(bộ_đệm_vn):
            assert execute_kyn_source(pvn, filename=f"<vn_{name}>", custom_globals={})
        assert bộ_đệm_vn.getvalue() == bộ_đệm_py.getvalue(), name


def test_reverse_preserves_user_defined_builtin_names() -> None:
    py = "def list(range):\n    return range\nprint(list(3))\n"
    pvn = python_to_kyn(py)
    assert "hàm list(range):" in pvn
    assert "trả về range" in pvn
    assert "in_ra(list(3))" in pvn
    ok, code, *_ = check_kyn_source(pvn)
    assert ok
    assert "def list(range):" in code


def test_reverse_does_not_touch_strings_comments_or_attributes() -> None:
    py = (
        "# print(1) trong comment không được dịch\n"
        "s = 'print(1) in list'\n"
        "obj.print = 1\n"
        "print(s, obj.print)\n"
    )
    pvn = python_to_kyn(py)
    assert "# print(1) trong comment không được dịch" in pvn
    assert "'print(1) in list'" in pvn
    assert "obj.print" in pvn
    assert "in_ra(s, obj.print)" in pvn


# ─────────────────────────────────────────────────────────────────────────────
# 3. Linter
# ─────────────────────────────────────────────────────────────────────────────

def test_linter_detects_core_smells() -> None:
    mã = (
        "nhập os\n"
        "nhập sys\n"
        "hàm f(x=[]):\n"
        "    thử:\n"
        "        giá_trị = eval('1+1')\n"
        "    ngoại_trừ:\n"
        "        không_làm_gì\n"
        "    nếu x == None:\n"
        "        khẳng_định (x, 'x phải khác None')\n"
        "    trả_về giá_trị\n"
    )
    chẩn_đoán = lint_source(mã, filename="<bad>")
    mã_lỗi = {c.mã for c in chẩn_đoán}
    assert {"E001", "E003", "E004", "E005", "S001", "W004"}.issubset(mã_lỗi)
    assert all(c.dòng >= 1 for c in chẩn_đoán)
    assert any(c.mức_độ == LỖI for c in chẩn_đoán)


def test_linter_clean_code_has_no_errors() -> None:
    mã = (
        "hàm tính_tổng(danh_sách):\n"
        "    tổng = 0\n"
        "    lặp với x trong danh_sách:\n"
        "        tổng += x\n"
        "    trả_về tổng\n"
        "\n"
        "in_ra(tính_tổng([1, 2, 3]))\n"
    )
    chẩn_đoán = lint_source(mã, filename="<clean>")
    assert not [c for c in chẩn_đoán if c.mức_độ == LỖI]
    assert not chẩn_đoán


def test_linter_detects_import_builtin_and_style_issues() -> None:
    mã = (
        "từ math nhập sqrt\n"
        "list = [1, 2, 3]\n"
        "def f():\n"
        "    return 1\n"
    ) + "x = 1  \n" + ("y = 1\n" * 1)
    chẩn_đoán = lint_source(mã, filename="<style>")
    mã_cảnh_báo = {c.mã for c in chẩn_đoán if c.mức_độ == CẢNH_BÁO}
    assert "W004" in mã_cảnh_báo  # import thừa
    assert "W005" in mã_cảnh_báo  # che khuất builtin list
    assert "W009" in {c.mã for c in chẩn_đoán}  # khoảng trắng cuối dòng


def test_linter_syntax_error_is_reported() -> None:
    chẩn_đoán = lint_source("hàm f(:\n", filename="<syntax>")
    assert len(chẩn_đoán) == 1
    assert chẩn_đoán[0].mã == "E000"
    assert chẩn_đoán[0].mức_độ == LỖI


def test_linter_directory_discovers_pvn_files(tmp_path: pathlib.Path) -> None:
    (tmp_path / "a.kyn").write_text("in_ra(1)" + chr(10), encoding="utf-8")
    (tmp_path / "b.kyn").write_text("in_ra(2)" + chr(10), encoding="utf-8")
    import subprocess

    kết_quả = subprocess.run(
        [sys.executable, "-m", "kyn", "lint", str(tmp_path)],
        cwd=ROOT_DIR, capture_output=True, text=True, encoding="utf-8",
    )
    assert kết_quả.returncode == 0
    assert "2 tệp" in kết_quả.stdout


def test_kyn_test_discovers_pvn_and_kiem_thu(tmp_path: pathlib.Path) -> None:
    trực_tiếp = tmp_path / "test_nhanh.kyn"
    trực_tiếp.write_text(
        "khẳng_định 1 + 1 == 2, 'toán'" + chr(10) + "in_ra('ok')" + chr(10),
        encoding="utf-8",
    )
    import subprocess

    kết_quả = subprocess.run(
        [sys.executable, "-m", "kyn", "test", str(trực_tiếp)],
        cwd=ROOT_DIR, capture_output=True, text=True, encoding="utf-8",
    )
    assert kết_quả.returncode == 0
    assert "1 đạt" in kết_quả.stdout


def test_linter_cli_json_and_exit_codes(tmp_path: pathlib.Path) -> None:
    tệp_sạch = tmp_path / "sạch.kyn"
    tệp_sạch.write_text("in_ra(1)\n", encoding="utf-8")
    tệp_bẩn = tmp_path / "bẩn.kyn"
    tệp_bẩn.write_text("hàm f(x=[]):\n    trả_về x\n", encoding="utf-8")

    import subprocess

    kết_quả_sạch = subprocess.run(
        [sys.executable, "-m", "kyn", "lint", str(tệp_sạch), "--json"],
        cwd=ROOT_DIR, capture_output=True, text=True, encoding="utf-8",
    )
    assert kết_quả_sạch.returncode == 0
    dữ_liệu = json.loads(kết_quả_sạch.stdout)
    assert dữ_liệu[0]["số_lỗi"] == 0

    kết_quả_bẩn = subprocess.run(
        [sys.executable, "-m", "kyn", "lint", str(tệp_bẩn), "--strict"],
        cwd=ROOT_DIR, capture_output=True, text=True, encoding="utf-8",
    )
    assert kết_quả_bẩn.returncode == 1


# ─────────────────────────────────────────────────────────────────────────────
# 4. Web IDE hardening
# ─────────────────────────────────────────────────────────────────────────────

class _MáyChủIDE:
    def __enter__(self):
        self.server = start_web_ide(port=0, open_browser=False)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def gọi(self, method: str, path: str, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        h = {"Content-Type": "application/json"}
        if headers:
            h.update(headers)
        conn.request(method, path, body=payload, headers=h)
        resp = conn.getresponse()
        dữ_liệu = resp.read().decode("utf-8")
        conn.close()
        return resp.status, resp.getheader("Allow"), dữ_liệu


def test_web_ide_valid_routes_and_json_errors() -> None:
    with _MáyChủIDE() as ide:
        trạng_thái, _, body = ide.gọi("GET", "/")
        assert trạng_thái == 200
        assert "Kyn Web IDE" in body
        token = ide.server.kyn_ide_token
        auth = {"X-Kyn-Token": token}

        trạng_thái, _, body = ide.gọi("POST", "/api/run", {"code": "in_ra('OK')\n"}, auth)
        assert trạng_thái == 200
        data = json.loads(body)
        assert data["success"] is True and "OK" in data["output"]

        trạng_thái, _, body = ide.gọi("POST", "/api/format", {"code": "in_ra( 1 )\n"}, auth)
        assert trạng_thái == 200
        assert "formatted" in json.loads(body)

        trạng_thái, _, body = ide.gọi("GET", "/khong-ton-tai")
        assert trạng_thái == 404

        trạng_thái, allow, _ = ide.gọi("PUT", "/api/run")
        assert trạng_thái == 405
        assert "POST" in allow


def test_web_framework_rejects_oversized_body() -> None:
    from kyn.web_framework import MáyChủWeb, YêuCầu, phản_hồi_json

    app = MáyChủWeb("body-limit", max_body_bytes=10)

    @app.tuyến_đường("/api", "POST")
    def nhận(req: YêuCầu):
        return phản_hồi_json({"ok": True})

    server = app.khởi_chạy(cổng=0, in_thông_báo=False)
    luồng = threading.Thread(target=server.serve_forever, daemon=True)
    luồng.start()
    cổng = server.server_address[1]
    try:
        conn = http.client.HTTPConnection("127.0.0.1", cổng, timeout=5)
        body = b"x" * 50
        conn.request("POST", "/api", body=body, headers={"Content-Type": "text/plain"})
        resp = conn.getresponse()
        assert resp.status == 413
        resp.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        luồng.join(timeout=2)


def test_web_framework_static_route_reports_405() -> None:
    from kyn.web_framework import MáyChủWeb, PhảnHồi, YêuCầu, phản_hồi_json

    app = MáyChủWeb("static-405")

    @app.tuyến_đường("/co-dinh", "GET")
    def lấy(req: YêuCầu):
        return phản_hồi_json({"ok": True})

    phản_hồi = app.xử_lý_yêu_cầu(YêuCầu("/co-dinh", "PATCH", {}))
    assert isinstance(phản_hồi, PhảnHồi)
    assert phản_hồi.mã_trạng_thái == 405
    assert "GET" in phản_hồi.tiêu_đề.get("Allow", "")


def test_web_ide_rejects_bad_json_and_large_body() -> None:
    with _MáyChủIDE() as ide:
        token = ide.server.kyn_ide_token
        conn = http.client.HTTPConnection("127.0.0.1", ide.port, timeout=5)
        conn.request(
            "POST", "/api/run", body=b"{khong-phai-json",
            headers={"Content-Type": "application/json", "Content-Length": "16", "X-Kyn-Token": token},
        )
        resp = conn.getresponse()
        assert resp.status == 400
        resp.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", ide.port, timeout=5)
        conn.putrequest("POST", "/api/run")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "2000000")
        conn.putheader("X-Kyn-Token", token)
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 413
        resp.read()
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Cache hardening
# ─────────────────────────────────────────────────────────────────────────────

def test_cache_corrupt_entry_is_removed(tmp_path: pathlib.Path) -> None:
    nguồn = tmp_path / "demo.kyn"
    mã = "in_ra(1)\n"
    nguồn.write_text(mã, encoding="utf-8")
    quản_lý = KynCacheManager()
    ok, code, *_ = check_kyn_source(mã, filename=str(nguồn))
    assert ok
    quản_lý.save_cached_code(nguồn, mã, compile(code, str(nguồn), "exec"))
    tệp_cache = list((tmp_path / ".kyn_cache").glob("*.pyc"))
    assert len(tệp_cache) == 1
    tệp_cache[0].write_bytes(b"day-la-du-lieu-hong")
    assert quản_lý.get_cached_entry(nguồn, mã) is None
    assert not tệp_cache[0].exists(), "Cache hỏng phải bị xóa để lần sau biên dịch lại"


def test_cache_stats_and_prune(tmp_path: pathlib.Path) -> None:
    nguồn = tmp_path / "demo.kyn"
    mã = "in_ra(1)\n"
    nguồn.write_text(mã, encoding="utf-8")
    quản_lý = KynCacheManager()
    ok, code, *_ = check_kyn_source(mã, filename=str(nguồn))
    assert ok
    quản_lý.save_cached_code(nguồn, mã, compile(code, str(nguồn), "exec"))

    thống_kê = quản_lý.cache_stats(tmp_path)
    assert thống_kê["số_tệp"] == 1
    assert thống_kê["tổng_byte"] > 0

    # Đặt mtime về 10 ngày trước rồi prune theo tuổi.
    for f in (tmp_path / ".kyn_cache").glob("*.pyc"):
        cũ = time.time() - 10 * 86400
        os.utime(f, (cũ, cũ))
    đã_xóa = quản_lý.prune_cache(tmp_path, max_age_days=1)
    assert đã_xóa == 1
    assert quản_lý.cache_stats(tmp_path)["số_tệp"] == 0


# ─────────────────────────────────────────────────────────────────────────────
# 6. Demo GUI headless
# ─────────────────────────────────────────────────────────────────────────────

def test_gui_demo_runs_headless(monkeypatch) -> None:
    monkeypatch.setenv("KYN_HEADLESS", "1")
    mã = (ROOT_DIR / "demo_samples" / "demo_gui_desktop.kyn").read_text(encoding="utf-8")
    bộ_đệm = io.StringIO()
    with contextlib.redirect_stdout(bộ_đệm):
        assert execute_kyn_source(mã, filename="<gui_demo>", custom_globals={})
    assert "GUI đã sẵn sàng" in bộ_đệm.getvalue()
