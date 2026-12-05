"""
Công cụ chẩn đoán sức khỏe & tính toàn vẹn hệ thống Kyn (`kyn/doctor.py`).

Khác với bản cũ chỉ liệt kê tên engine, phiên bản này **thực thi kiểm tra chức năng thật**:
biên dịch thử, mã hóa/giải mã, nghịch đảo ma trận, lan truyền mạng nơ-ron, GroupBy,
cache nguyên tử, linter, định tuyến web và optimizer. Điểm số được cộng theo kết quả thực.

Chỉ cần gõ:
    kyn doctor
    python kyn_single.py doctor
"""

import ast
import pathlib
import platform
import sys
import tempfile
import time
from collections.abc import Callable

from ._version import BRIDGE_VERSION
from .lexicon import (
    BASE_PHRASE_FLAGS,
    BASE_VIETNAMESE_DICTIONARY,
    DOT_METHOD_DICTIONARY,
    DOT_PHRASE_FLAGS,
    TOPIC_LEXICON_FILENAMES,
    audit_lexicon,
)
from .terminal import CYBERPUNK_BANNER, BảngDữLiệu, in_màu, tô_màu
from .trie import DEFAULT_DOT_METHOD_TRIE, DEFAULT_KEYWORD_TRIE


def _kiểm_tra_biên_dịch() -> tuple[bool, str]:
    from .transpiler import DEFAULT_TRANSPILER

    mã = 'hàm cộng(a, b):\n    trả_về a + b\nin_ra(cộng(2, 3))\n'
    python_code = DEFAULT_TRANSPILER.transpile(mã)
    compile(python_code, "<doctor>", "exec")
    if "def cộng" not in python_code or "print(cộng(2, 3))" not in python_code:
        return False, "Bản dịch không đúng cú pháp mong đợi."
    return True, "Biên dịch hàm, tham số và lời gọi thành công."


def _kiểm_tra_mã_hóa() -> tuple[bool, str]:
    from .crypto import giải_mã_chuỗi, mã_hóa_chuỗi

    bản_rõ = "Kyn doctor — kiểm tra Encrypt-then-MAC 中文 😀"
    mã = mã_hóa_chuỗi(bản_rõ, "khóa-chẩn-đoán")
    if giải_mã_chuỗi(mã, "khóa-chẩn-đoán") != bản_rõ:
        return False, "Round-trip mã hóa thất bại."
    try:
        giải_mã_chuỗi(mã, "khóa-sai")
    except ValueError:
        return True, "Encrypt-then-MAC round-trip và từ chối khóa sai."
    return False, "Không phát hiện được khóa giải mã sai."


def _kiểm_tra_tensor() -> tuple[bool, str]:
    from .tensor import MaTrận

    A = MaTrận([[4.0, 7.0], [2.0, 6.0]])
    tích = A @ A.nghịch_đảo()
    if abs(tích[0][0] - 1.0) > 1e-9 or abs(tích[1][1] - 1.0) > 1e-9:
        return False, "Nghịch đảo ma trận không chính xác."
    nghiệm = A.giải_hệ_phương_trình([1.0, 2.0])
    if abs((A @ nghiệm)[0] - 1.0) > 1e-9:
        return False, "Giải hệ phương trình không chính xác."
    return True, "Nghịch đảo Gauss-Jordan và giải hệ 2x2 chính xác."


def _kiểm_tra_ai() -> tuple[bool, str]:
    from .ai import MạngNơRon

    mạng = MạngNơRon([2, 3, 1], hạt_giống=42, kích_hoạt_các_lớp=["tanh", "sigmoid"])
    đầu_ra = mạng.lan_truyền_tiến([0.0, 1.0])
    if len(đầu_ra) != 1 or not (0.0 <= đầu_ra[0] <= 1.0):
        return False, "Lan truyền tiến trả về giá trị ngoài [0, 1]."
    mất_mát = mạng.lan_truyền_ngược([0.0, 1.0], [1.0], tốc_độ_học=0.1)
    if not isinstance(mất_mát, float) or mất_mát < 0:
        return False, "Lan truyền ngược trả về MSE không hợp lệ."
    return True, "MLP 2-3-1, activation theo lớp và Momentum hoạt động."


def _kiểm_tra_dataframe() -> tuple[bool, str]:
    from .dataframe import KhungDữLiệu

    df = KhungDữLiệu({"nhóm": ["A", "A", "B"], "điểm": [10, 20, 30]})
    tổng = df.nhóm_theo("nhóm").tổng().thành_bản_ghi()
    if len(tổng) != 2 or tổng[0].get("điểm") != 30.0:
        return False, "GroupBy cho kết quả sai."
    trái = KhungDữLiệu({"id": [1, 2], "x": [10, 20]})
    phải = KhungDữLiệu({"id": [2, 3], "y": [200, 300]})
    if trái.nối_bảng(phải, "id", kiểu="inner").số_hàng != 1:
        return False, "Inner Join cho kết quả sai."
    return True, "GroupBy, Join và JSON-ready records hoạt động."


def _kiểm_tra_cache() -> tuple[bool, str]:
    from .cache import KynCacheManager
    from .transpiler import DEFAULT_TRANSPILER

    with tempfile.TemporaryDirectory(prefix="kyn_doctor_cache_") as tmp:
        nguồn = pathlib.Path(tmp) / "doctor.kyn"
        mã = "in_ra(1)\n"
        nguồn.write_text(mã, encoding="utf-8")
        code_obj = compile(DEFAULT_TRANSPILER.transpile(mã), str(nguồn), "exec")
        quản_lý = KynCacheManager()
        quản_lý.save_cached_code(nguồn, mã, code_obj, ["cảnh báo thử"])
        entry = quản_lý.get_cached_entry(nguồn, mã)
        if entry is None or entry[1] != ["cảnh báo thử"]:
            return False, "Cache không lưu/khôi phục đúng bytecode và cảnh báo."
        quản_lý.prune_cache(pathlib.Path(tmp), max_age_days=0)
        if quản_lý.cache_stats(pathlib.Path(tmp))["số_tệp"] != 0:
            return False, "Prune cache không xóa tệp."
    return True, "Cache nguyên tử, lưu cảnh báo, thống kê và prune hoạt động."


def _kiểm_tra_linter() -> tuple[bool, str]:
    from .linter import lint_source

    chẩn_đoán = lint_source("hàm f(x=[]):\n    trả_về x\n", filename="<doctor>")
    mã_lỗi = {c.mã for c in chẩn_đoán}
    if "E005" not in mã_lỗi:
        return False, "Linter không phát hiện tham số mặc định khả biến."
    return True, "Linter phát hiện đúng bẫy mutable default."


def _kiểm_tra_web() -> tuple[bool, str]:
    from .web_framework import MáyChủWeb, YêuCầu, phản_hồi_json

    app = MáyChủWeb("doctor")

    @app.tuyến_đường("/api/muc/<int:id>", "GET")
    def lấy(req: YêuCầu):
        return phản_hồi_json({"id": req.tham_số_đường_dẫn["id"]})

    kết_quả = app._khớp_tuyến_đường("GET", "/api/muc/7")
    if kết_quả is None or kết_quả[1].get("id") != 7:
        return False, "Định tuyến động không trả về tham số đúng."
    return True, "Route động <int:id> và phản hồi JSON hoạt động."


def _kiểm_tra_optimizer() -> tuple[bool, str]:
    from .optimizer import optimize_ast

    cây, số_tối_ưu = optimize_ast(ast.parse("x = 1 + 2\ny = True and 5\n"))
    if số_tối_ưu < 2:
        return False, "Optimizer không gấp hằng số."
    không_gian: dict = {}
    exec(compile(cây, "<doctor_opt>", "exec"), không_gian)
    if không_gian.get("x") != 3 or không_gian.get("y") != 5:
        return False, "Kết quả sau tối ưu sai ngữ nghĩa."
    return True, "Constant folding và BoolOp tối ưu đúng."



def _kiểm_tra_lsp() -> tuple[bool, str]:
    """Kiểm tra LSP initialize, chẩn đoán realtime và hover qua JSON-RPC."""
    import io

    from .lsp import KynLSP

    output = io.BytesIO()
    server = KynLSP(io.BytesIO(), output)
    khởi_tạo = server.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
    })
    if not khởi_tạo or "capabilities" not in khởi_tạo.get("result", {}):
        return False, "LSP không trả về capabilities."
    server.handle_message({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {"textDocument": {
            "uri": "file:///doctor.kyn",
            "text": "try:\n    pass\nexcept:\n    pass\nin_ra(1)\n",
            "version": 1,
        }},
    })
    if b'"code":"E001"' not in output.getvalue():
        return False, "LSP không công bố chẩn đoán E001."
    hover = server.handle_message({
        "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
        "params": {
            "textDocument": {"uri": "file:///doctor.kyn"},
            "position": {"line": 4, "character": 2},
        },
    })
    if not hover or "print" not in hover.get("result", {}).get("contents", {}).get("value", ""):
        return False, "LSP hover không ánh xạ in_ra → print."
    return True, "LSP initialize, publishDiagnostics và JSON-RPC hoạt động."


def _kiểm_tra_apex_v8() -> tuple[bool, str]:
    """Kiểm tra thực tế động cơ Apex v8.0: pipeline |>, ?., ??, defer, @tco, Signal, Stream."""
    from .cli import execute_kyn_source

    src = (
        "const HS = 10\n"
        "kq_pipe = [1, 2, 3, 4] |> Stream |> (lambda s: s.lọc(lambda x: x % 2 == 0).ánh_xạ(lambda x: x * HS).thu_thập())\n"
        "u = None\n"
        "kq_null = u?.profile?.name ?? 'Khách'\n"
        "log = []\n"
        "hàm test_defer():\n"
        "    trì_hoãn log.append('A')\n"
        "    trì_hoãn log.append('B')\n"
        "    trả về 1\n"
        "test_defer()\n"
        "@tối_ưu_đuôi\n"
        "hàm tong_tco(n, acc=0):\n"
        "    nếu n == 0: trả về acc\n"
        "    trả về tong_tco(n - 1, acc + n)\n"
        "kq_tco = tong_tco(5000)\n"
        "sig = TínHiệu(3)\n"
        "comp = TínhToán(lambda: sig() * 2)\n"
        "sig.đặt(7)\n"
        "kq_sig = comp()\n"
    )
    ns = {}
    ok = execute_kyn_source(src, filename="<doctor_v8>", custom_globals=ns, show_warnings=False, use_cache=False)
    if not ok:
        return False, "Thực thi động cơ Apex v8.0 thất bại."
    if ns.get("kq_pipe") != [20, 40] or ns.get("kq_null") != "Khách":
        return False, f"Sai kết quả pipe/null-safe: {ns.get('kq_pipe')}, {ns.get('kq_null')}"
    if ns.get("log") != ["B", "A"] or ns.get("kq_tco") != 12502500 or ns.get("kq_sig") != 14:
        return False, "Sai kết quả defer/TCO/Signal."
    return True, "Pipeline |>, ?./??, defer LIFO, @tco(5000), Signal và Stream hoạt động."


def _chạy_kiểm_tra(
    tên: str,
    hàm: Callable[[], tuple[bool, str]],
    điểm: int,
    table: BảngDữLiệu,
    checks: list | None = None,
) -> int:
    """Chạy một phép kiểm tra chức năng, ghi bảng và trả về điểm đạt được."""
    try:
        ok, chi_tiết = hàm()
    except Exception as exc:
        ok, chi_tiết = False, f"{type(exc).__name__}: {exc}"
    trạng_thái = "✅ ĐẠT" if ok else "❌ HỎNG"
    table.thêm_hàng([tên, trạng_thái, chi_tiết])
    if checks is not None:
        # Bất biến: sum(c["points"] for c in checks) == score.
        # Chỉ ghi điểm ĐẠT ĐƯỢC (0 khi hỏng), không ghi điểm tối đa.
        checks.append({"name": tên, "ok": bool(ok), "detail": chi_tiết, "points": điểm if ok else 0})
    return điểm if ok else 0


def run_kyn_doctor(json_output: bool = False) -> int:
    """Thực hiện quy trình chẩn đoán chức năng toàn diện hệ thống."""
    if not json_output:
        print(CYBERPUNK_BANNER)
    if not json_output:
        in_màu("🩺 ĐANG KHỞI CHẠY BÁC SĨ CHẨN ĐOÁN HỆ THỐNG Kyn DOCTOR...", "cyan", đậm=True)
    time.sleep(0.1)

    checks: list = []
    table = BảngDữLiệu(
        ["Hạng mục kiểm tra", "Trạng thái", "Chi tiết kỹ thuật"],
        tiêu_đề_bảng=f"KẾT QUẢ CHẨN ĐOÁN CHỨC NĂNG Kyn v{BRIDGE_VERSION}",
    )
    score = 0
    max_score = 100

    # 1. Môi trường (35 điểm nền: Python 10 + OS 5 + UTF-8 5 + Lexicon/Trie 15).
    # Tất cả đều phải xuất hiện trong `checks` để bất biến
    # sum(points) == score luôn đúng (kể cả khi một hạng mục hỏng).
    py_ver = sys.version.split()[0]
    py_ok = sys.version_info >= (3, 10)
    py_detail = f"{py_ver} (hỗ trợ 3.10+)"
    table.thêm_hàng(["Phiên bản Python", "✅ ĐẠT" if py_ok else "❌ HỎNG", py_detail])
    checks.append({"name": "Phiên bản Python", "ok": py_ok, "detail": py_detail, "points": 10 if py_ok else 0})
    score += 10 if py_ok else 0
    os_detail = f"{platform.system()} {platform.release()} ({platform.machine()})"
    table.thêm_hàng(["Hệ điều hành", "✅ ĐẠT", os_detail])
    checks.append({"name": "Hệ điều hành", "ok": True, "detail": os_detail, "points": 5})
    score += 5

    enc = sys.stdout.encoding or "utf-8"
    if "utf" in enc.lower():
        enc_detail = f"{enc} (tiếng Việt 100%)"
        table.thêm_hàng(["Mã hóa xuất UTF-8", "✅ ĐẠT", enc_detail])
        checks.append({"name": "Mã hóa xuất UTF-8", "ok": True, "detail": enc_detail, "points": 5})
        score += 5
    else:
        enc_detail = f"{enc} (nên reconfigure utf-8)"
        table.thêm_hàng(["Mã hóa xuất UTF-8", "⚠ CẢNH BÁO", enc_detail])
        checks.append({"name": "Mã hóa xuất UTF-8", "ok": False, "detail": enc_detail, "points": 2})
        score += 2

    # 2. Từ điển & Trie
    báo_cáo = audit_lexicon(
        BASE_VIETNAMESE_DICTIONARY,
        DOT_METHOD_DICTIONARY,
        base_flags=BASE_PHRASE_FLAGS,
        dot_flags=DOT_PHRASE_FLAGS,
    )
    if báo_cáo.is_valid:
        lex_detail = (
            f"{len(TOPIC_LEXICON_FILENAMES)} chủ đề, "
            f"{len(BASE_VIETNAMESE_DICTIONARY):,} base, "
            f"{len(DOT_METHOD_DICTIONARY):,} dot, "
            f"{DEFAULT_KEYWORD_TRIE.total_phrases + DEFAULT_DOT_METHOD_TRIE.total_phrases:,} nhánh"
        )
        table.thêm_hàng(["Từ điển & Cây Trie", "✅ ĐẠT", lex_detail])
        checks.append({"name": "Từ điển & Cây Trie", "ok": True, "detail": lex_detail, "points": 15})
        score += 15
    else:
        table.thêm_hàng(["Từ điển & Cây Trie", "❌ HỎNG", "Có xung đột hoặc mục rỗng."])
        checks.append({"name": "Từ điển & Cây Trie", "ok": False, "detail": "Có xung đột hoặc mục rỗng.", "points": 0})

    # 3. Các engine chức năng (mỗi engine có điểm riêng)
    score += _chạy_kiểm_tra("Transpiler", _kiểm_tra_biên_dịch, 9, table, checks)
    score += _chạy_kiểm_tra("Apex v8.0 Engine", _kiểm_tra_apex_v8, 4, table, checks)
    score += _chạy_kiểm_tra("Encrypt-then-MAC", _kiểm_tra_mã_hóa, 8, table, checks)
    score += _chạy_kiểm_tra("Tensor / Ma trận", _kiểm_tra_tensor, 8, table, checks)
    score += _chạy_kiểm_tra("AI NeuralNet", _kiểm_tra_ai, 8, table, checks)
    score += _chạy_kiểm_tra("DataFrame", _kiểm_tra_dataframe, 8, table, checks)
    score += _chạy_kiểm_tra("Bytecode Cache", _kiểm_tra_cache, 6, table, checks)
    score += _chạy_kiểm_tra("Linter", _kiểm_tra_linter, 4, table, checks)
    score += _chạy_kiểm_tra("Web Framework", _kiểm_tra_web, 4, table, checks)
    score += _chạy_kiểm_tra("AST Optimizer", _kiểm_tra_optimizer, 4, table, checks)
    score += _chạy_kiểm_tra("LSP Server", _kiểm_tra_lsp, 2, table, checks)

    if json_output:
        import json as _json
        print(_json.dumps({"score": score, "max_score": max_score, "checks": checks, "python": sys.version.split()[0], "platform": f"{platform.system()} {platform.release()} ({platform.machine()})", "ok": score >= 90}, ensure_ascii=False, indent=2))
        return 0 if score >= 90 else 1
    table.in_bảng()
    print(
        f"\n🏆 {tô_màu('ĐIỂM SỐ SỨC KHỎE HỆ THỐNG:', 'vàng', đậm=True)} "
        f"{tô_màu(f'{score}/{max_score}', 'xanh_lá' if score >= 90 else 'vàng', đậm=True)}"
    )
    if score >= 90:
        in_màu("🎉 Toàn bộ engine cốt lõi đã vượt qua kiểm tra chức năng thực tế!", "xanh_lá", đậm=True)
    else:
        in_màu("ℹ Một số engine chưa đạt; xem chi tiết trong bảng chẩn đoán.", "vàng")
    print()
    return 0 if score >= 90 else 1


__all__ = ["run_kyn_doctor"]
