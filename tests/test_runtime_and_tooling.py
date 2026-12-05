"""
Bộ kiểm thử tính năng Tối thượng (Mythic Features) của Kyn v6.0.0 (`tests/test_v60_mythic.py`).
"""

import ast
import pathlib
import tempfile

from kyn.bench import run_benchmark
from kyn.cache import KynCacheManager
from kyn.cli import execute_kyn_source
from kyn.doctor import run_kyn_doctor
from kyn.optimizer import optimize_ast
from kyn.scaffold import init_project
from kyn.tensor import MaTrận, MảngSố, relu, sigmoid, softmax, tạo_ma_trận_đơn_vị
from kyn.terminal import BảngDữLiệu, ThanhTiếnTrình, tô_màu
from kyn.web_framework import MáyChủWeb, YêuCầu, phản_hồi_json


def test_optimizer_constant_folding():
    code = "x = 10 + 20 * 3\ny = not True"
    tree = ast.parse(code)
    opt_tree, count = optimize_ast(tree)
    assert count >= 2
    # Compile và chạy thử cây đã tối ưu
    ns = {}
    exec(compile(opt_tree, "<opt>", "exec"), ns)
    assert ns["x"] == 70
    assert ns["y"] is False


def test_optimizer_dead_code_elimination():
    code = """
if False:
    a = 999
else:
    a = 123
"""
    tree = ast.parse(code)
    opt_tree, count = optimize_ast(tree)
    assert count >= 1
    ns = {}
    exec(compile(opt_tree, "<opt>", "exec"), ns)
    assert ns["a"] == 123


def test_cache_manager():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = pathlib.Path(tmpdir)
        src_file = tmp_path / "test.kyn"
        code = "a = 42\nin_ra(a)"
        src_file.write_text(code, encoding="utf-8")

        cm = KynCacheManager(cache_dir_name=".test_cache")
        h1 = cm.compute_hash(code)
        assert len(h1) == 16

        code_obj = compile("a = 42", str(src_file), "exec")
        cm.save_cached_code(src_file, code, code_obj)

        cached = cm.get_cached_code(src_file, code)
        assert cached is not None

        cleared = cm.clear_cache(tmp_path)
        assert cleared >= 1
        assert cm.get_cached_code(src_file, code) is None


def test_tensor_mang_so():
    v1 = MảngSố([1, 2, 3])
    v2 = MảngSố([4, 5, 6])
    v_sum = v1 + v2
    assert v_sum.to_list() == [5.0, 7.0, 9.0]

    v_diff = v2 - v1
    assert v_diff.to_list() == [3.0, 3.0, 3.0]

    dot = v1.tích_vô_hướng(v2)
    assert dot == 1 * 4 + 2 * 5 + 3 * 6  # 32.0

    v_norm = v1.chuẩn_hóa()
    assert abs(sum(x * x for x in v_norm) - 1.0) < 1e-6


def test_tensor_ma_tran():
    m1 = MaTrận([[1, 2], [3, 4]])
    m2 = MaTrận([[5, 6], [7, 8]])
    m_mul = m1 @ m2
    # [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
    assert m_mul.to_list() == [[19.0, 22.0], [43.0, 50.0]]

    m_t = m1.chuyển_vị()
    assert m_t.to_list() == [[1.0, 3.0], [2.0, 4.0]]

    det = m1.định_thức()
    assert abs(det - (-2.0)) < 1e-6

    ident = tạo_ma_trận_đơn_vị(3)
    assert ident.to_list() == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ]


def test_ai_activations():
    assert abs(sigmoid(0.0) - 0.5) < 1e-6
    assert relu(-5.0) == 0.0
    assert relu(5.0) == 5.0

    v = MảngSố([1.0, 2.0, 3.0])
    sm = softmax(v)
    assert abs(sm.tổng() - 1.0) < 1e-6


def test_micro_web_framework():
    app = MáyChủWeb("Kiểm Thử Web")

    @app.tuyến_đường("/api/chao", "GET")
    def api_chao(req: YêuCầu):
        return phản_hồi_json({"tin_nhan": "Xin chao", "ten": req.tham_số.get("ten", "khach")})

    req = YêuCầu(đường_dẫn="/api/chao", phương_thức="GET", tham_số={"ten": "Thu"})
    res = app.xử_lý_yêu_cầu(req)
    assert res.mã_trạng_thái == 200
    assert "Xin chao" in res.nội_dung
    assert "Thu" in res.nội_dung


def test_terminal_ui():
    colored = tô_màu("Xin chào", "xanh_lá", đậm=True)
    assert "Xin chào" in colored

    bang = BảngDữLiệu(["Tên", "Điểm"])
    bang.thêm_hàng(["An", "10"])
    bang.thêm_hàng(["Bình", "9"])
    # in_bảng không gây ngoại lệ
    bang.in_bảng()

    bar = ThanhTiếnTrình(10, "Tiến độ")
    bar.cập_nhật(5)
    bar.cập_nhật(10)


def test_doctor_and_benchmark():
    # Kiểm tra hàm chẩn đoán doctor chạy thành công
    ret_doc = run_kyn_doctor()
    assert ret_doc == 0

    # Kiểm tra benchmark chạy thành công
    ret_bench = run_benchmark()
    assert ret_bench == 0


def test_scaffold_init_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ret = init_project("du_an_test")
    assert ret == 0
    p = tmp_path / "du_an_test"
    assert (p / "chinh.kyn").is_file()
    assert (p / "kiem_thu.kyn").is_file()
    assert (p / "kyn.json").is_file()


def test_execute_kyn_with_mythic_helpers():
    code = """
m = MaTrận([[2, 0], [0, 2]])
v = MảngSố([3, 4])
tích = v.tổng()
in_ra("Tong vector:", tích)
"""
    ns = {}
    ok = execute_kyn_source(code, custom_globals=ns)
    assert ok is True
    assert ns["tích"] == 7.0
