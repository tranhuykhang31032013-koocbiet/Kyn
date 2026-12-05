"""
Bộ kiểm thử tính năng Siêu Thần (Godlike Features) của Kyn v7.0.0 (`tests/test_v70_godlike.py`).
"""

import pathlib
import tempfile

from kyn.ai import MạngNơRon
from kyn.cli import execute_kyn_source
from kyn.crypto import (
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
from kyn.dataframe import KhungDữLiệu
from kyn.gui import Nhãn, ÔNhập, ỨngDụngCửaSổ
from kyn.html_exporter import export_to_html


def test_gui_toolkit_headless():
    app = ỨngDụngCửaSổ("Tiêu đề thử nghiệm", "400x300")
    nhãn = Nhãn(app, "Xin chào GUI")
    nhãn.đặt_văn_bản("Chào thế giới")
    assert nhãn.nội_dung == "Chào thế giới"

    ô = ÔNhập(app)
    ô.đặt_văn_bản("Dữ liệu nhập")
    assert ô.lấy_văn_bản() == "Dữ liệu nhập"
    ô.xóa()
    assert ô.lấy_văn_bản() == ""

    # Cập nhật và đóng cửa sổ
    app.cập_nhật()
    app.đóng()


def test_ai_neural_net_xor():
    # Bài toán phi tuyến tính XOR kinh điển
    tập_xor = [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0]),
        ([1.0, 1.0], [0.0]),
    ]
    nn = MạngNơRon([2, 4, 1], hạt_giống=42)
    mse_dau = sum((nn.dự_đoán(x)[0] - y[0]) ** 2 for x, y in tập_xor) / 4.0

    # Huấn luyện 800 kỷ nguyên tốc độ cao
    mse_cuoi = nn.huấn_luyện(tập_xor, số_kỷ_nguyên=800, tốc_độ_học=1.2)
    assert mse_cuoi < mse_dau
    assert mse_cuoi < 0.15

    # Kiểm tra dự đoán
    p00 = nn.dự_đoán([0.0, 0.0])[0]
    p01 = nn.dự_đoán([0.0, 1.0])[0]
    p10 = nn.dự_đoán([1.0, 0.0])[0]
    p11 = nn.dự_đoán([1.0, 1.0])[0]

    assert p00 < 0.4
    assert p01 > 0.6
    assert p10 > 0.6
    assert p11 < 0.4


def test_dataframe_operations():
    d = {
        "ten": ["An", "Bình", "Cường", "Dung"],
        "tuoi": [20, 25, 22, 28],
        "diem": [8.5, 9.0, 7.5, 9.5]
    }
    df = KhungDữLiệu.từ_từ_điển(d)
    assert df.số_hàng == 4
    assert df.số_cột == 3
    assert df.các_cột == ["ten", "tuoi", "diem"]

    # Lọc người có tuổi >= 25
    df_loc = df.lọc(lambda r: r["tuoi"] >= 25)
    assert df_loc.số_hàng == 2
    assert "Bình" in df_loc["ten"]
    assert "Dung" in df_loc["ten"]

    # Sắp xếp theo điểm giảm dần
    df_sap = df.sắp_xếp_theo("diem", tăng_dần=False)
    assert df_sap["ten"][0] == "Dung"
    assert df_sap["ten"][-1] == "Cường"

    # Thống kê mô tả
    stats = df.thống_kê_mô_tả()
    assert "diem" in stats
    assert stats["diem"]["lớn_nhất"] == 9.5
    assert stats["diem"]["nhỏ_nhất"] == 7.5

    # Đọc ghi CSV
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = pathlib.Path(tmpdir) / "test.csv"
        df.xuất_csv(csv_path)
        assert csv_path.is_file()

        df_read = KhungDữLiệu.từ_csv(csv_path)
        assert df_read.số_hàng == 4
        assert df_read["ten"] == ["An", "Bình", "Cường", "Dung"]


def test_crypto_and_jwt():
    raw_text = "Dữ liệu tuyệt mật Kyn 2026"
    key = "KhoaBiMatSieuCap123!"

    # 1. Băm
    h256 = băm_sha256(raw_text)
    assert len(h256) == 64
    h512 = băm_sha512(raw_text)
    assert len(h512) == 128
    h_md5 = băm_md5(raw_text)
    assert len(h_md5) == 32

    # 2. Mã hóa đối xứng
    encrypted = mã_hóa_chuỗi(raw_text, key)
    assert encrypted != raw_text
    decrypted = giải_mã_chuỗi(encrypted, key)
    assert decrypted == raw_text

    # 3. JWT Token
    payload = {"user_id": 1001, "role": "admin"}
    token = tạo_token_jwt(payload, key, thời_hạn_giây=3600)
    assert token.count(".") == 2

    ok, data, _msg = xác_thực_token_jwt(token, key)
    assert ok is True
    assert data["user_id"] == 1001
    assert data["role"] == "admin"

    # Sai key
    ok_sai, _, _ = xác_thực_token_jwt(token, "SaiKhoa")
    assert ok_sai is False

    # 4. Mật khẩu
    pwd = sinh_mật_khẩu_an_toàn(16)
    assert len(pwd) == 16
    report = kiểm_tra_độ_mạnh_mật_khẩu(pwd)
    assert report["điểm_số"] >= 80
    assert report["mức_độ"] == "Rất mạnh"


def test_html_exporter(tmp_path):
    pvn_file = tmp_path / "app_demo.kyn"
    pvn_file.write_text("in_ra('Xin chao tu HTML standalone')", encoding="utf-8")

    out_html = tmp_path / "app_demo.html"
    export_to_html(pvn_file, out_html)
    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    assert "Kyn v1.0.1001 Standalone" in content
    assert "Xin chao tu HTML standalone" in content


def test_runtime_helpers_v70():
    code = """
mật_khẩu = sinh_mật_khẩu_an_toàn(12)
khóa = "khoa_demo"
mã = mã_hóa_chuỗi("BiMat", khóa)
giải = giải_mã_chuỗi(mã, khóa)
in_ra("Giai ma thanh cong:", giải)
"""
    ns = {}
    ok = execute_kyn_source(code, custom_globals=ns)
    assert ok is True
    assert ns["giải"] == "BiMat"
