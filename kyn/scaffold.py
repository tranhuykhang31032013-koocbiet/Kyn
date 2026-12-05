"""
Trình khởi tạo cấu trúc dự án mẫu Kyn (`kyn/scaffold.py`).

Chỉ cần gõ:
    kyn init <tên_dự_án>
    python kyn_single.py init <tên_dự_án>

Tự động tạo dự án hoàn chỉnh có tệp chính, tệp kiểm thử, cấu hình và tài liệu hướng dẫn.
"""

import json
import pathlib

from ._version import BRIDGE_VERSION
from .terminal import in_màu, in_thành_công, tô_màu

SAMPLE_MAIN = """# -*- coding: utf-8 -*-
# Tệp mã nguồn chính của dự án Kyn

từ thư viện toán_học nhập căn_bậc_hai, số_pi

lớp ỨngDụng:
    hàm khởi_tạo(bản_thân, tên: str):
        bản_thân.tên = tên

    hàm xin_chào(bản_thân):
        in_ra(f"Chào mừng bạn đến với ứng dụng {bản_thân.tên} viết bằng Kyn!")

hàm tính_toán_mẫu():
    bán_kính = 5.0
    diện_tích = số_pi * (bán_kính ** 2)
    in_ra(f"Diện tích hình tròn bán kính {bán_kính}: {diện_tích:.2f}")

hàm chính():
    app = ỨngDụng("Kyn Siêu Cấp")
    app.xin_chào()
    tính_toán_mẫu()

nếu __name__ == "__main__":
    chính()
"""

SAMPLE_TEST = """# -*- coding: utf-8 -*-
# Tệp kiểm thử tự động của dự án

hàm kiểm_thử_toán_học():
    khẳng_định_bằng(1 + 1, 2, "1 cộng 1 phải bằng 2")
    khẳng_định_đúng(kiểm_tra_nguyên_tố(17), "17 là số nguyên tố")
    khẳng_định_bằng(fibonacci(7), 13, "Fibonacci(7) là 13")

hàm chính():
    bộ_test = BộKiểmThử("Kiểm thử Dự án Mẫu")
    bộ_test.thêm(kiểm_thử_toán_học)
    bộ_test.chạy()

nếu __name__ == "__main__":
    chính()
"""


def init_project(project_name: str | None = None) -> int:
    """Tạo thư mục dự án mới với cấu trúc chuẩn."""
    name = project_name or "du_an_kyn_moi"
    target_dir = pathlib.Path.cwd() / name

    if target_dir.exists():
        in_màu(f"❌ Thư mục '{name}' đã tồn tại! Vui lòng chọn tên khác.", "đỏ", đậm=True)
        return 1

    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "chinh.kyn").write_text(SAMPLE_MAIN, encoding="utf-8")
    (target_dir / "kiem_thu.kyn").write_text(SAMPLE_TEST, encoding="utf-8")

    config = {
        "ten_du_an": name,
        "phien_ban": "1.0.0",
        "tac_gia": "Lap Trinh Vien Kyn",
        "kyn_version": BRIDGE_VERSION,
        "entry_point": "chinh.kyn"
    }
    (target_dir / "kyn.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# {name}

Dự án phần mềm viết bằng **Kyn (Python tiếng Việt Siêu Cấp)**.

## Hướng dẫn chạy

```bash
# 1. Chạy chương trình chính
python -m kyn chinh.kyn

# 2. Chạy kiểm thử tự động
python -m kyn kiem_thu.kyn

# 3. Phân tích hiệu năng
python -m kyn profile chinh.kyn
```
"""
    (target_dir / "README.md").write_text(readme, encoding="utf-8")

    in_thành_công(f"Đã khởi tạo dự án '{tô_màu(name, 'cyan', đậm=True)}' thành công tại: {target_dir}")
    print("\n👉 Để bắt đầu, hãy gõ:")
    print(f"   cd {name}")
    print("   python -m kyn chinh.kyn\n")
    return 0
