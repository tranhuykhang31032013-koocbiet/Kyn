"""Rule 11 (fixes): chỉ cảnh báo biến global list/dict/set THỰC SỰ bị biến đổi
bên trong hàm/method — không cảnh báo biến chỉ đọc."""

import ast

from kyn.fixes import PythonBugFixer

BỎ_QUA = """def f(d):
    return sum(d.values())
"""


def _cảnh_báo_mã_31(nguon: str) -> list[str]:
    fixer = PythonBugFixer()
    fixer.fix(ast.parse(nguon))
    return [w for w in fixer.warnings if "khả biến" in w and "global" in w]


def test_global_readonly_no_warning() -> None:
    nguon = "danh_sách = [1, 2, 3]\n" + BỎ_QUA
    assert _cảnh_báo_mã_31(nguon) == []


def test_global_dict_readonly_no_warning() -> None:
    nguon = (
        "dữ_liệu = {'a': 1}\n"
        "def f(d):\n"
        "    return d['a']\n"
    )
    assert _cảnh_báo_mã_31(nguon) == []


def test_global_append_warns() -> None:
    nguon = (
        "danh_sách = []\n"
        "def thêm(x):\n"
        "    danh_sách.append(x)\n"
    )
    warnings = _cảnh_báo_mã_31(nguon)
    assert len(warnings) == 1 and "danh_sách" in warnings[0]


def test_global_item_assignment_warns() -> None:
    nguon = (
        "từ_điển = {}\n"
        "def đặt(k, v):\n"
        "    từ_điển[k] = v\n"
    )
    assert len(_cảnh_báo_mã_31(nguon)) == 1


def test_global_augassign_warns() -> None:
    nguon = (
        "danh_sách = []\n"
        "def thêm(x):\n"
        "    global danh_sách\n"
        "    danh_sách += [x]\n"
    )
    assert len(_cảnh_báo_mã_31(nguon)) == 1


def test_global_plus_global_reassign_warns() -> None:
    nguon = (
        "danh_sách = []\n"
        "def đặt_mới():\n"
        "    global danh_sách\n"
        "    danh_sách = [1]\n"
    )
    assert len(_cảnh_báo_mã_31(nguon)) == 1


def test_global_method_call_in_class_warns() -> None:
    nguon = (
        "tập = {1, 2}\n"
        "class Gre:\n"
        "    def thêm(self, x):\n"
        "        tập.add(x)\n"
    )
    assert len(_cảnh_báo_mã_31(nguon)) == 1


def test_global_update_warns() -> None:
    nguon = (
        "từ_điển = {}\n"
        "def cập_nhật():\n"
        "    từ_điển.update({'a': 1})\n"
    )
    assert len(_cảnh_báo_mã_31(nguon)) == 1


def test_local_mutation_no_warning() -> None:
    """Đại số biến cục bộ cùng tên không phải biến global."""
    nguon = (
        "danh_sách = []\n"
        "def f():\n"
        "    danh_sách = []\n"
        "    danh_sách.append(1)\n"
        "    return danh_sách\n"
    )
    assert _cảnh_báo_mã_31(nguon) == []
