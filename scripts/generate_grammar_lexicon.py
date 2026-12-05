#!/usr/bin/env python3
"""
Sinh tệp từ điển chủ đề `kyn/lexicon_files/grammar.json` cho Kyn 5.3.0.

Mục tiêu:
- Bổ sung cú pháp tiếng Việt tự nhiên còn thiếu (`không thì`, `cho`, `với`, `như`, `thì`...).
- Phủ toàn bộ hàm dựng sẵn, phương thức dunder, phương thức chuỗi/list/dict/set/tuple,
  tập tin, bytes, số, pathlib, datetime, sqlite3, unittest, argparse, nén, pickle...
- Tự động sinh thêm biến thể có dấu/không dấu và các cụm bổ ngữ phổ thông.
- Loại bỏ mọi biến thể đã tồn tại hoặc gây xung đột ánh xạ với từ điển cũ.

Chạy: `python scripts/generate_grammar_lexicon.py`
"""

from __future__ import annotations

import json
import pathlib
import sys
import unicodedata
from collections.abc import Sequence

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kyn.lexicon import (  # noqa: E402
    DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS,
    PROTECTED_SINGLE_IDENTIFIERS,
    TOPIC_LEXICON_FILENAMES,
)

OUT_PATH = ROOT_DIR / "kyn" / "lexicon_files" / "grammar.json"
VERSION = "5.3.0"

DOT_FLAGS = {"dot_only": True}

# Không sinh biến thể gạch dưới cho các đích trùng tên hàm runtime tiếng Việt.
NO_UNDERSCORE_TARGETS = {"round"}


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    return unicodedata.normalize(
        "NFC", "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    )


# ---------------------------------------------------------------------------
# 1. CÚ PHÁP TỰ NHIÊN (từ khóa Python)
# ---------------------------------------------------------------------------
KEYWORD_ENTRIES: dict[str, list[str]] = {
    # --- điều khiển luồng ---
    "if": ["nếu mà", "nếu như là", "trong trường hợp mà", "khi điều kiện"],
    "elif": [
        "còn nếu không", "nếu trái lại", "trái lại nếu",
        "hoặc giả nếu", "nếu ngược lại", "còn nếu mà", "nếu không thì nếu",
    ],
    "else": [
        "không thì", "còn không thì", "còn không", "còn lại", "ngược lại thì", "trái lại",
        "nếu không thì", "những trường hợp còn lại", "mọi trường hợp khác",
    ],
    "for": [
        "cho", "mỗi", "từng", "cho mỗi", "cho từng", "lặp cho", "duyệt cho",
        "với từng cái", "lặp lại với", "đi qua từng", "quét qua từng",
    ],
    "while": ["chừng nào mà", "bao lâu còn", "trong lúc", "lúc mà", "miễn là"],
    "break": ["dừng lại", "thoát", "ngắt", "dừng vòng lặp", "thoát vòng lặp", "ngắt vòng lặp", "kết thúc vòng lặp"],
    "continue": [
        "tiếp tục", "đi tiếp", "làm tiếp", "sang vòng sau", "nhảy sang vòng sau",
        "bỏ qua lượt này", "bỏ qua bước này",
    ],
    "pass": ["không làm gì", "để trống", "chỗ trống", "giữ chỗ tạm", "làm rỗng thân"],
    "return": ["trả", "trả lại", "trả kết quả", "cho về", "đưa về"],
    "yield": ["sinh ra", "nhường", "phát ra", "trả từng", "cho từng"],
    "def": ["định nghĩa", "khai báo", "viết hàm", "tạo phương thức"],
    "class": ["định nghĩa lớp", "khai báo lớp", "tạo kiểu", "định nghĩa kiểu"],
    "import": ["nạp thư viện", "nhập module", "dùng thư viện", "gọi thư viện"],
    "from": ["từ trong", "xuất phát từ", "lấy từ"],
    "as": ["như", "thành", "đặt là", "gọi là", "với bí danh"],
    "with": ["với", "sử dụng", "mở ngữ cảnh", "bằng cách dùng"],
    "try": ["thử xem", "cố gắng", "chạy thử", "thử làm"],
    "except": ["ngoại trừ", "khi lỗi", "nếu lỗi", "lúc lỗi", "bắt được lỗi"],
    "finally": ["sau cùng", "dù sao", "bất kể", "luôn luôn", "dù có lỗi"],
    "raise": ["ném", "nâng", "nâng lỗi", "phát lỗi", "gây lỗi", "tạo lỗi", "làm phát sinh lỗi"],
    "assert": ["kiểm tra rằng", "chắc chắn rằng", "bắt buộc rằng", "xác nhận rằng"],
    "global": ["biến toàn cầu", "khai báo toàn cục", "dùng biến toàn cục"],
    "nonlocal": ["biến ngoài", "không cục bộ", "khai báo biến bao ngoài"],
    "lambda": ["hàm vô danh", "hàm nhanh", "biểu thức lambda", "hàm một dòng"],
    "async": ["dị bộ", "chạy nền", "bất đồng bộ hóa"],
    "await": ["chờ đợi", "đợi", "chờ xong", "đợi kết quả"],
    "match": ["khớp", "so khớp", "xét mẫu", "đối sánh mẫu"],
    "case": ["mẫu", "khớp với", "nếu khớp", "trường hợp khớp"],
    "del": ["hủy", "xóa hẳn", "loại khỏi bộ nhớ"],
    "not": ["chẳng", "không hề", "không đúng là"],
    "and": ["và cả", "cùng với", "đồng thời với"],
    "or": ["hay", "hoặc giả", "hay là", "hoặc ngược lại"],
    "in": ["thuộc", "thuộc về", "ở trong", "nằm ở trong", "có trong"],
    "not in": ["chẳng thuộc", "không ở trong", "không chứa trong", "không thuộc về"],
    "is": ["đúng là", "chính xác là", "là đúng đối tượng"],
    "is not": ["chẳng phải là", "không đúng là", "khác đối tượng với"],
    "True": ["đúng vậy", "đúng thật", "có", "đồng ý", "chuẩn luôn"],
    "False": ["sai vậy", "sai thật", "không đúng", "không đồng ý"],
    "None": ["trống", "không có", "chưa có", "không tồn tại", "rỗng không"],
    ":": ["thì", "thì rằng", "thì là"],
}

# Từ khóa một âm tiết dễ trùng tên biến: chỉ dịch khi chưa bị gán trong phạm vi.
SOFT_KEYWORDS: set[str] = {
    "cho", "mỗi", "từng", "với", "dùng", "sử dụng", "như", "thành",
    "thuộc", "thuộc về", "hay", "chẳng", "trống", "không có", "định nghĩa", "khai báo",
    "dừng lại", "thoát", "ngắt", "tiếp tục", "thì",
}

# Từ khóa mở khối: thêm dấu ':' tự động nếu người dùng quên.
BLOCK_STARTERS: set[str] = {
    "if", "elif", "else", "for", "while", "def", "class", "with", "try",
    "except", "finally", "match", "case",
}


# ---------------------------------------------------------------------------
# 2. HÀM DỰNG SẴN (builtins)
# ---------------------------------------------------------------------------
BUILTIN_ENTRIES: dict[str, list[str]] = {
    "print": ["in", "xuất", "hiển thị", "hiện", "viết", "in ra", "xuất ra", "hiện ra"],
    "input": ["hỏi", "hỏi người dùng", "nhập liệu", "đọc vào", "nhận dữ liệu"],
    "open": ["mở", "mở tệp", "mở tập tin", "mở file", "mở cổng tệp"],
    "len": ["dài", "kích cỡ", "số lượng", "chiều dài", "độ lớn"],
    "sum": ["cộng lại", "tính tổng", "tổng lại", "cộng dồn"],
    "max": ["cao nhất", "tối đa", "cực đại", "lớn nhất"],
    "min": ["thấp nhất", "tối thiểu", "cực tiểu", "nhỏ nhất"],
    "abs": ["tuyệt đối", "trị tuyệt đối", "độ lớn tuyệt đối"],
    "round": ["làm tròn", "làm tròn số", "quy tròn"],
    "làm_tròn": ["làm tròn nửa lên", "làm tròn chuẩn", "làm tròn học sinh", "làm tròn thương mại"],
    "gần_bằng": ["gần bằng", "xấp xỉ bằng", "so sánh gần đúng"],
    "chia_an_toàn": ["chia an toàn", "chia không lỗi"],
    "lấy_an_toàn": ["lấy an toàn", "lấy không lỗi"],
    "sắp_xếp_an_toàn": ["sắp xếp an toàn", "sắp xếp hỗn hợp"],
    "in_an_toàn": ["in an toàn", "in gọn số thực"],
    "số_thực_chính_xác": ["số thực chính xác", "số thập phân chính xác"],
    "cộng_chính_xác": ["cộng chính xác", "tổng chính xác"],
    "trung_bình_chính_xác": ["trung bình chính xác"],
    "sorted": ["xếp", "sắp", "xếp lại", "sắp lại", "sắp theo thứ tự"],
    "reversed": ["đảo", "ngược", "đảo lại", "ngược lại"],
    "range": ["phạm vi", "dãy", "khoảng", "dãy số", "miền số"],
    "enumerate": ["liệt kê", "đánh số", "kèm số thứ tự", "đánh số kèm giá trị"],
    "zip": ["ghép", "bắt cặp", "kết hợp", "ghép đôi", "nối song song"],
    "map": ["biến đổi", "áp dụng", "ánh xạ", "áp dụng hàm"],
    "filter": ["lọc", "giữ lại", "chọn lọc", "lọc theo hàm"],
    "any": ["có ít nhất một", "bất kỳ đúng", "tồn tại đúng"],
    "all": ["tất cả đúng", "mọi cái đúng", "toàn bộ đúng"],
    "repr": ["biểu diễn", "dạng biểu diễn", "chuỗi gốc", "đại diện"],
    "str": ["chữ", "chuỗi", "văn bản", "xâu"],
    "int": ["nguyên", "số nguyên", "kiểu nguyên"],
    "float": ["thực", "số thực", "dấu phẩy động"],
    "bool": ["luận lý", "đúng sai", "kiểu luận lý"],
    "list": ["danh sách", "mảng", "dãy động", "tập dãy"],
    "tuple": ["bộ", "bộ giá trị", "bộ cố định"],
    "dict": ["từ điển", "bảng", "ánh xạ", "bảng băm"],
    "set": ["tập", "tập hợp", "bộ không trùng"],
    "frozenset": ["tập đông", "tập bất biến", "tập cố định"],
    "bytes": ["byte", "dãy byte", "chuỗi byte"],
    "bytearray": ["mảng byte", "dãy byte động", "byte động"],
    "complex": ["phức", "số phức", "kiểu phức"],
    "type": ["kiểu", "loại", "kiểu của", "lớp của"],
    "id": ["định danh", "mã định danh", "địa chỉ đối tượng"],
    "hash": ["băm", "mã băm", "giá trị băm"],
    "dir": ["thuộc tính", "danh sách thuộc tính", "xem thuộc tính"],
    "vars": ["từ điển biến", "thuộc tính đối tượng", "biến nội bộ"],
    "iter": ["bộ lặp", "tạo bộ lặp", "lấy bộ lặp"],
    "next": ["kế tiếp", "lấy tiếp", "phần tử kế", "bước kế"],
    "callable": ["gọi được", "có thể gọi", "là hàm"],
    "isinstance": ["là thể hiện của", "thuộc kiểu", "là kiểu", "kiểm tra kiểu"],
    "issubclass": ["là lớp con của", "kế thừa từ", "kiểm tra lớp con"],
    "getattr": ["lấy thuộc tính", "đọc thuộc tính", "truy cập thuộc tính"],
    "setattr": ["đặt thuộc tính", "gán thuộc tính", "ghi thuộc tính"],
    "hasattr": ["có thuộc tính", "kiểm tra thuộc tính"],
    "delattr": ["xóa thuộc tính", "gỡ thuộc tính"],
    "format": ["định dạng", "tạo chuỗi định dạng"],
    "chr": ["ký tự từ mã", "đổi mã sang ký tự"],
    "ord": ["mã ký tự", "đổi ký tự sang mã"],
    "bin": ["nhị phân", "đổi sang nhị phân"],
    "oct": ["bát phân", "đổi sang bát phân"],
    "hex": ["thập lục phân", "đổi sang hex"],
    "divmod": ["chia lấy thương dư", "thương và dư"],
    "pow": ["lũy thừa", "mũ", "tính lũy thừa"],
    "slice": ["lát cắt", "đoạn cắt", "tạo lát cắt"],
    "super": ["lớp cha", "gọi lớp cha", "thực thể lớp cha"],
    "property": ["thuộc tính", "thuộc tính động", "thuộc tính tính toán"],
    "staticmethod": ["phương thức tĩnh", "hàm tĩnh"],
    "classmethod": ["phương thức lớp", "hàm lớp"],
    "object": ["đối tượng gốc", "lớp gốc", "vật thể"],
    "help": ["trợ giúp", "hướng dẫn", "giúp đỡ"],
    "eval": ["tính biểu thức", "thực thi biểu thức"],
    "exec": ["thực thi mã", "chạy mã"],
    "compile": ["biên dịch", "tạo mã"],
    "globals": ["biến toàn cục toàn bộ", "bảng toàn cục"],
    "locals": ["biến cục bộ toàn bộ", "bảng cục bộ"],
    "memoryview": ["vùng nhớ", "khung nhìn bộ nhớ"],
    "breakpoint": ["điểm dừng", "đặt điểm dừng"],
    "copyright": ["bản quyền"],
    "credits": ["ghi công"],
    "license": ["giấy phép"],
    "exit": ["thoát chương trình", "kết thúc chương trình"],
}


# ---------------------------------------------------------------------------
# 3. PHƯƠNG THỨC DUNDER (dùng sau 'def' hoặc gọi trực tiếp)
# ---------------------------------------------------------------------------
DUNDER_ENTRIES: dict[str, list[str]] = {
    "__init__": ["khởi tạo", "thiết lập", "dựng đối tượng", "hàm dựng"],
    "__new__": ["tạo mới", "cấp phát đối tượng"],
    "__del__": ["hủy đối tượng", "dọn dẹp đối tượng"],
    "__str__": ["hàm biểu diễn chuỗi", "phép biểu diễn chuỗi", "hàm in thành chuỗi"],
    "__repr__": ["hàm biểu diễn chính thức", "phép đại diện chính thức", "hàm dạng gốc"],
    "__bytes__": ["hàm biểu diễn byte", "phép biểu diễn byte"],
    "__format__": ["hàm định dạng đối tượng", "phép định dạng riêng"],
    "__len__": ["hàm độ dài", "phép độ dài", "hàm kích thước", "hàm số phần tử"],
    "__bool__": ["hàm luận lý", "phép đúng sai", "hàm chân trị"],
    "__hash__": ["hàm băm", "phép băm đối tượng"],
    "__eq__": ["phép bằng", "toán tử bằng", "so sánh bằng"],
    "__ne__": ["phép khác", "toán tử khác", "so sánh khác"],
    "__lt__": ["phép nhỏ hơn", "toán tử nhỏ hơn"],
    "__le__": ["phép nhỏ hơn hoặc bằng", "toán tử nhỏ hơn hoặc bằng"],
    "__gt__": ["phép lớn hơn", "toán tử lớn hơn"],
    "__ge__": ["phép lớn hơn hoặc bằng", "toán tử lớn hơn hoặc bằng"],
    "__add__": ["phép cộng", "toán tử cộng"],
    "__sub__": ["phép trừ", "toán tử trừ"],
    "__mul__": ["phép nhân", "toán tử nhân"],
    "__matmul__": ["phép nhân ma trận", "toán tử nhân ma trận"],
    "__truediv__": ["phép chia", "toán tử chia"],
    "__floordiv__": ["phép chia nguyên", "toán tử chia lấy nguyên"],
    "__mod__": ["phép chia dư", "toán tử lấy dư"],
    "__pow__": ["phép lũy thừa", "toán tử lũy thừa"],
    "__neg__": ["phép đổi dấu", "toán tử đổi dấu"],
    "__pos__": ["phép giữ dấu", "toán tử giữ dấu"],
    "__abs__": ["phép trị tuyệt đối", "toán tử trị tuyệt đối"],
    "__invert__": ["phép đảo bit", "toán tử đảo bit"],
    "__and__": ["phép và bit", "toán tử và bit"],
    "__or__": ["phép hoặc bit", "toán tử hoặc bit"],
    "__xor__": ["phép hoặc loại trừ", "toán tử xor"],
    "__lshift__": ["phép dịch trái", "toán tử dịch trái"],
    "__rshift__": ["phép dịch phải", "toán tử dịch phải"],
    "__iadd__": ["phép cộng tại chỗ", "cộng gán"],
    "__isub__": ["phép trừ tại chỗ", "trừ gán"],
    "__imul__": ["phép nhân tại chỗ", "nhân gán"],
    "__itruediv__": ["phép chia tại chỗ", "chia gán"],
    "__ifloordiv__": ["phép chia nguyên tại chỗ", "chia nguyên gán"],
    "__imod__": ["phép lấy dư tại chỗ", "lấy dư gán"],
    "__ipow__": ["phép lũy thừa tại chỗ", "lũy thừa gán"],
    "__radd__": ["phép cộng đảo", "cộng phải"],
    "__rsub__": ["phép trừ đảo", "trừ phải"],
    "__rmul__": ["phép nhân đảo", "nhân phải"],
    "__rtruediv__": ["phép chia đảo", "chia phải"],
    "__iter__": ["hàm bộ lặp", "phép tạo bộ lặp", "hàm duyệt phần tử"],
    "__next__": ["hàm phần tử kế", "phép bước kế", "hàm lấy phần tử tiếp"],
    "__aiter__": ["bộ lặp bất đồng bộ", "lặp bất đồng bộ"],
    "__anext__": ["phần tử kế bất đồng bộ", "bước kế bất đồng bộ"],
    "__await__": ["chờ đợi", "đối tượng chờ"],
    "__getitem__": ["lấy phần tử", "truy cập chỉ số", "đọc theo khóa"],
    "__setitem__": ["gán phần tử", "đặt theo chỉ số", "ghi theo khóa"],
    "__delitem__": ["xóa phần tử", "bỏ theo chỉ số", "xóa theo khóa"],
    "__contains__": ["hàm chứa", "phép kiểm tra chứa", "phép thuộc"],
    "__call__": ["hàm gọi", "phép thực thi đối tượng", "phép gọi như hàm"],
    "__enter__": ["mở ngữ cảnh", "vào ngữ cảnh"],
    "__exit__": ["đóng ngữ cảnh", "thoát ngữ cảnh"],
    "__aenter__": ["mở ngữ cảnh bất đồng bộ", "vào ngữ cảnh bất đồng bộ"],
    "__aexit__": ["đóng ngữ cảnh bất đồng bộ", "thoát ngữ cảnh bất đồng bộ"],
    "__getattr__": ["lấy thuộc tính động", "đọc thuộc tính động"],
    "__setattr__": ["gán thuộc tính động", "đặt thuộc tính động"],
    "__delattr__": ["xóa thuộc tính động", "gỡ thuộc tính động"],
    "__get__": ["đọc descriptor", "lấy giá trị descriptor"],
    "__set__": ["gán descriptor", "đặt giá trị descriptor"],
    "__delete__": ["xóa descriptor", "gỡ descriptor"],
    "__index__": ["chỉ số nguyên", "đổi thành chỉ số"],
    "__int__": ["đổi thành số nguyên", "biểu diễn nguyên"],
    "__float__": ["đổi thành số thực", "biểu diễn thực"],
    "__complex__": ["đổi thành số phức", "biểu diễn phức"],
    "__round__": ["làm tròn", "phép làm tròn"],
    "__trunc__": ["cắt phần lẻ", "phép cắt lẻ"],
    "__floor__": ["làm tròn xuống", "phép sàn"],
    "__ceil__": ["làm tròn lên", "phép trần"],
    "__sizeof__": ["kích thước bộ nhớ", "dung lượng đối tượng"],
    "__reduce__": ["giảm đối tượng", "tuần tự hóa"],
    "__copy__": ["sao chép nông", "bản sao nông"],
    "__deepcopy__": ["sao chép sâu", "bản sao sâu"],
    "__slots__": ["danh sách thuộc tính cố định", "khe thuộc tính"],
    "__dict__": ["từ điển thuộc tính", "bảng thuộc tính"],
    "__class__": ["lớp của đối tượng", "lớp thực thể"],
    "__doc__": ["tài liệu", "chú thích"],
    "__name__": ["tên module", "tên đối tượng"],
    "__file__": ["đường dẫn tệp", "tệp nguồn"],
    "__init_subclass__": ["khởi tạo lớp con", "thiết lập lớp con"],
}


# Ghi đè cờ ngữ cảnh cho các mục đã tồn tại nhưng quá nguy hiểm nếu dịch vô điều kiện.
FLAGS_OVERRIDES: dict[str, dict[str, bool]] = {
    # Thuộc tính đọc thường gặp: chỉ dịch khi thực sự gọi phương thức.
    "tên": {"call_only": True},
    "ngày": {"call_only": True},
    "giờ": {"call_only": True},
    "năm": {"call_only": True},
    "tháng": {"call_only": True},
    "phút": {"call_only": True},
    "giây": {"call_only": True},
    "cha": {"call_only": True},
    "thực": {"call_only": True},
    "ảo": {"call_only": True},
    "các phần": {"call_only": True},
    "đuôi tệp": {"call_only": True},
    "phần tên": {"call_only": True},
    "phần mở rộng": {"call_only": True},
}


EXCEPTION_PASCAL_ENTRIES: dict[str, list[str]] = {
    "Exception": ["NgoạiLệ", "LỗiChung", "Lỗi"],
    "BaseException": ["NgoạiLệGốc"],
    "ValueError": ["GiáTrịSai", "LỗiGiáTrị", "SaiGiáTrị", "GiáTrịKhôngHợpLệ"],
    "TypeError": ["KiểuSai", "LỗiKiểu", "SaiKiểu", "KiểuKhôngHợpLệ"],
    "NameError": ["LỗiTên", "TênSai", "KhôngTìmThấyTên"],
    "UnboundLocalError": ["BiếnCụcBộChưaGán", "LỗiBiếnCụcBộ"],
    "ZeroDivisionError": ["ChiaChoKhông", "LỗiChiaChoKhông", "ChiaCho0"],
    "IndexError": ["LỗiChỉSố", "ChỉSốSai", "NgoàiPhạmVi"],
    "KeyError": ["LỗiKhóa", "KhóaSai", "ThiếuKhóa"],
    "AttributeError": ["LỗiThuộcTính", "ThuộcTínhSai"],
    "FileNotFoundError": ["KhôngTìmThấyTệp", "KhôngTìmThấyTậpTin", "LỗiKhôngTìmThấyTệp"],
    "FileExistsError": ["TệpĐãTồnTại", "TậpTinĐãTồnTại"],
    "PermissionError": ["LỗiQuyền", "KhôngĐủQuyền"],
    "ImportError": ["LỗiNhập", "LỗiNạp"],
    "ModuleNotFoundError": ["KhôngTìmThấyModule", "KhôngTìmThấyThưViện"],
    "SyntaxError": ["LỗiCúPháp", "SaiCúPháp"],
    "IndentationError": ["LỗiThụtLề", "SaiThụtLề"],
    "TabError": ["LỗiTrộnTab", "TrộnTabVàKhoảngTrắng"],
    "RuntimeError": ["LỗiThựcThi", "LỗiRuntime"],
    "RecursionError": ["LỗiĐệQuy", "ĐệQuyQuáSâu"],
    "AssertionError": ["LỗiKhẳngĐịnh", "KhẳngĐịnhSai"],
    "StopIteration": ["DừngLặp", "HếtPhầnTử"],
    "OverflowError": ["TrànSố", "LỗiTrànSố"],
    "MemoryError": ["HếtBộNhớ", "LỗiBộNhớ"],
    "TimeoutError": ["HếtThờiGian", "QuáThờiGianChờ"],
    "KeyboardInterrupt": ["NgắtBànPhím"],
    "EOFError": ["LỗiHếtTệp", "HếtĐầuVào"],
    "OSError": ["LỗiHệĐiềuHành"],
    "NotImplementedError": ["ChưaCàiĐặt", "ChưaHỗTrợ"],
    "UnicodeError": ["LỗiUnicode", "LỗiMãHóa"],
}


# ---------------------------------------------------------------------------
# 4. PHƯƠNG THỨC SAU DẤU CHẤM (dot methods)
# ---------------------------------------------------------------------------
DOT_ENTRIES: dict[str, list[str]] = {
    # --- chuỗi ---
    "upper": ["viết hoa toàn bộ", "chữ hoa", "in hoa"],
    "lower": ["viết thường toàn bộ", "chữ thường", "in thường"],
    "title": ["viết hoa đầu mỗi từ", "dạng tiêu đề"],
    "capitalize": ["viết hoa chữ đầu", "viết hoa đầu câu"],
    "casefold": ["chuẩn hóa chữ thường", "hạ chữ"],
    "strip": ["cắt khoảng trắng", "bỏ khoảng trắng", "xóa hai đầu"],
    "lstrip": ["cắt trái", "bỏ khoảng trắng trái", "xóa đầu trái"],
    "rstrip": ["cắt phải", "bỏ khoảng trắng phải", "xóa đầu phải"],
    "split": ["tách", "chia", "tách thành danh sách", "cắt theo dấu"],
    "rsplit": ["tách từ phải", "chia từ cuối"],
    "splitlines": ["tách dòng", "chia dòng", "tách thành các dòng"],
    "join": ["nối", "ghép", "nối danh sách", "ghép lại"],
    "replace": ["thay", "thay thế", "đổi", "thay nội dung"],
    "find": ["tìm", "tìm vị trí", "tìm chuỗi con"],
    "rfind": ["tìm từ phải", "tìm vị trí cuối"],
    "index": ["chỉ số", "tìm chỉ số", "vị trí"],
    "rindex": ["chỉ số từ phải", "vị trí cuối"],
    "count": ["đếm", "đếm số lần", "đếm xuất hiện"],
    "startswith": ["bắt đầu bằng", "mở đầu bằng", "có tiền tố"],
    "endswith": ["kết thúc bằng", "tận cùng bằng", "có hậu tố"],
    "format": ["định dạng", "điền khuôn", "thay chỗ trống"],
    "format_map": ["định dạng theo từ điển", "điền khuôn theo bảng"],
    "encode": ["mã hóa", "mã hóa byte", "chuyển thành byte"],
    "decode": ["giải mã", "giải mã byte", "chuyển thành chữ"],
    "isdigit": ["là chữ số", "toàn chữ số"],
    "isalpha": ["là chữ cái", "toàn chữ cái"],
    "isalnum": ["là chữ hoặc số", "toàn chữ và số"],
    "isascii": ["là ascii", "thuộc ascii"],
    "isdecimal": ["là số thập phân", "toàn số thập phân"],
    "isidentifier": ["là tên định danh", "hợp lệ làm tên"],
    "islower": ["là chữ thường", "toàn chữ thường"],
    "isnumeric": ["là số", "toàn ký tự số"],
    "isprintable": ["in được", "là ký tự in được"],
    "isspace": ["là khoảng trắng", "toàn khoảng trắng"],
    "istitle": ["là dạng tiêu đề", "đúng chuẩn tiêu đề"],
    "isupper": ["là chữ hoa", "toàn chữ hoa"],
    "center": ["căn giữa", "canh giữa"],
    "ljust": ["căn trái", "canh lề trái"],
    "rjust": ["căn phải", "canh lề phải"],
    "zfill": ["đệm số 0", "lấp đầy số 0", "thêm số 0 đầu"],
    "partition": ["chia ba phần", "tách theo mẫu"],
    "rpartition": ["chia ba phần từ phải", "tách theo mẫu từ cuối"],
    "removeprefix": ["bỏ tiền tố", "xóa tiền tố"],
    "removesuffix": ["bỏ hậu tố", "xóa hậu tố"],
    "swapcase": ["đảo hoa thường", "đổi ngược hoa thường"],
    "translate": ["dịch ký tự", "ánh xạ ký tự"],
    "maketrans": ["tạo bảng dịch", "lập bảng ánh xạ"],
    "expandtabs": ["bung tab", "đổi tab thành khoảng trắng"],
    # --- danh sách ---
    "append": ["thêm vào cuối", "chèn cuối", "nối thêm"],
    "extend": ["mở rộng", "nối danh sách", "thêm nhiều phần tử"],
    "insert": ["chèn", "chèn vào vị trí", "đưa vào giữa"],
    "remove": ["xóa phần tử", "bỏ phần tử", "gỡ phần tử"],
    "pop": ["lấy ra", "rút phần tử", "lấy và xóa"],
    "clear": ["xóa sạch", "làm rỗng", "dọn sạch"],
    "copy": ["sao chép", "bản sao", "nhân bản"],
    "sort": ["sắp xếp", "xếp lại", "sắp tại chỗ"],
    "reverse": ["đảo ngược", "lật ngược", "đảo tại chỗ"],
    # --- từ điển / tập hợp ---
    "items": ["các mục", "cặp khóa giá trị", "danh sách cặp"],
    "keys": ["các khóa", "danh sách khóa", "tập khóa"],
    "values": ["các giá trị", "danh sách giá trị", "tập giá trị"],
    "get": ["lấy giá trị", "tra cứu", "lấy theo khóa"],
    "setdefault": ["đặt mặc định", "lấy hoặc đặt mặc định"],
    "update": ["cập nhật", "cập nhật thêm", "gộp vào"],
    "popitem": ["lấy cặp cuối", "rút cặp khóa trị"],
    "fromkeys": ["tạo từ khóa", "khởi tạo từ danh sách khóa"],
    "add": ["thêm", "thêm vào tập"],
    "discard": ["bỏ nếu có", "xóa êm"],
    "difference": ["hiệu", "hiệu tập hợp"],
    "difference_update": ["cập nhật hiệu", "trừ tập hợp"],
    "intersection": ["giao", "giao tập hợp"],
    "intersection_update": ["cập nhật giao", "giữ phần chung"],
    "isdisjoint": ["rời nhau", "không giao"],
    "issubset": ["là tập con", "nằm trong tập"],
    "issuperset": ["là tập cha", "chứa tập khác"],
    "symmetric_difference": ["hiệu đối xứng", "phần không chung"],
    "symmetric_difference_update": ["cập nhật hiệu đối xứng", "giữ phần không chung"],
    "union": ["hợp", "hợp tập hợp", "gộp tập"],
    # --- tập tin / luồng ---
    "read": ["đọc", "đọc nội dung", "đọc dữ liệu", "đọc tệp"],
    "readline": ["đọc dòng", "đọc một dòng", "lấy một dòng"],
    "readlines": ["đọc các dòng", "đọc toàn bộ dòng", "lấy danh sách dòng"],
    "write": ["ghi", "viết", "ghi nội dung", "ghi dữ liệu"],
    "writelines": ["ghi các dòng", "viết nhiều dòng", "ghi danh sách dòng"],
    "close": ["đóng", "đóng tệp", "kết thúc tệp"],
    "seek": ["di chuyển con trỏ", "đặt vị trí đọc", "nhảy vị trí"],
    "tell": ["vị trí hiện tại", "con trỏ hiện tại", "đọc vị trí"],
    "flush": ["xả bộ đệm", "đẩy dữ liệu ra", "ghi ngay"],
    "truncate": ["cắt ngắn", "cắt bớt nội dung"],
    "fileno": ["mã tệp", "số mô tả tệp"],
    "readable": ["đọc được", "có thể đọc"],
    "writable": ["ghi được", "có thể ghi"],
    "seekable": ["di chuyển được", "có thể tua"],
    # --- bytes / bytearray ---
    "decode__2": ["giải mã", "chuyển thành chữ"],
    "hex": ["dạng hex", "chuỗi thập lục phân"],
    "fromhex": ["từ hex", "tạo từ chuỗi hex"],
    "count__2": ["đếm", "đếm xuất hiện"],
    "index__2": ["chỉ số", "tìm vị trí"],
    "center__2": ["căn giữa", "canh giữa"],
    "ljust__2": ["căn trái", "canh trái"],
    "rjust__2": ["căn phải", "canh phải"],
    "capitalize__2": ["viết hoa chữ đầu", "viết hoa đầu"],
    "title__2": ["viết hoa đầu từ", "dạng tiêu đề"],
    "splitlines__2": ["tách dòng", "chia dòng"],
    # --- số nguyên / số thực ---
    "bit_length": ["độ dài bit", "số bit"],
    "bit_count": ["đếm bit 1", "số bit bật"],
    "to_bytes": ["đổi thành byte", "chuyển thành byte"],
    "from_bytes": ["từ byte", "tạo từ byte"],
    "as_integer_ratio": ["tỉ lệ nguyên", "phân số tối giản"],
    "is_integer": ["là số nguyên", "không có phần lẻ"],
    "conjugate": ["liên hợp", "số phức liên hợp"],
    "real": ["phần thực", "số thực"],
    "imag": ["phần ảo", "số ảo"],
    # --- pathlib / os.path ---
    "exists": ["tồn tại", "có tồn tại", "kiểm tra tồn tại"],
    "is_file": ["là tệp", "là tập tin", "kiểm tra tệp"],
    "is_dir": ["là thư mục", "kiểm tra thư mục"],
    "read_text": ["đọc văn bản", "đọc nội dung chữ", "đọc tệp chữ"],
    "write_text": ["ghi văn bản", "ghi nội dung chữ", "viết tệp chữ"],
    "read_bytes": ["đọc byte", "đọc dữ liệu byte"],
    "write_bytes": ["ghi byte", "ghi dữ liệu byte"],
    "mkdir": ["tạo thư mục", "làm thư mục"],
    "rmdir": ["xóa thư mục", "gỡ thư mục"],
    "unlink": ["xóa tệp", "gỡ tệp", "bỏ tệp"],
    "rename": ["đổi tên", "đổi tên tệp"],
    "replace__2": ["thay thế", "thay", "đổi"],
    "resolve": ["chuẩn hóa đường dẫn", "lấy đường dẫn tuyệt đối"],
    "absolute": ["tuyệt đối", "đường dẫn tuyệt đối"],
    "glob": ["tìm theo mẫu", "quét mẫu", "liệt kê khớp mẫu"],
    "rglob": ["tìm đệ quy", "quét đệ quy theo mẫu"],
    "iterdir": ["duyệt thư mục", "liệt kê thư mục"],
    "joinpath": ["nối đường dẫn", "ghép đường dẫn"],
    "with_suffix": ["đổi đuôi", "thay phần mở rộng"],
    "with_name": ["đổi tên tệp", "thay tên"],
    "stat": ["thông tin tệp", "lấy thông tin"],
    "touch": ["chạm tệp", "tạo tệp rỗng", "cập nhật thời gian"],
    "chmod": ["đổi quyền", "đặt quyền"],
    "stem": ["tên không đuôi", "phần tên"],
    "suffix": ["đuôi tệp", "phần mở rộng"],
    "suffixes": ["các đuôi tệp", "danh sách phần mở rộng"],
    "parent": ["thư mục cha", "cha"],
    "parents": ["các thư mục cha", "chuỗi cha"],
    "name": ["tên", "tên tệp", "tên cuối"],
    "parts": ["các phần đường dẫn", "thành phần đường dẫn"],
    "as_posix": ["dạng posix", "đường dẫn posix"],
    "as_uri": ["dạng uri", "đường dẫn uri"],
    "home": ["thư mục nhà", "thư mục người dùng"],
    "cwd": ["thư mục hiện tại", "thư mục làm việc"],
    # --- datetime / date / time ---
    "today": ["hôm nay", "ngày hôm nay", "lấy ngày hôm nay"],
    "now": ["bây giờ", "hiện tại", "lấy thời điểm hiện tại"],
    "utcnow": ["bây giờ utc", "hiện tại utc"],
    "fromtimestamp": ["từ dấu thời gian", "từ epoch"],
    "strftime": ["định dạng thời gian", "xuất chuỗi ngày giờ"],
    "strptime": ["đọc chuỗi thời gian", "phân tích ngày giờ"],
    "isoformat": ["dạng iso", "chuỗi iso"],
    "timestamp": ["dấu thời gian", "đổi thành epoch"],
    "date": ["ngày", "lấy ngày"],
    "time": ["giờ", "lấy giờ"],
    "year": ["năm", "lấy năm"],
    "month": ["tháng", "lấy tháng"],
    "day": ["ngày trong tháng", "lấy ngày"],
    "hour": ["giờ trong ngày", "lấy giờ"],
    "minute": ["phút", "lấy phút"],
    "second": ["giây", "lấy giây"],
    "microsecond": ["micro giây", "phần triệu giây"],
    "weekday": ["thứ trong tuần", "số thứ"],
    "isoweekday": ["thứ iso", "thứ theo iso"],
    "isocalendar": ["lịch iso", "bộ lịch iso"],
    "replace__3": ["thay thế", "thay thành phần"],
    "astimezone": ["đổi múi giờ", "chuyển múi giờ"],
    "total_seconds": ["tổng số giây", "đổi thành giây"],
    "days": ["số ngày", "tổng ngày"],
    "seconds": ["số giây", "tổng giây"],
    "microseconds": ["số micro giây", "tổng micro giây"],
    "sleep": ["tạm dừng", "ngủ", "chờ"],
    # --- re.Match ---
    "group": ["nhóm", "lấy nhóm", "kết quả nhóm"],
    "groups": ["các nhóm", "toàn bộ nhóm"],
    "groupdict": ["từ điển nhóm", "nhóm có tên"],
    "start": ["vị trí bắt đầu", "điểm bắt đầu"],
    "end": ["vị trí kết thúc", "điểm kết thúc"],
    "span": ["khoảng khớp", "đoạn khớp"],
    "expand": ["mở rộng mẫu", "khai triển"],
    # --- hashlib ---
    "update__2": ["cập nhật", "nạp thêm dữ liệu"],
    "digest": ["giá trị băm", "tóm tắt nhị phân"],
    "hexdigest": ["băm hex", "chuỗi băm hex"],
    # --- sqlite3 ---
    "execute": ["thực thi", "chạy truy vấn"],
    "executemany": ["thực thi nhiều", "chạy nhiều truy vấn"],
    "executescript": ["thực thi script", "chạy mã sql"],
    "fetchone": ["lấy một hàng", "đọc một dòng"],
    "fetchmany": ["lấy nhiều hàng", "đọc nhiều dòng"],
    "fetchall": ["lấy tất cả hàng", "đọc toàn bộ dòng"],
    "commit": ["xác nhận", "lưu thay đổi"],
    "rollback": ["hoàn tác", "quay lui"],
    "cursor": ["con trỏ", "tạo con trỏ"],
    "connect": ["kết nối", "mở kết nối"],
    # --- unittest ---
    "assertEqual": ["khẳng định bằng", "kiểm tra bằng"],
    "assertNotEqual": ["khẳng định khác", "kiểm tra khác"],
    "assertTrue": ["khẳng định đúng", "kiểm tra đúng"],
    "assertFalse": ["khẳng định sai", "kiểm tra sai"],
    "assertIn": ["khẳng định có trong", "kiểm tra thuộc"],
    "assertNotIn": ["khẳng định không có trong", "kiểm tra không thuộc"],
    "assertIsNone": ["khẳng định rỗng", "kiểm tra là rỗng"],
    "assertIsNotNone": ["khẳng định không rỗng", "kiểm tra khác rỗng"],
    "assertRaises": ["khẳng định phát lỗi", "kiểm tra ném lỗi"],
    "assertAlmostEqual": ["khẳng định gần bằng", "kiểm tra gần bằng"],
    "assertGreater": ["khẳng định lớn hơn", "kiểm tra lớn hơn"],
    "assertLess": ["khẳng định nhỏ hơn", "kiểm tra nhỏ hơn"],
    "setUp": ["chuẩn bị", "thiết lập trước"],
    "tearDown": ["dọn dẹp", "kết thúc sau"],
    # --- argparse ---
    "add_argument": ["thêm tham số", "khai báo tham số"],
    "add_parser": ["thêm bộ phân tích", "tạo lệnh con"],
    "parse_args": ["phân tích tham số", "đọc tham số"],
    "parse_known_args": ["phân tích tham số đã biết", "đọc tham số quen"],
    "add_mutually_exclusive_group": ["nhóm loại trừ", "nhóm chọn một"],
    "format_help": ["định dạng trợ giúp", "tạo hướng dẫn"],
    # --- threading / queue ---
    "start__2": ["bắt đầu", "khởi chạy", "bắt đầu chạy"],
    "join__2": ["chờ kết thúc", "ghép chờ", "đợi xong"],
    "is_alive": ["còn sống", "đang chạy"],
    "daemon": ["luồng nền", "chạy nền"],
    "put": ["đưa vào", "đặt vào hàng đợi"],
    "get_nowait": ["lấy ngay", "lấy không chờ"],
    "task_done": ["xong tác vụ", "hoàn thành việc"],
    "qsize": ["kích thước hàng đợi", "số phần tử chờ"],
    "empty": ["rỗng", "hàng đợi rỗng"],
    "full": ["đầy", "hàng đợi đầy"],
    # --- gzip / zipfile / pickle ---
    "extractall": ["giải nén tất cả", "trích xuất toàn bộ"],
    "extract": ["giải nén", "trích xuất"],
    "namelist": ["danh sách tên", "liệt kê tên"],
    "getnames": ["lấy tên", "danh sách thành viên"],
    "dump": ["ghi đối tượng", "tuần tự hóa ra tệp"],
    "load": ["đọc đối tượng", "giải tuần tự từ tệp"],
    "dumps": ["đóng gói", "tuần tự hóa"],
    "loads": ["mở gói", "giải tuần tự"],
    # --- warnings / inspect ---
    "warn": ["cảnh báo", "phát cảnh báo"],
    "simplefilter": ["đặt bộ lọc", "lọc cảnh báo"],
    "filterwarnings": ["lọc cảnh báo", "thiết lập lọc cảnh báo"],
    "signature": ["chữ ký hàm", "lấy chữ ký"],
    "getmembers": ["lấy thành viên", "liệt kê thành viên"],
    "getsource": ["lấy mã nguồn", "đọc mã nguồn"],
    "isfunction": ["là hàm", "kiểm tra hàm"],
    "isclass": ["là lớp", "kiểm tra lớp"],
    "ismodule": ["là module", "kiểm tra module"],
    # --- text ---
    "format_map__2": ["định dạng theo bảng", "điền khuôn theo từ điển"],
    "wrap": ["ngắt dòng", "bọc dòng"],
    "fill": ["điền dòng", "tạo đoạn ngắt dòng"],
    "dedent": ["bỏ thụt lề", "gỡ thụt lề"],
    "indent": ["thêm thụt lề", "thụt lề"],
    # --- misc ---
}


def _merge_duplicate_dot_targets(mapping: dict[str, list[str]]) -> dict[str, list[str]]:
    """Gộp các khóa trùng đích đã được đánh dấu `__2`, `__3` khi soạn từ điển."""
    merged: dict[str, list[str]] = {}
    for key, values in mapping.items():
        base = key.split("__", 1)[0]
        bucket = merged.setdefault(base, [])
        for value in values:
            if value not in bucket:
                bucket.append(value)
    return merged


DOT_ENTRIES = _merge_duplicate_dot_targets(DOT_ENTRIES)

# Các cụm bổ ngữ giúp "làm dày" từ điển một cách có kiểm soát.
SUFFIX_FAMILIES: dict[str, list[str]] = {
    "read": [" nội dung", " dữ liệu", " tệp", " tập tin"],
    "write": [" nội dung", " dữ liệu", " tệp", " tập tin"],
    "close": [" tệp", " tập tin", " kết nối"],
    "append": [" phần tử", " giá trị", " mục"],
    "remove": [" khỏi danh sách", " khỏi tập", " theo giá trị"],
    "get": [" theo khóa", " từ từ điển"],
    "update": [" từ điển", " dữ liệu"],
    "add": [" phần tử", " vào tập"],
    "insert": [" phần tử", " vào danh sách"],
    "pop": [" phần tử", " phần tử cuối"],
    "extend": [" danh sách", " dãy"],
    "sort": [" danh sách", " theo khóa"],
    "join": [" chuỗi", " danh sách"],
    "split": [" chuỗi", " theo dấu"],
    "find": [" vị trí", " chuỗi con"],
    "count": [" số lần", " phần tử"],
}


def _load_existing_without_grammar() -> tuple[dict[str, str], dict[str, str]]:
    """Nạp từ điển của các tệp chủ đề cũ (bỏ qua grammar.json) để sinh lại không trùng lặp."""
    lex_dir = ROOT_DIR / "kyn" / "lexicon_files"
    base: dict[str, str] = {}
    dot: dict[str, str] = {}
    for fname in TOPIC_LEXICON_FILENAMES:
        if fname == "grammar.json":
            continue
        fpath = lex_dir / fname
        if not fpath.is_file():
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        for ent in data.get("entries", []):
            target = str(ent.get("target", "")).strip()
            flags = ent.get("flags", {})
            store = dot if flags.get("dot_only", False) else base
            for var in ent.get("variants", []):
                clean = " ".join(str(var).strip().split())
                if clean:
                    store[clean] = target
    # Bổ sung các cụm ngữ pháp được sinh tự động trong lexicon.py
    from kyn.lexicon import expand_standard_vietnamese_grammar

    expand_standard_vietnamese_grammar(base, dot)
    return base, dot


def _existing_maps() -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    base_map, dot_map = _load_existing_without_grammar()
    base_lower = {k.lower(): v for k, v in base_map.items()}
    dot_lower = {k.lower(): v for k, v in dot_map.items()}
    base_unacc: dict[str, str] = {}
    dot_unacc: dict[str, str] = {}
    for k, v in base_map.items():
        if len(k.split()) > 1:
            base_unacc.setdefault(strip_accents(k).lower(), v)
    for k, v in dot_map.items():
        dot_unacc.setdefault(strip_accents(k).lower(), v)
    return base_lower, dot_lower, base_unacc, dot_unacc


def _accepted_variants(
    target: str,
    variants: Sequence[str],
    *,
    is_dot: bool,
    store_lower: dict[str, str],
    store_unacc: dict[str, str],
    seen_entries: dict[str, dict[str, int]],
) -> list[str]:
    accepted: list[str] = []
    for raw in variants:
        variant = " ".join(str(raw).strip().split())
        if not variant:
            continue
        lowered = variant.lower()
        if lowered in PROTECTED_SINGLE_IDENTIFIERS:
            continue
        if lowered in store_lower:
            continue
        if len(variant.split()) == 1 and lowered in DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS:
            continue
        unacc = strip_accents(lowered)
        if (is_dot or len(variant.split()) > 1) and unacc in store_unacc:
            if store_unacc[unacc] != target:
                continue
        store_lower[lowered] = target
        store_unacc.setdefault(unacc, target)
        seen_entries[variant] = {"target": target, "is_dot": is_dot}  # type: ignore[assignment]
        accepted.append(variant)
    return accepted


def build_entries() -> tuple[list[dict], dict[str, int]]:
    base_lower, dot_lower, base_unacc, dot_unacc = _existing_maps()
    entries: list[dict] = []
    stats = {"base": 0, "dot": 0, "variants": 0}
    seen: dict[str, dict] = {}

    def add_group(
        mapping: dict[str, list[str]], *, is_dot: bool, category: str,
        add_underscored: bool = True,
    ) -> None:
        store_lower = dot_lower if is_dot else base_lower
        store_unacc = dot_unacc if is_dot else base_unacc
        for target, variants in mapping.items():
            if not variants:
                continue
            expanded: list[str] = []
            for variant in variants:
                if variant in expanded:
                    continue
                expanded.append(variant)
                # Hỗ trợ viết nối bằng gạch dưới: `ngoại_trừ`, `độ_dài`, `phép_cộng`...
                if add_underscored and " " in variant and target not in NO_UNDERSCORE_TARGETS:
                    underscored = variant.replace(" ", "_")
                    if underscored not in expanded:
                        expanded.append(underscored)
            for suffix in SUFFIX_FAMILIES.get(target, []):
                hits = [v for v in variants if len(v.split()) == 1]
                for hit in hits[:2]:
                    combined = f"{hit}{suffix}"
                    if combined not in expanded:
                        expanded.append(combined)
            accepted = _accepted_variants(
                target,
                expanded,
                is_dot=is_dot,
                store_lower=store_lower,
                store_unacc=store_unacc,
                seen_entries=seen,
            )
            if not accepted:
                continue
            flags = dict(DOT_FLAGS) if is_dot else {}
            entries.append(
                {
                    "target": target,
                    "category": category,
                    "variants": accepted,
                    "flags": flags,
                    "version": VERSION,
                }
            )
            stats["dot" if is_dot else "base"] += 1
            stats["variants"] += len(accepted)

    add_group(KEYWORD_ENTRIES, is_dot=False, category="grammar_keywords")
    add_group(BUILTIN_ENTRIES, is_dot=False, category="builtins")
    add_group(DUNDER_ENTRIES, is_dot=False, category="dunders", add_underscored=False)
    add_group(EXCEPTION_PASCAL_ENTRIES, is_dot=False, category="exceptions_pascal")
    add_group(DOT_ENTRIES, is_dot=True, category="dot_methods")
    return entries, stats


def main() -> int:
    entries, stats = build_entries()
    payload = {
        "_meta": {
            "topic": "grammar",
            "version": VERSION,
            "description": (
                "Cú pháp tiếng Việt tự nhiên, hàm dựng sẵn, dunder và phương thức "
                "thư viện chuẩn phủ sâu cho Kyn"
            ),
            "entry_count": len(entries),
            "soft_keywords": sorted(SOFT_KEYWORDS),
            "block_starters": sorted(BLOCK_STARTERS),
            "generated_by": "scripts/generate_grammar_lexicon.py",
        },
        "flags_overrides": FLAGS_OVERRIDES,
        "entries": entries,
    }
    OUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"[OK] Đã ghi {OUT_PATH.name}: {len(entries)} mục "
        f"(base={stats['base']}, dot={stats['dot']}, biến thể={stats['variants']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
