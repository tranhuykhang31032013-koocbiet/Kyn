"""
Trình xuất mã nguồn Kyn thành trang Web HTML độc lập tự chạy (`kyn/html_exporter.py`) — Kyn 1.0.0.

Chỉ cần gõ:
    kyn to-html <file.kyn> -o <app.html>
    python kyn_single.py to-html <file.kyn> -o <app.html>

Sinh ra một tệp HTML standalone nhúng (bộ dịch JS chạy offline; thực thi Python qua Pyodide CDN):
- Bộ chuyển đổi Kyn -> Python viết bằng JavaScript (từ điển ánh xạ rút gọn nhúng trực tiếp),
  bảo vệ chuỗi/ký tự đặc biệt, nhận diện tên riêng do người dùng khai báo để không dịch nhầm;
- Sandbox thực thi Python/Pyodide trên trình duyệt.

Nhờ vậy, khi người dùng sửa mã nguồn tiếng Việt trong ô `#src` và bấm
"▶ Chạy Mã Nguồn", trang sẽ **dịch lại thật** từ `#src` sang `#pycode` rồi mới thực thi.
"""

import functools
import html
import json
import keyword
import pathlib
import re

from ._version import BRIDGE_VERSION
from .lexicon import BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY
from .transpiler import DEFAULT_TRANSPILER

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)

# Các target cú pháp Python cần có trong từ điển rút gọn.
_TARGET_CÚ_PHÁP = set(keyword.kwlist) | {
    "True", "False", "None", "and", "or", "not", "in", "is",
    "if not", "is not", "not in", "elif", "else", "try", "except",
    "finally", "with", "as", "lambda", "yield", "assert", "del",
    "global", "nonlocal", "pass", "break", "continue", "raise",
    "import", "from", "return", "def", "class", "async", "await",
    "for", "while", "if",
}

# Các hàm/ngoại lệ builtin phổ biến cần dịch trong trình duyệt.
_TARGET_BUILTIN = {
    "print", "input", "len", "range", "str", "int", "float", "bool",
    "list", "dict", "set", "tuple", "sum", "min", "max", "abs", "sorted",
    "enumerate", "zip", "map", "filter", "round", "pow", "divmod", "any",
    "all", "reversed", "isinstance", "issubclass", "type", "repr", "hash",
    "iter", "next", "open", "super", "property", "staticmethod",
    "classmethod", "getattr", "setattr", "hasattr", "delattr",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "AttributeError", "RuntimeError", "ZeroDivisionError", "StopIteration",
    "FileNotFoundError", "NotImplementedError", "OSError", "frozenset",
    "bytes", "bytearray", "complex", "ord", "chr", "format", "vars",
    "dir", "id", "callable",
}

# Các phương thức phổ biến sau dấu chấm cần dịch.
_TARGET_PHƯƠNG_THỨC = {
    "upper", "lower", "title", "capitalize", "strip", "lstrip", "rstrip",
    "split", "join", "replace", "find", "rfind", "count", "startswith",
    "endswith", "format", "encode", "decode", "isdigit", "isalpha",
    "isalnum", "isspace", "zfill", "center", "ljust", "rjust",
    "append", "extend", "insert", "remove", "pop", "clear", "copy",
    "sort", "reverse", "index", "keys", "values", "items", "get",
    "update", "setdefault", "popitem", "add", "discard", "union",
    "intersection", "difference", "issubset", "issuperset",
    "read", "readline", "readlines", "write", "writelines", "close",
    "seek", "tell", "splitlines", "swapcase", "casefold",
}

_CHỮ_HỢP_LỆ = re.compile(r"^[\w\s]+$", re.UNICODE)

# Bộ cụm cốt lõi bắt buộc phải có trong bản đồ (không phụ thuộc giới hạn tự động).
# Đây là các cú pháp/tiện ích mà người dùng gần như chắc chắn dùng khi sửa mã trong trình duyệt.
_CỤM_CỐT_LÕI: dict[str, str] = {
    # Điều kiện & vòng lặp
    "nếu": "if", "nếu như": "if", "nếu mà": "if", "giả sử": "if",
    "nếu không": "elif", "còn nếu": "elif", "hoặc nếu": "elif",
    "không thì": "else", "còn lại": "else", "khác thì": "else",
    "lặp với": "for", "lặp_với": "for", "lặp qua": "for", "lặp_qua": "for",
    "với mỗi": "for", "với_mỗi": "for", "cho": "for", "mỗi": "for",
    "chừng nào": "while", "chừng_nào": "while", "trong khi": "while",
    "trong_khi": "while", "khi mà": "while", "khi_mà": "while",
    "dừng lại": "break", "dừng_lại": "break", "thoát": "break", "ngắt": "break",
    "bỏ qua": "continue", "bỏ_qua": "continue", "tiếp tục": "continue",
    "tiếp_tục": "continue",
    "giữ chỗ": "pass", "giữ_chỗ": "pass", "bỏ trống": "pass",
    # Định nghĩa
    "hàm": "def", "định nghĩa hàm": "def", "tạo hàm": "def",
    "lớp": "class", "lớp đối tượng": "class", "tạo lớp": "class",
    "trả về": "return", "trả_về": "return", "trả lại": "return", "trả_lại": "return",
    "hàm ẩn danh": "lambda", "hàm_ẩn_danh": "lambda", "hàm ngắn": "lambda",
    "sinh ra": "yield", "nhường": "yield", "phát ra": "yield",
    "bất đồng bộ": "async", "bất_đồng_bộ": "async", "dị bộ": "async",
    "chờ": "await", "đợi": "await", "chờ đợi": "await",
    # Nhập / ngoại lệ
    "nhập": "import", "nhập thư viện": "import", "dùng thư viện": "import",
    "từ": "from", "từ thư viện": "from",
    "như": "as", "như là": "as", "dưới tên": "as",
    "với": "with", "dùng với": "with", "mở ngữ cảnh": "with",
    "thử": "try", "bắt lỗi": "except", "bắt_lỗi": "except",
    "ngoại lệ": "except", "ngoại_lệ": "except", "ngoại trừ": "except",
    "bất kể": "finally", "sau cùng": "finally", "cuối cùng": "finally",
    "ném": "raise", "ném lỗi": "raise", "báo lỗi": "raise",
    "đảm bảo": "assert", "khẳng định": "assert", "kiểm chứng": "assert",
    "xóa": "del", "xóa bỏ": "del", "hủy": "del",
    "toàn cục": "global", "khai báo toàn cục": "global",
    "biến ngoài": "nonlocal", "phi cục bộ": "nonlocal",
    # Toán tử logic & hằng
    "và": "and", "hoặc": "or", "không": "not", "không phải": "not",
    "thuộc": "in", "nằm trong": "in", "là": "is", "chính là": "is",
    "đúng": "True", "sai": "False", "rỗng": "None", "không có": "None",
    # Hàm dựng sẵn thường dùng
    "in ra": "print", "in_ra": "print", "in": "print",
    "xuất ra": "print", "xuất_ra": "print", "hiển thị": "print",
    "độ dài": "len", "độ_dài": "len", "kích thước": "len", "số lượng": "len",
    "phạm vi": "range", "phạm_vi": "range", "dãy số": "range", "dãy_số": "range",
    "tổng": "sum", "tính tổng": "sum", "danh sách": "list", "danh_sách": "list",
    "sắp xếp": "sorted", "sắp_xếp": "sorted",
    "nhập từ bàn phím": "input", "giá trị tuyệt đối": "abs",
    # Phương thức đặc biệt (dunder) phổ biến
    "khởi tạo": "__init__", "khởi_tạo": "__init__",
    "hàm khởi tạo": "__init__", "hàm_khởi_tạo": "__init__",
    "đại diện": "__repr__", "đại_diện": "__repr__",
    "biểu diễn chuỗi": "__str__", "biểu_diễn_chuỗi": "__str__",
    "biểu diễn kỹ thuật": "__repr__", "biểu_diễn_kỹ_thuật": "__repr__",
    "độ dài đối tượng": "__len__", "độ_dài_đối_tượng": "__len__",
    "lấy phần tử": "__getitem__", "lấy_phần_tử": "__getitem__",
    "gán phần tử": "__setitem__", "gán_phần_tử": "__setitem__",
    "bộ lặp": "__iter__", "bộ_lặp": "__iter__",
    "kế tiếp": "__next__", "kế_tiếp": "__next__",
    "gọi đối tượng": "__call__", "gọi_đối_tượng": "__call__",
    "vào ngữ cảnh": "__enter__", "vào_ngữ_cảnh": "__enter__",
    "ra khỏi ngữ cảnh": "__exit__", "ra_khỏi_ngữ_cảnh": "__exit__",
    "kiểm tra chứa": "__contains__", "kiểm_tra_chứa": "__contains__",
}



def _lọc_bản_đồ(
    nguồn: dict[str, str],
    target_cho_phép: set,
    giới_hạn_mỗi_target: int,
) -> dict[str, str]:
    """
    Lọc từ điển gốc thành bản đồ rút gọn: chỉ giữ target cần thiết, giới hạn số biến thể
    mỗi target (ưu tiên cụm ngắn gọn) để tệp HTML không phình to.
    """
    theo_target: dict[str, list] = {}
    for cụm, target in nguồn.items():
        if target not in target_cho_phép:
            continue
        cụm_chuẩn = " ".join(str(cụm).split())
        if not cụm_chuẩn or not _CHỮ_HỢP_LỆ.match(cụm_chuẩn):
            continue
        if len(cụm_chuẩn) > 60:
            continue
        theo_target.setdefault(target, []).append(cụm_chuẩn)

    kết_quả: dict[str, str] = {}
    for target, các_cụm in theo_target.items():
        # Ưu tiên cụm có khoảng trắng (cú pháp tự nhiên) trước cụm nối bằng gạch dưới,
        # sau đó ưu tiên cụm ít từ và ngắn để bản đồ gọn nhưng vẫn đủ cú pháp cốt lõi.
        các_cụm = sorted(
            set(các_cụm),
            key=lambda c: (0 if " " in c else 1, len(c.split()), len(c), c),
        )
        for cụm in các_cụm[:giới_hạn_mỗi_target]:
            kết_quả[cụm] = target
    return kết_quả


@functools.lru_cache(maxsize=1)
def _tạo_bản_đồ_rút_gọn() -> tuple[dict[str, str], dict[str, str]]:
    """Tạo cặp `(bản_đồ_cú_pháp, bản_đồ_phương_thức)` rút gọn từ từ điển Kyn."""
    bản_đồ_cú_pháp = _lọc_bản_đồ(
        BASE_VIETNAMESE_DICTIONARY,
        _TARGET_CÚ_PHÁP | _TARGET_BUILTIN,
        giới_hạn_mỗi_target=26,
    )
    bản_đồ_phương_thức = _lọc_bản_đồ(
        DOT_METHOD_DICTIONARY,
        _TARGET_PHƯƠNG_THỨC,
        giới_hạn_mỗi_target=10,
    )
    # Cụm cốt lõi được ưu tiên tuyệt đối, bảo đảm các cú pháp then chốt luôn có mặt.
    bản_đồ_cú_pháp.update(_CỤM_CỐT_LÕI)
    for cụm_cốt_lõi, target in _CỤM_CỐT_LÕI.items():
        if target in _TARGET_PHƯƠNG_THỨC:
            bản_đồ_phương_thức.setdefault(cụm_cốt_lõi, target)
    # Loại khóa "in" (nghĩa là print trong tiếng Việt) để không dịch nhầm từ khóa
    # Python `in` khi người dùng dán mã Python vào ô soạn thảo.
    bản_đồ_cú_pháp.pop("in", None)
    return bản_đồ_cú_pháp, bản_đồ_phương_thức


def _json_an_toàn(obj: object) -> str:
    """Serialize JSON an toàn để nhúng trực tiếp trong thẻ `<script>`."""
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


HTML_APP_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>%%KYN_TITLE%% — Kyn Standalone Web App</title>
    <style>
        :root {
            --bg: #090d16;
            --panel: #131b2e;
            --border: #23314d;
            --accent: #38bdf8;
            --text: #f8fafc;
            --muted: #94a3b8;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
            background: var(--bg);
            color: var(--text);
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 16px;
            min-height: 100vh;
        }
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border);
            padding-bottom: 12px;
        }
        h1 { font-size: 1.4rem; color: var(--accent); display: flex; align-items: center; gap: 8px; }
        .badge { background: rgba(56, 189, 248, 0.2); color: var(--accent); font-size: 0.8rem; padding: 4px 10px; border-radius: 999px; }
        .box { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
        .box-title { background: #1a243d; padding: 8px 16px; font-size: 0.85rem; color: var(--muted); font-weight: 600; display: flex; justify-content: space-between; }
        textarea { width: 100%; min-height: 220px; background: transparent; color: #f1f5f9; border: none; padding: 16px; font-family: Consolas, monospace; font-size: 0.95rem; line-height: 1.5; resize: vertical; outline: none; }
        pre { padding: 16px; font-family: Consolas, monospace; font-size: 0.95rem; line-height: 1.5; color: #4ade80; min-height: 120px; white-space: pre-wrap; }
        button { background: var(--accent); color: #090d16; border: none; padding: 10px 20px; border-radius: 6px; font-weight: 700; cursor: pointer; transition: all 0.2s; }
        button:hover { background: #0284c7; color: white; }
    </style>
</head>
<body>
    <header>
        <h1>🇻🇳 %%KYN_TITLE%% <span class="badge">Kyn v%%KYN_VERSION%% Standalone</span></h1>
        <button onclick="runKyn()">▶ Chạy Mã Nguồn</button>
    </header>

    <div class="box">
        <div class="box-title">
            <span>MÃ NGUỒN TIẾNG VIỆT (KYN)</span>
            <span>Tự dịch lại mỗi lần chạy</span>
        </div>
        <textarea id="src" spellcheck="false">%%KYN_SOURCE%%</textarea>
    </div>

    <div class="box">
        <div class="box-title">
            <span>MÃ PYTHON ĐÃ BIÊN DỊCH (PYTHON CODE)</span>
            <span id="transpile-status">Sẵn sàng</span>
        </div>
        <textarea id="pycode" readonly spellcheck="false">%%KYN_TRANSPILED%%</textarea>
    </div>

    <div class="box">
        <div class="box-title">
            <span>KẾT QUẢ ĐẦU RA (CONSOLE OUTPUT)</span>
            <span id="status">Sẵn sàng</span>
        </div>
        <pre id="output">Nhấn "▶ Chạy Mã Nguồn" để xem kết quả...</pre>
    </div>

    <script>
        // ────────────────────────────────────────────────────────────────
        // Từ điển ánh xạ Kyn -> Python rút gọn (nhúng trực tiếp, không cần mạng).
        // ────────────────────────────────────────────────────────────────
        const KYN_BASE_MAP = %%KYN_BASE_MAP%%;
        const KYN_DOT_MAP = %%KYN_DOT_MAP%%;

        const _WORD_CLASS = '[\\p{L}\\p{N}_]';
        const _TEN = '[\\p{L}_][\\p{L}\\p{N}_]*';

        // Các tên đặc biệt (dunder) phải được dịch kể cả khi người dùng khai báo chúng.
        const _TEN_DAC_BIET = {
            'khoi tao': '__init__', 'khởi tạo': '__init__', 'khoi_tao': '__init__', 'khởi_tạo': '__init__',
            'hàm khởi tạo': '__init__', 'hàm_khởi_tạo': '__init__',
            'đại diện': '__repr__', 'đại_diện': '__repr__', 'dai dien': '__repr__', 'dai_dien': '__repr__',
            'biểu diễn chuỗi': '__str__', 'biểu_diễn_chuỗi': '__str__',
            'biểu diễn kỹ thuật': '__repr__', 'biểu_diễn_kỹ_thuật': '__repr__',
            'lấy phần tử': '__getitem__', 'lấy_phần_tử': '__getitem__',
            'gán phần tử': '__setitem__', 'gán_phần_tử': '__setitem__',
            'bộ lặp': '__iter__', 'bộ_lặp': '__iter__',
            'kế tiếp': '__next__', 'kế_tiếp': '__next__',
            'gọi đối tượng': '__call__', 'gọi_đối_tượng': '__call__',
            'vào ngữ cảnh': '__enter__', 'vào_ngữ_cảnh': '__enter__',
            'ra khỏi ngữ cảnh': '__exit__', 'ra_khỏi_ngữ_cảnh': '__exit__',
            'kiểm tra chứa': '__contains__', 'kiểm_tra_chứa': '__contains__'
        };

        function _escapeRegExp(s) {
            return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        }

        function _chuẩn_hóa_cụm(s) {
            return s.trim().toLowerCase().replace(/\s+/g, ' ');
        }

        // Xây dựng MỘT regex tổ hợp cho mỗi bản đồ và thay thế trong MỘT lượt.
        // Nhờ vậy văn bản tiếng Anh vừa sinh ra (ví dụ "in") không bị dịch lại lần nữa
        // thành một khóa tiếng Việt khác (lỗi cascade của thay thế tuần tự).
        function _tạo_bộ_dịch(bản_đồ, là_phương_thức) {
            const tra_cứu = {};
            const các_khóa = Object.keys(bản_đồ).sort((a, b) => b.length - a.length);
            for (const khóa of các_khóa) {
                tra_cứu[_chuẩn_hóa_cụm(khóa)] = bản_đồ[khóa];
            }
            const các_mẫu = các_khóa.map((khóa) =>
                khóa.trim().split(/\s+/).map(_escapeRegExp).join('\\s+')
            );
            const lõi = '(' + các_mẫu.join('|') + ')';
            const mẫu = là_phương_thức
                ? ('\\.\\s*' + lõi)
                : ('(?<!' + _WORD_CLASS + ')' + lõi + '(?!' + _WORD_CLASS + ')');
            return { re: new RegExp(mẫu, 'giu'), tra_cứu: tra_cứu };
        }

        function _áp_dụng_bản_đồ(văn_bản, bộ_dịch, là_phương_thức) {
            return văn_bản.replace(bộ_dịch.re, (toàn_bộ, cụm) => {
                const đích = bộ_dịch.tra_cứu[_chuẩn_hóa_cụm(cụm)];
                if (!đích) return toàn_bộ;
                return là_phương_thức ? ('.' + đích) : đích;
            });
        }

        const _BASE_DICT = _tạo_bộ_dịch(KYN_BASE_MAP, false);
        const _DOT_DICT = _tạo_bộ_dịch(KYN_DOT_MAP, true);

        // Bảo vệ chuỗi (kể cả triple-quote, raw-string, f-string) và ghi chú '#'
        // bằng placeholder, để bộ dịch không bao giờ sửa nội dung văn bản.
        function _che_chuỗi_va_ghi_chú(src) {
            const kho = [];
            let ra = '';
            let i = 0;
            while (i < src.length) {
                const ch = src[i];
                if (ch === '#') {
                    let j = src.indexOf('\n', i);
                    if (j < 0) j = src.length;
                    kho.push(src.slice(i, j));
                    ra += '\u0001' + (kho.length - 1) + '\u0001';
                    i = j;
                    continue;
                }
                const m = src.slice(i).match(/^[rRbBuUfF]{0,2}('{3}|"{3}|'|")/);
                if (m) {
                    const tiền_tố = m[0].slice(0, m[0].length - m[1].length);
                    const nháy = m[1];
                    const raw = /[rR]/.test(tiền_tố);
                    let j = i + m[0].length;
                    while (j < src.length) {
                        if (!raw && src[j] === '\\') { j += 2; continue; }
                        if (src.startsWith(nháy, j)) { j += nháy.length; break; }
                        j++;
                    }
                    kho.push(src.slice(i, j));
                    ra += '\u0001' + (kho.length - 1) + '\u0001';
                    i = j;
                    continue;
                }
                ra += ch;
                i++;
            }
            return { van_ban: ra, kho: kho };
        }

        // Thu thập tên riêng do người dùng khai báo (biến, hàm, lớp, tham số, vòng lặp,
        // alias ngoại lệ) để không dịch nhầm chúng thành hàm builtin.
        function _thu_thập_tên_riêng(van_ban) {
            const tên = new Set();
            const thêm = (chuỗi) => {
                const re = new RegExp(_TEN, 'gu');
                let m;
                while ((m = re.exec(chuỗi)) !== null) tên.add(m[0]);
            };

            let re = new RegExp('(?:^|\\n)[ \\t]*(?:hàm|def|lớp|class)\\s+(' + _TEN + ')', 'gu');
            let m;
            while ((m = re.exec(van_ban)) !== null) thêm(m[1]);

            re = new RegExp('(?:^|\\n)[ \\t]*(' + _TEN + '(?:\\s*,\\s*' + _TEN + ')*)\\s*(?:=|\\+=|-=|\\*=|/=|%=|//=|\\*\\*=|:=)', 'gu');
            while ((m = re.exec(van_ban)) !== null) thêm(m[1]);

            re = new RegExp('(?:lặp\\s+với|cho|for)\\s+(' + _TEN + '(?:\\s*,\\s*' + _TEN + ')*)\\s+(?:trong|in)\\b', 'gu');
            while ((m = re.exec(van_ban)) !== null) thêm(m[1]);

            re = new RegExp('(?:như|as)\\s+(' + _TEN + ')', 'gu');
            while ((m = re.exec(van_ban)) !== null) thêm(m[1]);

            re = new RegExp('(?:hàm|def)\\s+' + _TEN + '\\s*\\(([^)]*)\\)', 'gu');
            while ((m = re.exec(van_ban)) !== null) {
                for (const phần of m[1].split(',')) {
                    const khớp = phần.trim().match(new RegExp('^(' + _TEN + ')', 'u'));
                    if (khớp) thêm(khớp[1]);
                }
            }

            re = new RegExp('(?:global|nonlocal|toàn\\s+cục|không\\s+cục\\s+bộ)\\s+(' + _TEN + '(?:\\s*,\\s*' + _TEN + ')*)', 'gu');
            while ((m = re.exec(van_ban)) !== null) thêm(m[1]);

            return tên;
        }

        function _bảo_vệ_tên_riêng(van_ban, kho, tên_riêng) {
            let ra = van_ban;
            const sắp_xếp = Array.from(tên_riêng).sort((a, b) => b.length - a.length);
            for (const tên of sắp_xếp) {
                if (_TEN_DAC_BIET[_chuẩn_hóa_cụm(tên)]) continue;
                const mẫu = new RegExp('(?<!' + _WORD_CLASS + ')' + _escapeRegExp(tên) + '(?!' + _WORD_CLASS + ')', 'gu');
                ra = ra.replace(mẫu, () => {
                    kho.push(tên);
                    return '\u0001' + (kho.length - 1) + '\u0001';
                });
            }
            return ra;
        }

        // Bảo vệ tên thuộc tính sau dấu '.' khỏi bản đồ cú pháp;
        // chỉ bản đồ phương thức (DOT_MAP) được phép dịch chúng.
        function _bảo_vệ_thuộc_tính(van_ban, kho) {
            const mẫu = new RegExp('\\.\\s*(' + _TEN + ')', 'gu');
            return van_ban.replace(mẫu, (toàn_bộ, tên) => {
                kho.push(tên);
                return toàn_bộ.slice(0, toàn_bộ.length - tên.length) + '\u0001' + (kho.length - 1) + '\u0001';
            });
        }

        function transpileKyn(src) {
            const che = _che_chuỗi_va_ghi_chú(src);
            let văn_bản = che.van_ban;
            const kho = che.kho;

            const tên_riêng = _thu_thập_tên_riêng(văn_bản);
            văn_bản = _bảo_vệ_tên_riêng(văn_bản, kho, tên_riêng);

            văn_bản = _áp_dụng_bản_đồ(văn_bản, _DOT_DICT, true);
            văn_bản = _bảo_vệ_thuộc_tính(văn_bản, kho);

            văn_bản = _áp_dụng_bản_đồ(văn_bản, _BASE_DICT, false);
            // "nếu không:" đứng một mình là else, còn "nếu không <điều kiện>:" là elif.
            văn_bản = văn_bản.replace(/\belif\s*:/g, 'else:');

            return văn_bản.replace(/\u0001(\d+)\u0001/g, (_m, chỉ_số) => kho[Number(chỉ_số)]);
        }

        // ────────────────────────────────────────────────────────────────
        // Thực thi bằng Pyodide
        // ────────────────────────────────────────────────────────────────
        async function runKyn() {
            const output = document.getElementById("output");
            const status = document.getElementById("status");
            const trStatus = document.getElementById("transpile-status");
            const srcCode = document.getElementById("src").value;
            let pyCode = "";
            try {
                pyCode = transpileKyn(srcCode);
                document.getElementById("pycode").value = pyCode;
                trStatus.textContent = "Đã dịch " + srcCode.split("\n").length + " dòng";
                trStatus.style.color = "#4ade80";
            } catch (err) {
                output.textContent = "Lỗi dịch Kyn -> Python: " + err;
                status.textContent = "Lỗi dịch";
                status.style.color = "#f87171";
                return;
            }

            output.textContent = "⚡ Đang tải môi trường thực thi WebAssembly Pyodide...\n(Quá trình này có thể mất vài giây trong lần đầu tiên)\n";
            status.textContent = "Đang tải engine...";
            status.style.color = "#38bdf8";

            try {
                if (!window.pyodide) {
                    const script = document.createElement("script");
                    script.src = "https://cdn.jsdelivr.net/pyodide/v0.25.0/full/pyodide.js";
                    document.head.appendChild(script);
                    await new Promise((resolve, reject) => {
                        script.onload = resolve;
                        script.onerror = () => reject(new Error("Không tải được Pyodide từ CDN."));
                    });
                    window.pyodide = await loadPyodide();
                }
                status.textContent = "Đang chạy...";
                const captured = [];
                window.pyodide.setStdout({ batched: (str) => captured.push(str) });
                await window.pyodide.runPythonAsync(pyCode);
                output.textContent = captured.join("\n") || "(Thực thi thành công, không có kết quả in ra stdout)";
                status.textContent = "Thành công";
                status.style.color = "#4ade80";
            } catch (err) {
                output.textContent = "Lỗi thực thi: " + err;
                status.textContent = "Có lỗi";
                status.style.color = "#f87171";
            }
        }
    </script>
</body>
</html>
"""


def export_to_html(
    source_kyn_path: pathlib.Path,
    output_html_path: pathlib.Path | None = None,
) -> pathlib.Path:
    """Biên dịch tệp `.kyn` thành trang Web HTML độc lập, tự dịch lại khi người dùng sửa mã."""
    source_path = pathlib.Path(source_kyn_path)
    source_code = source_path.read_text(encoding="utf-8")
    transpiled, _ = DEFAULT_TRANSPILER.transpile_with_map(source_code)

    title = source_path.stem.replace("_", " ").title()
    out_path = pathlib.Path(output_html_path) if output_html_path else source_path.with_suffix(".html")

    bản_đồ_cú_pháp, bản_đồ_phương_thức = _tạo_bản_đồ_rút_gọn()

    html_content = HTML_APP_TEMPLATE
    for token, giá_trị in (
        ("%%KYN_TITLE%%", html.escape(title)),
        ("%%KYN_VERSION%%", __version__),
        ("%%KYN_SOURCE%%", html.escape(source_code)),
        ("%%KYN_TRANSPILED%%", html.escape(transpiled)),
        ("%%KYN_BASE_MAP%%", _json_an_toàn(bản_đồ_cú_pháp)),
        ("%%KYN_DOT_MAP%%", _json_an_toàn(bản_đồ_phương_thức)),
    ):
        html_content = html_content.replace(token, giá_trị)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_content, encoding="utf-8")
    return out_path
