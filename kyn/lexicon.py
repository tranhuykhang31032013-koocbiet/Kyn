"""
Quản lý từ điển song ngữ Việt - Anh (`lexicon.py`).

Chức năng:
- Nạp từ điển theo chủ đề từ thư mục `kyn/lexicon_files/*.json` (có `_meta.version`
  và cờ ngữ cảnh `ContextFlags`: `dot_only`, `call_only`, `annotation_only`, `infix_only`),
  hoặc từ tập tin hợp nhất `lexicon_data.json` / TOML.
- Cung cấp hàm chuẩn hóa bỏ dấu tiếng Việt (`strip_vietnamese_accents`).
- Mở rộng các biến thể ngữ pháp tiếng Việt phổ thông (`expand_standard_vietnamese_grammar`).
- Kiểm tra tính toàn vẹn của từ điển: phát hiện trùng lặp, xung đột ánh xạ,
  va chạm không dấu, cờ từ đơn nguy hiểm và chuỗi tiền tố chồng lấn (`audit_lexicon`).
"""

import functools
import itertools
import json
import pathlib
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


_DEFAULT_LEXICON_PATH = pathlib.Path(__file__).with_name("lexicon_data.json")
_DEFAULT_LEXICON_DIR = pathlib.Path(__file__).with_name("lexicon_files")

TOPIC_LEXICON_FILENAMES: tuple[str, ...] = (
    "core.json",
    "operators.json",
    "str.json",
    "collections.json",
    "exceptions.json",
    "math.json",
    "stdlib.json",
    "grammar.json",
    "extra.json",
    "asyncio.json",
    "database.json",
    "logging.json",
    "network.json",
    "pathlib.json",
    "system.json",
    "threading.json",
    "typing.json",
    "algorithms.json",
    "utilities.json",
)

# Tên phương thức riêng theo từng module, dùng để phân giải các cụm trùng nghĩa.
# Ví dụ `tìm kiếm` sau `str` là `.find`, nhưng sau `re` phải là `.search`;
# `nạp` sau `json` là `.loads` (đọc chuỗi), không phải `input`.
MODULE_DOT_OVERRIDES: dict[str, dict[str, str]] = {
    "re": {
        "tìm": "search",
        "tìm kiếm": "search",
        "tìm mẫu": "search",
        "tìm đầu tiên": "search",
        "tìm tất cả": "findall",
        "tìm mọi kết quả": "findall",
        "lặp kết quả": "finditer",
        "duyệt kết quả": "finditer",
        "khớp": "match",
        "khớp đầu": "match",
        "khớp toàn bộ": "fullmatch",
        "so khớp trọn vẹn": "fullmatch",
        "thay thế": "sub",
        "thay thế theo mẫu": "sub",
        "thay thế và đếm": "subn",
        "tách": "split",
        "biên dịch": "compile",
        "biên dịch mẫu": "compile",
        "thoát ký tự": "escape",
        "thoát đặc biệt": "escape",
    },
    "json": {
        "nạp": "loads",
        "nạp chuỗi": "loads",
        "nạp từ chuỗi": "loads",
        "đọc chuỗi": "loads",
        "giải mã": "loads",
        "đọc tệp": "load",
        "nạp tệp": "load",
        "nạp từ tệp": "load",
        "xuất": "dumps",
        "xuất chuỗi": "dumps",
        "ghi chuỗi": "dumps",
        "mã hóa": "dumps",
        "ghi tệp": "dump",
        "xuất ra tệp": "dump",
        "ghi vào tệp": "dump",
    },
    "math": {
        "căn bậc hai": "sqrt",
        "căn bậc ba": "cbrt",
        "lũy thừa": "pow",
        "trị tuyệt đối": "fabs",
        "logarit tự nhiên": "log",
        "logarit cơ số mười": "log10",
        "số pi": "pi",
        "số e": "e",
        "vô cùng": "inf",
    },
    "random": {
        "ngẫu nhiên": "random",
        "chọn": "choice",
        "chọn ngẫu nhiên": "choice",
        "xáo trộn": "shuffle",
        "trộn ngẫu nhiên": "shuffle",
        "lấy mẫu": "sample",
        "số nguyên ngẫu nhiên": "randint",
        "số thực ngẫu nhiên": "uniform",
        "khởi tạo hạt giống": "seed",
    },
    "asyncio": {
        "chạy": "run",
        "ngủ": "sleep",
        "tạo tác vụ": "create_task",
        "chờ tất cả": "gather",
        "thu thập": "gather",
        "hàng đợi": "Queue",
        "khóa": "Lock",
        "sự kiện": "Event",
        "bộ bán nguyệt": "Semaphore",
    },
    "statistics": {
        "trung bình": "mean",
        "trung bình cộng": "mean",
        "trung vị": "median",
        "yếu vị": "mode",
        "độ lệch chuẩn": "stdev",
        "phương sai": "variance",
    },
    "sqlite3": {
        "kết nối": "connect",
        "kết nối csdl": "connect",
    },
    "pathlib": {
        "Đường_Dẫn": "Path",
        "ĐườngDẫn": "Path",
        "thư mục hiện tại": "Path.cwd",
    },
    "logging": {
        "gỡ lỗi": "debug",
        "thông tin": "info",
        "cảnh báo": "warning",
        "lỗi": "error",
        "nghiêm trọng": "critical",
        "cấu hình": "basicConfig",
        "lấy nhật ký": "getLogger",
    },
    "threading": {
        "luồng hiện tại": "current_thread",
        "đếm luồng": "active_count",
    },
    "sys": {
        "thoát": "exit",
        "thoát chương trình": "exit",
        "phiên bản": "version",
        "đối số": "argv",
    },
}

# Trong chuỗi `os.path.<thành viên>`, một số tên trùng với `pathlib` nhưng đích Python khác.
OS_PATH_MEMBER_OVERRIDES: dict[str, str] = {
    "joinpath": "join",
    "is_file": "isfile",
    "is_dir": "isdir",
    "absolute": "abspath",
    "resolve": "normpath",
    "iterdir": "listdir",
    "expanduser": "expanduser",
    "samefile": "samefile",
}


DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS: set[str] = {
    "tổng",
    "chuỗi",
    "mảng",
    "logic",
    "đếm",
    "tìm",
    "lấy",
    "thêm",
    "xóa",
}


@dataclass(frozen=True)
class ContextFlags:
    """Cờ ngữ cảnh kiểm soát điều kiện dịch của một mục từ vựng."""

    dot_only: bool = False
    call_only: bool = False
    annotation_only: bool = False
    infix_only: bool = False

    @property
    def has_protective_constraint(self) -> bool:
        """Kiểm tra mục từ có ít nhất một ràng buộc ngữ cảnh bảo vệ hay không."""
        return self.dot_only or self.call_only or self.annotation_only or self.infix_only


DEFAULT_CONTEXT_FLAGS = ContextFlags()
DOT_DEFAULT_CONTEXT_FLAGS = ContextFlags(dot_only=True)


@dataclass(frozen=True)
class LexiconEntry:
    """Một mục từ vựng chuẩn hóa được nạp từ `kyn/lexicon_files/*.json`."""

    target: str
    category: str
    variants: tuple[str, ...]
    flags: ContextFlags = DEFAULT_CONTEXT_FLAGS
    version: str = "1.0.0"
    source_file: str = ""


_VN_ACCENT_TABLE = str.maketrans(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ",
    "aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd"
    "AAAAAAAAAAAAAAAAAEEEEEEEEEEEIIIIIOOOOOOOOOOOOOOOOOUUUUUUUUUUUYYYYYD",
)


@functools.lru_cache(maxsize=131072)
def strip_vietnamese_accents(text: str) -> str:
    """Chuyển đổi chuỗi tiếng Việt có dấu sang không dấu (xử lý đ/Đ và chuẩn NFD)."""
    if text.isascii():
        return text
    if unicodedata.is_normalized("NFC", text):
        return text.translate(_VN_ACCENT_TABLE)
    text = unicodedata.normalize("NFC", text).translate(_VN_ACCENT_TABLE)
    if text.isascii():
        return text
    normalized = unicodedata.normalize("NFD", text)
    without_combining = "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Mn"
    )
    return unicodedata.normalize("NFC", without_combining)


def _read_resource_bytes(target_path: pathlib.Path) -> bytes:
    """Đọc tài nguyên từ filesystem hoặc từ zipimporter (zipapp single-file)."""
    try:
        return target_path.read_bytes()
    except OSError as filesystem_error:
        loader = globals().get("__loader__")
        get_data = getattr(loader, "get_data", None)
        if get_data is not None:
            archive_path = str(target_path)
            try:
                return get_data(archive_path)
            except OSError:
                # Windows zipimporter có thể dùng dấu phân cách '/'.
                try:
                    return get_data(archive_path.replace("\\", "/"))
                except OSError:
                    pass
        raise filesystem_error


def load_lexicon_file(filepath: pathlib.Path | str | None = None) -> dict[str, Any]:
    """Nạp dữ liệu từ điển từ tập tin JSON/TOML, kể cả bên trong zipapp."""
    target_path = pathlib.Path(filepath) if filepath is not None else _DEFAULT_LEXICON_PATH
    suffix = target_path.suffix.lower()
    payload = _read_resource_bytes(target_path)
    if suffix == ".toml":
        if tomllib is None:
            raise RuntimeError("Môi trường Python hiện tại không có sẵn tomllib để đọc file TOML.")
        return tomllib.loads(payload.decode("utf-8"))
    return json.loads(payload.decode("utf-8"))


def load_topic_lexicon_files(
    lexicon_dir: pathlib.Path | str | None = None,
) -> tuple[
    list[LexiconEntry],
    dict[str, str],
    dict[str, str],
    dict[str, ContextFlags],
    dict[str, ContextFlags],
    dict[str, list[str]],
]:
    """
    Nạp toàn bộ các tập tin từ điển theo chủ đề trong `kyn/lexicon_files/`.
    Trả về `(entries, base_dict, dot_dict, base_flags, dot_flags, metadata_sets)`.
    """
    target_dir = pathlib.Path(lexicon_dir) if lexicon_dir is not None else _DEFAULT_LEXICON_DIR
    entries: list[LexiconEntry] = []
    base_dict: dict[str, str] = {}
    dot_dict: dict[str, str] = {}
    base_flags: dict[str, ContextFlags] = {}
    dot_flags: dict[str, ContextFlags] = {}
    metadata_sets: dict[str, list[str]] = {}
    flag_overrides: dict[str, dict[str, bool]] = {}

    if not target_dir.is_dir():
        raw = load_lexicon_file()
        base_dict = dict(raw["BASE_VIETNAMESE_DICTIONARY"])
        dot_dict = dict(raw["DOT_METHOD_DICTIONARY"])
        for k in base_dict:
            base_flags[k] = DEFAULT_CONTEXT_FLAGS
        for k in dot_dict:
            dot_flags[k] = DOT_DEFAULT_CONTEXT_FLAGS
        for m_key in (
            "STDLIB_MODULE_TARGETS",
            "INFIX_OPERATOR_TARGETS",
            "BLOCK_HEADER_TARGETS_BEFORE_COLON",
            "SAFE_UNACCENTED_SINGLE_WORDS",
            "PROTECTED_SINGLE_IDENTIFIERS",
        ):
            metadata_sets[m_key] = list(raw.get(m_key, []))
        return entries, base_dict, dot_dict, base_flags, dot_flags, metadata_sets

    for fname in TOPIC_LEXICON_FILENAMES:
        fpath = target_dir / fname
        if not fpath.is_file():
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "metadata_sets" in data and isinstance(data["metadata_sets"], dict):
            for k, v in data["metadata_sets"].items():
                metadata_sets[k] = list(v)

        if "flags_overrides" in data and isinstance(data["flags_overrides"], dict):
            for k, v in data["flags_overrides"].items():
                if isinstance(v, dict):
                    flag_overrides[k] = dict(v)

        for raw_ent in data.get("entries", []):
            f_dict = raw_ent.get("flags", {})
            cflags = ContextFlags(
                dot_only=bool(f_dict.get("dot_only", False)),
                call_only=bool(f_dict.get("call_only", False)),
                annotation_only=bool(f_dict.get("annotation_only", False)),
                infix_only=bool(f_dict.get("infix_only", False)),
            )
            variants = tuple(str(v) for v in raw_ent.get("variants", []))
            target = str(raw_ent["target"])
            entry = LexiconEntry(
                target=target,
                category=str(raw_ent.get("category", "")),
                variants=variants,
                flags=cflags,
                version=str(raw_ent.get("version", data.get("_meta", {}).get("version", "1.0.0"))),
                source_file=fname,
            )
            entries.append(entry)
            for var in variants:
                clean_var = " ".join(var.strip().split())
                if not clean_var:
                    continue
                if cflags.dot_only:
                    dot_dict[clean_var] = target
                    dot_flags[clean_var] = cflags
                else:
                    base_dict[clean_var] = target
                    base_flags[clean_var] = cflags

    # Áp dụng ghi đè cờ ngữ cảnh (ví dụ: hàm dựng sẵn chỉ dịch khi được gọi).
    for key, overrides in flag_overrides.items():
        target_map = dot_flags if key in dot_flags else base_flags
        if key not in target_map:
            continue
        current = target_map[key]
        target_map[key] = ContextFlags(
            dot_only=bool(overrides.get("dot_only", current.dot_only)),
            call_only=bool(overrides.get("call_only", current.call_only)),
            annotation_only=bool(overrides.get("annotation_only", current.annotation_only)),
            infix_only=bool(overrides.get("infix_only", current.infix_only)),
        )

    return entries, base_dict, dot_dict, base_flags, dot_flags, metadata_sets


def _add_multiword(target_dict: dict[str, str], phrases: Iterable[str], py_target: str) -> None:
    """Thêm các cụm từ ghép (từ 2 âm tiết trở lên) vào từ điển nếu chưa tồn tại."""
    for phrase in phrases:
        clean = (
            " ".join(phrase.strip().split())
            .replace("ra ra ", "ra ")
            .replace("vào vào ", "vào ")
            .replace("từ từ ", "từ ")
            .replace("cho cho ", "cho ")
            .replace("của của ", "của ")
        )
        if clean and len(clean.split()) >= 2:
            target_dict.setdefault(clean, py_target)


def expand_standard_vietnamese_grammar(
    base_kw: dict[str, str], base_dot: dict[str, str]
) -> None:
    """Mở rộng các tổ hợp cụm động từ/bổ ngữ chuẩn tiếng Việt cho built-ins và methods."""
    p_verbs = [
        "in", "in ra", "xuất", "xuất ra", "hiển thị", "hiện", "hiện ra",
        "viết", "viết ra", "ghi", "ghi ra", "tạo", "đưa", "trình bày",
    ]
    p_objs = [
        "", "chữ", "dòng chữ", "chuỗi", "văn bản", "nội dung", "kết quả",
        "thông báo", "dữ liệu", "giá trị", "thông tin", "biểu thức", "dòng",
    ]
    p_locs = [
        "", "ra màn hình", "lên màn hình", "trên màn hình", "ra ngoài màn hình",
        "ra cửa sổ lệnh", "ra thiết bị xuất", "ra dòng lệnh",
    ]
    _add_multiword(
        base_kw,
        (
            " ".join(x for x in (v, o, loc) if x)
            for v, o, loc in itertools.product(p_verbs, p_objs, p_locs)
            if not (v in ("in", "tạo", "đưa") and not o and not loc)
        ),
        "print",
    )

    i_verbs = [
        "nhập", "nhập vào", "đọc", "đọc vào", "lấy", "thu nhận",
        "tiếp nhận", "yêu cầu nhập", "hỏi",
    ]
    i_objs = [
        "", "dữ liệu", "chuỗi", "văn bản", "giá trị", "thông tin",
        "nội dung", "dòng chữ", "câu trả lời", "tham số",
    ]
    i_srcs = [
        "", "từ bàn phím", "từ người dùng", "từ thiết bị nhập",
        "từ cửa sổ lệnh", "từ dòng lệnh", "của người dùng",
    ]
    _add_multiword(
        base_kw,
        (
            " ".join(x for x in (v, o, s) if x)
            for v, o, s in itertools.product(i_verbs, i_objs, i_srcs)
            if not (v in ("đọc", "lấy", "hỏi") and not o and not s)
        ),
        "input",
    )

    if_starts = ["nếu", "nếu như", "giả sử", "giả sử như", "trong trường hợp", "khi điều kiện"]
    if_nots = ["không phải", "không phải là", "chưa phải", "chưa phải là", "không thỏa mãn"]
    _add_multiword(base_kw, (f"{s} {nt}" for s, nt in itertools.product(if_starts, if_nots)), "if not")

    elif_starts = [
        "còn nếu", "còn nếu như", "ngược lại nếu", "ngược lại nếu như",
        "nếu không thì", "nếu không thì nếu", "hoặc nếu", "hoặc nếu như", "bằng không nếu",
    ]
    _add_multiword(base_kw, (f"{s} {nt}" for s, nt in itertools.product(elif_starts, if_nots)), "elif not")

    for_verbs = ["lặp", "duyệt", "xét"]
    for_preps = ["", "qua", "với"]
    for_quants = ["mỗi", "từng", "mỗi một"]
    _add_multiword(
        base_kw,
        (
            " ".join(x for x in (v, p, q) if x)
            for v, p, q in itertools.product(for_verbs, for_preps, for_quants)
        ),
        "for",
    )

    brk_verbs = ["dừng", "thoát", "ngắt", "kết thúc", "chấm dứt", "phá vỡ", "rời khỏi"]
    brk_objs = ["vòng lặp", "khối lặp", "vòng lặp hiện tại", "ngay vòng lặp"]
    _add_multiword(base_kw, (f"{v} {o}" for v, o in itertools.product(brk_verbs, brk_objs)), "break")

    cnt_verbs = ["tiếp tục", "bỏ qua", "chuyển sang", "nhảy sang", "đi tới"]
    cnt_objs = ["vòng lặp", "bước lặp tiếp theo", "lượt lặp kế tiếp", "vòng tiếp theo", "bước này"]
    _add_multiword(base_kw, (f"{v} {o}" for v, o in itertools.product(cnt_verbs, cnt_objs)), "continue")

    conv_prefixes = [
        "ép kiểu", "ép sang", "ép thành", "chuyển sang", "chuyển thành",
        "chuyển đổi sang", "đổi sang", "đổi thành", "khởi tạo kiểu", "biến thành", "lấy kiểu",
    ]
    type_targets = {
        "int": ["số nguyên", "kiểu số nguyên", "giá trị nguyên", "số tự nhiên"],
        "float": ["số thực", "kiểu số thực", "số chấm động", "giá trị thực"],
        "str": ["chuỗi", "chuỗi chữ", "chuỗi ký tự", "văn bản", "kiểu chuỗi", "xâu ký tự"],
        "bool": ["kiểu đúng sai", "giá trị đúng sai", "kiểu luận lý", "giá trị logic"],
        "list": ["danh sách", "mảng động", "kiểu danh sách", "danh sách phần tử"],
        "tuple": ["bộ giá trị", "bộ cố định", "bộ bất biến", "kiểu bộ giá trị"],
        "dict": ["từ điển", "bảng ánh xạ", "kiểu từ điển", "bảng băm"],
        "set": ["tập hợp", "kiểu tập hợp", "tập phần tử duy nhất"],
        "frozenset": ["tập hợp bất biến", "tập hợp tĩnh", "tập hợp cố định"],
        "bytes": ["dãy byte", "chuỗi byte", "mảng byte tĩnh"],
        "bytearray": ["mảng byte", "mảng byte động", "danh sách byte"],
        "complex": ["số phức", "kiểu số phức", "giá trị phức"],
    }
    for py_t, vn_nouns in type_targets.items():
        _add_multiword(
            base_kw,
            (f"{pre} {n}".strip() for pre, n in itertools.product(conv_prefixes, vn_nouns)),
            py_t,
        )

    calc_verbs = ["", "tính", "lấy", "tìm", "xác định", "đo", "kiểm tra", "cho biết"]
    agg_targets = {
        "len": ["độ dài", "kích thước", "số phần tử", "số lượng phần tử", "chiều dài", "độ lớn", "tổng số phần tử"],
        "sum": ["tổng", "tổng cộng", "tổng số", "tổng giá trị", "tổng các phần tử", "tổng đại số"],
        "max": ["lớn nhất", "giá trị lớn nhất", "phần tử lớn nhất", "cực đại", "mức cao nhất", "số lớn nhất"],
        "min": ["nhỏ nhất", "bé nhất", "giá trị nhỏ nhất", "phần tử nhỏ nhất", "cực tiểu", "mức thấp nhất", "số nhỏ nhất"],
        "abs": ["giá trị tuyệt đối", "trị tuyệt đối", "độ lớn tuyệt đối", "khoảng cách tuyệt đối"],
        "round": ["làm tròn", "giá trị làm tròn", "số đã làm tròn", "làm tròn số thực"],
        "sorted": ["sắp xếp", "danh sách sắp xếp", "thứ tự tăng dần", "sắp thứ tự"],
        "reversed": ["đảo ngược", "danh sách đảo ngược", "thứ tự ngược lại", "đảo chiều"],
        "type": ["kiểu dữ liệu", "loại dữ liệu", "kiểu đối tượng", "lớp kiểu"],
        "id": ["định danh bộ nhớ", "địa chỉ bộ nhớ", "mã định danh đối tượng"],
        "hash": ["mã băm", "giá trị băm", "hàm băm"],
        "dir": ["danh sách thuộc tính", "tất cả thuộc tính", "bảng thuộc tính"],
        "repr": ["biểu diễn chuẩn", "chuỗi đại diện", "dạng biểu diễn gốc"],
        "enumerate": ["đánh số thứ tự", "liệt kê kèm chỉ số", "đánh chỉ mục", "kèm vị trí"],
        "zip": ["ghép cặp", "ghép song song", "kết hợp song song", "ghép các danh sách"],
        "range": ["dãy số", "khoảng số", "dãy số nguyên", "cấp số cộng"],
    }
    calc_suffixes = ["", "của", "cho", "trong", "trên"]
    for py_fn, vn_nouns in agg_targets.items():
        _add_multiword(
            base_kw,
            (
                " ".join(x for x in (v, n, s) if x)
                for v, n, s in itertools.product(calc_verbs, vn_nouns, calc_suffixes)
            ),
            py_fn,
        )

    exc_prefixes = ["lỗi", "ngoại lệ", "sự cố", "cảnh báo lỗi", "ngoại lệ lỗi"]
    exc_roots = {
        "SyntaxError": ["cú pháp", "sai cú pháp", "vi phạm cú pháp", "cấu trúc câu lệnh"],
        "IndentationError": ["thụt lề", "canh lề", "sai thụt lề", "thụt đầu dòng"],
        "TabError": ["trộn tab", "ký tự tab", "tab và khoảng trắng"],
        "NameError": ["tên biến", "không tìm thấy tên", "chưa khai báo tên", "định danh không tồn tại"],
        "UnboundLocalError": ["biến cục bộ", "chưa gán biến cục bộ"],
        "TypeError": ["kiểu dữ liệu", "sai kiểu dữ liệu", "không tương thích kiểu", "lệch kiểu"],
        "ValueError": ["giá trị", "sai giá trị", "giá trị không hợp lệ"],
        "ZeroDivisionError": ["chia cho không", "chia cho 0", "mẫu số bằng không"],
        "OverflowError": ["tràn số", "tràn bộ nhớ số học", "vượt giới hạn số"],
        "IndexError": ["chỉ số", "vượt quá chỉ số", "ngoài phạm vi danh sách", "chỉ mục"],
        "KeyError": ["khóa từ điển", "không tìm thấy khóa", "thiếu khóa"],
        "AttributeError": ["thuộc tính", "không có thuộc tính", "sai thuộc tính"],
        "ImportError": ["nạp thư viện", "nhập thư viện", "nạp module"],
        "ModuleNotFoundError": ["không tìm thấy thư viện", "không tìm thấy module", "thiếu thư viện"],
        "FileNotFoundError": ["không tìm thấy tập tin", "không tìm thấy tệp", "không tìm thấy file", "thiếu tập tin"],
        "FileExistsError": ["tập tin đã tồn tại", "tệp đã tồn tại", "file đã tồn tại"],
        "PermissionError": ["quyền truy cập", "không đủ quyền", "từ chối truy cập"],
        "OSError": ["hệ điều hành", "hệ thống tệp"],
        "RecursionError": ["đệ quy", "đệ quy quá sâu", "tràn ngăn xếp đệ quy"],
        "RuntimeError": ["thực thi", "khi đang chạy", "vận hành"],
        "NotImplementedError": ["chưa cài đặt", "chưa triển khai", "chưa hỗ trợ"],
        "AssertionError": ["kiểm chứng", "khẳng định thất bại", "điều kiện đảm bảo"],
        "StopIteration": ["dừng vòng lặp", "kết thúc bộ lặp", "hết phần tử lặp"],
        "EOFError": ["hết tập tin", "kết thúc luồng nhập", "cuối tập tin"],
        "MemoryError": ["bộ nhớ", "tràn bộ nhớ", "hết bộ nhớ"],
        "TimeoutError": ["hết thời gian chờ", "quá thời gian chờ", "quá hạn thời gian"],
        "UnicodeError": ["mã hóa unicode", "ký tự unicode"],
    }
    for py_exc, roots in exc_roots.items():
        _add_multiword(
            base_kw,
            (f"{pre} {r}" for pre, r in itertools.product(exc_prefixes, roots)),
            py_exc,
        )

    m_append_verbs = ["thêm", "chèn thêm", "bổ sung", "đưa thêm", "nối thêm"]
    m_append_objs = ["", "phần tử", "giá trị", "mục", "dữ liệu"]
    m_append_locs = ["vào cuối", "vào cuối danh sách", "vào danh sách", "vào mảng"]
    _add_multiword(
        base_dot,
        (
            " ".join(x for x in (v, o, loc) if x)
            for v, o, loc in itertools.product(m_append_verbs, m_append_objs, m_append_locs)
        ),
        "append",
    )

    m_rem_verbs = ["xóa", "loại bỏ", "gỡ bỏ", "bỏ"]
    m_rem_objs = ["phần tử", "giá trị", "mục", "khỏi danh sách"]
    _add_multiword(base_dot, (f"{v} {o}" for v, o in itertools.product(m_rem_verbs, m_rem_objs)), "remove")

    m_str_methods = {
        "upper": ["viết hoa", "chuyển thành chữ hoa", "đổi sang chữ in hoa", "in hoa toàn bộ", "viết hoa toàn bộ"],
        "lower": ["viết thường", "chuyển thành chữ thường", "đổi sang chữ thường", "viết thường toàn bộ"],
        "strip": ["cắt khoảng trắng", "xóa khoảng trắng", "loại bỏ khoảng trắng", "cắt bỏ khoảng trắng hai đầu"],
        "split": ["tách chuỗi", "chia chuỗi", "cắt chuỗi", "phân tách chuỗi", "tách thành danh sách"],
        "replace": ["thay thế", "thay thế chuỗi", "đổi chuỗi con", "thay nội dung"],
        "startswith": ["bắt đầu bằng", "mở đầu bằng", "có tiền tố là", "khởi đầu với"],
        "endswith": ["kết thúc bằng", "chấm dứt bằng", "có hậu tố là", "tận cùng bằng"],
    }
    for py_m, vn_list in m_str_methods.items():
        _add_multiword(base_dot, vn_list, py_m)


def expand_dense_vietnamese_variants(
    base_kw: dict[str, str],
    base_dot: dict[str, str],
    base_flags: dict[str, ContextFlags] | None = None,
    dot_flags: dict[str, ContextFlags] | None = None,
) -> tuple[int, int]:
    """
    Sinh tự động biến thể gạch dưới cho **mọi** cụm từ nhiều âm tiết trong từ điển.

    Người Việt thường viết `độ_dài`, `sắp_xếp`, `bất_kỳ`, `căn_bậc_hai`... thay vì
    `độ dài`, `sắp xếp`, `bất kỳ`, `căn bậc hai`. Bản thân bộ tách từ của Python chỉ
    tách theo khoảng trắng, nên các biến thể gạch dưới phải được đăng ký tường minh.

    Hàm bổ sung cả dạng có dấu (`sắp_xếp`) lẫn dạng không dấu (`sap_xep`) cho từng
    cụm, giữ nguyên `ContextFlags` của cụm gốc và không ghi đè khóa đã tồn tại.
    Trả về `(số_biến_thể_base_đã_thêm, số_biến_thể_dot_đã_thêm)`.
    """
    added_base = 0
    added_dot = 0
    for target_dict, flags_map, label in (
        (base_kw, base_flags, "base"),
        (base_dot, dot_flags, "dot"),
    ):
        # Bản đồ các biến thể không dấu → tập đích, dùng để tránh sinh ra khóa
        # không dấu nhập nhằng (cùng chuỗi nhưng khác đích Python).
        unaccented_targets: dict[str, set[str]] = {}
        for phrase, target in target_dict.items():
            clean_phrase = " ".join(phrase.strip().split())
            if not clean_phrase:
                continue
            unacc = strip_vietnamese_accents(clean_phrase.replace(" ", "_")).lower()
            unaccented_targets.setdefault(unacc, set()).add(target)

        additions: dict[str, tuple[str, ContextFlags | None]] = {}
        for phrase, target in list(target_dict.items()):
            clean = " ".join(phrase.strip().split())
            words = clean.split()
            if len(words) < 2 or len(words) > 8:
                continue
            flags = flags_map.get(phrase) if flags_map is not None else None
            underscored = clean.replace(" ", "_")
            unaccented = strip_vietnamese_accents(underscored)
            candidates = {
                underscored,
                underscored.lower(),
                unaccented,
                unaccented.lower(),
            }
            for candidate in candidates:
                if not candidate or " " in candidate:
                    continue
                if candidate in target_dict or candidate in additions:
                    continue
                is_unaccented_form = candidate in (unaccented, unaccented.lower())
                if is_unaccented_form and len(unaccented_targets.get(candidate, set())) > 1:
                    continue
                additions[candidate] = (target, flags)
        for candidate, (target, flags) in additions.items():
            target_dict[candidate] = target
            if flags_map is not None and flags is not None:
                flags_map.setdefault(candidate, flags)
        if label == "base":
            added_base = len(additions)
        else:
            added_dot = len(additions)
    return added_base, added_dot


@dataclass
class LexiconAuditReport:
    """Kết quả kiểm toán từ điển."""

    base_count: int
    dot_count: int
    empty_entries: list[str] = field(default_factory=list)
    normalized_conflicts: list[tuple[str, str, str]] = field(default_factory=list)
    unaccented_conflicts: list[tuple[str, str, str]] = field(default_factory=list)
    protected_collisions: list[str] = field(default_factory=list)
    unflagged_dangerous_words: list[str] = field(default_factory=list)
    prefix_chains_count: int = 0

    @property
    def is_valid(self) -> bool:
        return (
            not self.empty_entries
            and not self.normalized_conflicts
            and not self.unaccented_conflicts
            and not self.protected_collisions
            and not self.unflagged_dangerous_words
        )


def audit_lexicon(
    base_dict: dict[str, str],
    dot_dict: dict[str, str],
    protected_identifiers: set[str] | None = None,
    base_flags: dict[str, ContextFlags] | None = None,
    dot_flags: dict[str, ContextFlags] | None = None,
) -> LexiconAuditReport:
    """Kiểm tra tính hợp lệ, xung đột ánh xạ, va chạm không dấu và cờ từ đơn nguy hiểm."""
    protected = protected_identifiers or PROTECTED_SINGLE_IDENTIFIERS
    report = LexiconAuditReport(base_count=len(base_dict), dot_count=len(dot_dict))

    for label, d, flags_map in (
        ("base", base_dict, base_flags),
        ("dot", dot_dict, dot_flags),
    ):
        seen_norm: dict[str, tuple[str, str]] = {}
        seen_unacc: dict[str, tuple[str, str]] = {}
        word_tuples: set[tuple[str, ...]] = set()

        for k, v in d.items():
            clean_k = " ".join(k.strip().split())
            clean_v = v.strip()
            if not clean_k or not clean_v:
                report.empty_entries.append(f"{label}:{k!r}->{v!r}")
                continue

            words = tuple(clean_k.lower().split())
            word_tuples.add(words)
            if label == "base" and len(words) == 1 and clean_k in protected:
                report.protected_collisions.append(clean_k)

            if len(words) == 1 and words[0] in DANGEROUS_SINGLE_WORDS_REQUIRING_FLAGS and flags_map is not None:
                cf = flags_map.get(clean_k, DEFAULT_CONTEXT_FLAGS)
                if not cf.has_protective_constraint:
                    report.unflagged_dangerous_words.append(f"{label}:{clean_k}")

            norm_key = clean_k.lower()
            if norm_key in seen_norm:
                prev_raw, prev_target = seen_norm[norm_key]
                if prev_target != clean_v:
                    report.normalized_conflicts.append(
                        (f"{label}:{prev_raw}/{clean_k}", prev_target, clean_v)
                    )
            else:
                seen_norm[norm_key] = (clean_k, clean_v)

            unacc_key = strip_vietnamese_accents(norm_key)
            if len(words) > 1 or label == "dot" or unacc_key in SAFE_UNACCENTED_SINGLE_WORDS:
                if unacc_key in seen_unacc:
                    prev_u_raw, prev_u_target = seen_unacc[unacc_key]
                    if prev_u_target != clean_v:
                        report.unaccented_conflicts.append(
                            (f"{label}:{prev_u_raw}/{clean_k} ({unacc_key})", prev_u_target, clean_v)
                        )
                else:
                    seen_unacc[unacc_key] = (clean_k, clean_v)

        for wt in word_tuples:
            for prefix_len in range(1, len(wt)):
                if wt[:prefix_len] in word_tuples:
                    report.prefix_chains_count += 1
                    break

    return report


(
    LEXICON_ENTRIES,
    RAW_BASE_VIETNAMESE_DICTIONARY,
    RAW_DOT_METHOD_DICTIONARY,
    BASE_PHRASE_FLAGS,
    DOT_PHRASE_FLAGS,
    _METADATA_SETS,
) = load_topic_lexicon_files()

BASE_VIETNAMESE_DICTIONARY: dict[str, str] = dict(RAW_BASE_VIETNAMESE_DICTIONARY)
DOT_METHOD_DICTIONARY: dict[str, str] = dict(RAW_DOT_METHOD_DICTIONARY)
STDLIB_MODULE_TARGETS: set[str] = set(_METADATA_SETS.get("STDLIB_MODULE_TARGETS", []))
INFIX_OPERATOR_TARGETS: set[str] = set(_METADATA_SETS.get("INFIX_OPERATOR_TARGETS", []))
BLOCK_HEADER_TARGETS_BEFORE_COLON: set[str] = set(
    _METADATA_SETS.get("BLOCK_HEADER_TARGETS_BEFORE_COLON", [])
)
SAFE_UNACCENTED_SINGLE_WORDS: set[str] = set(
    _METADATA_SETS.get("SAFE_UNACCENTED_SINGLE_WORDS", [])
)
PROTECTED_SINGLE_IDENTIFIERS: set[str] = set(
    _METADATA_SETS.get("PROTECTED_SINGLE_IDENTIFIERS", [])
)

expand_standard_vietnamese_grammar(BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY)
DENSE_VARIANT_COUNTS: tuple[int, int] = expand_dense_vietnamese_variants(
    BASE_VIETNAMESE_DICTIONARY,
    DOT_METHOD_DICTIONARY,
    BASE_PHRASE_FLAGS,
    DOT_PHRASE_FLAGS,
)


SUPPORTED_LANGUAGES: tuple[str, ...] = ("vi", "en")


@dataclass(frozen=True)
class LanguagePack:
    """Gói ngôn ngữ chuẩn hóa cho bộ dịch đa ngữ Kyn (`vi`, `en`)."""

    code: str
    name: str
    base_dict: dict[str, str]
    dot_dict: dict[str, str]
    reverse_base: dict[str, str] = field(default_factory=dict)
    reverse_dot: dict[str, str] = field(default_factory=dict)


@functools.lru_cache(maxsize=8)
def get_language_pack(lang: str = "vi") -> LanguagePack:
    """Trả về LanguagePack cho mã ngôn ngữ (`vi` hoặc `en`)."""
    code = (lang or "vi").strip().lower()
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Ngôn ngữ không được hỗ trợ: {lang!r}. Hỗ trợ: {', '.join(SUPPORTED_LANGUAGES)}")
    if code == "vi":
        rev_base: dict[str, str] = {}
        for k, v in RAW_BASE_VIETNAMESE_DICTIONARY.items():
            rev_base.setdefault(v, k)
        rev_dot: dict[str, str] = {}
        for k, v in RAW_DOT_METHOD_DICTIONARY.items():
            rev_dot.setdefault(v, k)
        return LanguagePack(
            code="vi",
            name="Tiếng Việt (Kyn)",
            base_dict=BASE_VIETNAMESE_DICTIONARY,
            dot_dict=DOT_METHOD_DICTIONARY,
            reverse_base=rev_base,
            reverse_dot=rev_dot,
        )
    en_path = _DEFAULT_LEXICON_DIR / "en.json"
    en_meta: dict[str, Any] = {}
    if en_path.is_file():
        en_meta = json.loads(_read_resource_bytes(en_path).decode("utf-8"))
    identity_base = {kw: kw for kw in en_meta.get("keywords", [])}
    for bi in en_meta.get("builtins", []):
        identity_base[bi] = bi
    return LanguagePack(
        code="en",
        name="English (Python)",
        base_dict=identity_base,
        dot_dict={},
        reverse_base=identity_base,
        reverse_dot={},
    )


def list_language_packs() -> tuple[str, ...]:
    """Liệt kê các mã Language Pack khả dụng."""
    return SUPPORTED_LANGUAGES
