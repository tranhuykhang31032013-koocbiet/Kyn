"""
Bộ kiểm tra tĩnh (linter) cho mã nguồn Kyn và Python (`kyn/linter.py`) — Kyn 1.0.0.

Mục tiêu: phát hiện sớm các lỗi ngớ ngẩn, mã nguy hiểm và vấn đề phong cách
TRƯỚC khi chạy chương trình, chỉ dùng thư viện chuẩn.

Các nhóm kiểm tra:
- Cú pháp Kyn/Python (E000).
- Bẫy ngữ nghĩa: `except:` trần, `== None`, tham số mặc định khả biến, `assert (x, "msg")`.
- An ninh: `eval`, `exec`, `os.system`, `subprocess(... shell=True)`, `pickle.loads`.
- Chất lượng: import thừa, che khuất builtin, độ phức tạp cao, hàm quá dài.
- Phong cách: dòng quá dài, khoảng trắng cuối dòng, tab, TODO/FIXME.

API chính:
    from kyn.linter import KynLinter, lint_source, lint_file
    chẩn_đoán = lint_source("in_ra(1)\\n")
"""

from __future__ import annotations

import ast
import builtins
import pathlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

LỖI = "error"
CẢNH_BÁO = "warning"
GỢI_Ý = "info"

_NHÃN_MỨC_ĐỘ = {LỖI: "LỖI", CẢNH_BÁO: "CẢNH BÁO", GỢI_Ý: "GỢI Ý"}

# Tên builtin thường bị che khuất gây lỗi khó tìm.
_BUILTIN_NAMES: set[str] = set(dir(builtins))

# Hàm nguy hiểm: gọi trực tiếp hoặc qua thuộc tính.
_HÀM_NGUY_HIỂM = {
    "eval": "eval() thực thi mã tùy ý; hãy dùng ast.literal_eval cho dữ liệu tin cậy.",
    "exec": "exec() thực thi mã tùy ý; tránh dùng với dữ liệu từ bên ngoài.",
    "compile": "compile() có thể sinh mã độc; chỉ dùng với nguồn tin cậy.",
    "os.system": "os.system() chạy lệnh shell; hãy dùng subprocess với danh sách đối số.",
    "os.popen": "os.popen() chạy lệnh shell; hãy dùng subprocess với danh sách đối số.",
    "pickle.loads": "pickle.loads() có thể thực thi mã khi nạp dữ liệu không tin cậy.",
    "pickle.load": "pickle.load() có thể thực thi mã khi nạp dữ liệu không tin cậy.",
    "yaml.load": "yaml.load() không SafeLoader có thể thực thi mã tùy ý; hãy dùng yaml.safe_load.",
    "marshal.loads": "marshal.loads() thực thi mã tùy ý khi nạp dữ liệu không tin cậy.",
    "hashlib.md5": "hashlib.md5() không an toàn cho bảo mật; hãy dùng sha256/sha512 (md5 chỉ cho tương thích).",
    "hashlib.sha1": "hashlib.sha1() không còn được khuyến nghị; hãy dùng sha256 trở lên cho bảo mật.",
}

_NÚT_TĂNG_ĐỘ_PHỨC_TẠP = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.ExceptHandler,
    ast.BoolOp,
    ast.IfExp,
    ast.Match,
)


@dataclass(frozen=True)
class ChẩnĐoán:
    """Một phát hiện của linter."""

    mã: str
    mức_độ: str
    dòng: int
    cột: int
    thông_điệp: str
    gợi_ý: str = ""
    tệp: str = "<nguồn>"

    @property
    def nhãn(self) -> str:
        return _NHÃN_MỨC_ĐỘ.get(self.mức_độ, self.mức_độ.upper())

    def __str__(self) -> str:
        vị_trí = f"{self.tệp}:{self.dòng}:{self.cột}"
        gợi_ý = f" — {self.gợi_ý}" if self.gợi_ý else ""
        return f"{vị_trí}: [{self.nhãn} {self.mã}] {self.thông_điệp}{gợi_ý}"


@dataclass(frozen=True)
class KếtQuảLint:
    """Tổng hợp kết quả lint một tệp."""

    tệp: str
    chẩn_đoán: tuple[ChẩnĐoán, ...]

    @property
    def số_lỗi(self) -> int:
        return sum(1 for c in self.chẩn_đoán if c.mức_độ == LỖI)

    @property
    def số_cảnh_báo(self) -> int:
        return sum(1 for c in self.chẩn_đoán if c.mức_độ == CẢNH_BÁO)

    @property
    def số_gợi_ý(self) -> int:
        return sum(1 for c in self.chẩn_đoán if c.mức_độ == GỢI_Ý)

    @property
    def đạt(self) -> bool:
        return self.số_lỗi == 0


def _vị_trí(node: ast.AST) -> tuple[int, int]:
    return int(getattr(node, "lineno", 1) or 1), int(getattr(node, "col_offset", 0) or 0) + 1


def _là_hằng(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant)


def _là_khả_biến_mặc_định(node: ast.AST) -> bool:
    """Đoán tham số mặc định khả biến: list/dict/set literal hoặc lời gọi list()/dict()/set()."""
    if isinstance(node, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return node.func.id in {"list", "dict", "set", "bytearray"}
    return False


def _tên_gọi(node: ast.AST) -> str | None:
    """Chuỗi tên đầy đủ của một lời gọi: `os.system`, `eval`, `subprocess.run`."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        gốc = _tên_gọi(node.value)
        return f"{gốc}.{node.attr}" if gốc else node.attr
    return None


def _có_shell_true(call: ast.Call) -> bool:
    return any(
        kw.arg == "shell" and isinstance(kw.value, ast.Constant) and bool(kw.value.value)
        for kw in call.keywords
    )


class _ThuThậpImport(ast.NodeVisitor):
    """Thu thập import và số lần tên được dùng (để phát hiện import thừa)."""

    def __init__(self) -> None:
        self.imports: list[tuple[str, int, int, int]] = []  # (tên cục bộ, dòng, cột, độ dài tên gốc)
        self.đã_dùng: set[str] = set()
        self.có_all = False

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[0]
            self.imports.append((local, node.lineno, node.col_offset + 1, len(alias.name)))
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module == "__future__":
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            self.imports.append((local, node.lineno, node.col_offset + 1, len(alias.name)))
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "__all__":
                self.có_all = True
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.đã_dùng.add(node.id)


class _ĐếmĐộPhứcTạp(ast.NodeVisitor):
    """Đếm độ phức tạp McCabe gần đúng cho từng hàm, không đi vào hàm lồng."""

    def __init__(self) -> None:
        self.điểm = 1
        self._độ_sâu_hàm = 0

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if self._độ_sâu_hàm:
            return
        self._độ_sâu_hàm += 1
        for child in node.body:
            self.visit(child)
        self._độ_sâu_hàm -= 1

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def generic_visit(self, node: ast.AST) -> None:
        if self._độ_sâu_hàm and isinstance(node, _NÚT_TĂNG_ĐỘ_PHỨC_TẠP):
            self.điểm += 1
        super().generic_visit(node)


_NOQA_RE = re.compile(r"#\s*(?:kyn:\s*)?noqa(?:\s*[:=]?\s*([A-Z]\d{3}(?:[,\s]+[A-Z]\d{3})*))?", re.IGNORECASE)


def _bị_noqa(lines: Sequence[str], chẩn_đoán: ChẩnĐoán) -> bool:
    """Kiểm tra dòng nguồn có chỉ thị `# noqa` / `# kyn: noqa [MÃ]` hay không."""
    if chẩn_đoán.dòng < 1 or chẩn_đoán.dòng > len(lines):
        return False
    khớp = _NOQA_RE.search(lines[chẩn_đoán.dòng - 1])
    if not khớp:
        return False
    mã_được_bỏ = khớp.group(1)
    if not mã_được_bỏ:
        return True
    return chẩn_đoán.mã.upper() in {m.strip().upper() for m in re.split(r"[,\s]+", mã_được_bỏ)}


class KynLinter:
    """Bộ kiểm tra tĩnh cấu hình được cho Kyn/Python."""

    def __init__(
        self,
        độ_dài_dòng_tối_đa: int = 120,
        độ_phức_tạp_tối_đa: int = 12,
        độ_dài_hàm_tối_đa: int = 80,
        kiểm_tra_import_thừa: bool = True,
        kiểm_tra_che_khuất_builtin: bool = True,
    ) -> None:
        self.độ_dài_dòng_tối_đa = int(độ_dài_dòng_tối_đa)
        self.độ_phức_tạp_tối_đa = int(độ_phức_tạp_tối_đa)
        self.độ_dài_hàm_tối_đa = int(độ_dài_hàm_tối_đa)
        self.kiểm_tra_import_thừa = bool(kiểm_tra_import_thừa)
        self.kiểm_tra_che_khuất_builtin = bool(kiểm_tra_che_khuất_builtin)

    # ── API công khai ───────────────────────────────────────────────────

    def lint_source(
        self,
        source: str,
        filename: str = "<nguồn>",
        *,
        nguồn_python: bool = False,
    ) -> list[ChẩnĐoán]:
        """Lint một chuỗi mã nguồn; trả về danh sách chẩn đoán đã sắp xếp."""
        chẩn_đoán: list[ChẩnĐoán] = []

        # 1. Kiểm tra cú pháp / biên dịch Kyn.
        mã_python = source
        if not nguồn_python:
            from .cli import check_kyn_source

            ok, mã_python, _source_map, warnings, lỗi = check_kyn_source(
                source, filename=filename
            )
            if not ok or not mã_python:
                chẩn_đoán.append(
                    ChẩnĐoán(
                        "E000", LỖI, 1, 1,
                        f"Không thể biên dịch mã nguồn: {lỗi or mã_python}",
                        "Kiểm tra lại cú pháp Kyn hoặc dùng `kyn --show-python` để xem mã Python.",
                        filename,
                    )
                )
                return chẩn_đoán
            for cảnh_báo in warnings or ():
                văn_bản = str(cảnh_báo)
                khớp = re.search(r"Dòng\s+(\d+)", văn_bản)
                dòng_cảnh_báo = int(khớp.group(1)) if khớp else 1
                chẩn_đoán.append(
                    ChẩnĐoán(
                        "W000", CẢNH_BÁO, dòng_cảnh_báo, 1, văn_bản,
                        "Cảnh báo từ AST Shield của Kyn.", filename,
                    )
                )

        try:
            tree = ast.parse(mã_python, filename=filename)
        except SyntaxError as exc:
            chẩn_đoán.append(
                ChẩnĐoán(
                    "E000", LỖI, int(exc.lineno or 1), int(exc.offset or 1),
                    f"Lỗi cú pháp Python sau khi dịch: {exc.msg}",
                    "Đây là lỗi nội bộ của bộ dịch hoặc cú pháp Kyn chưa được hỗ trợ.",
                    filename,
                )
            )
            return chẩn_đoán

        chẩn_đoán.extend(self._kiểm_tra_ast(tree, filename))
        chẩn_đoán.extend(self._kiểm_tra_văn_bản(source, filename))
        lines = source.splitlines()
        chẩn_đoán = [c for c in chẩn_đoán if not _bị_noqa(lines, c)]
        chẩn_đoán.sort(key=lambda c: (c.dòng, c.cột, c.mã))
        return chẩn_đoán

    def lint_file(self, path: pathlib.Path | str) -> KếtQuảLint:
        """Lint một tệp `.kyn` hoặc `.py`."""
        p = pathlib.Path(path)
        source = p.read_text(encoding="utf-8")
        chẩn_đoán = self.lint_source(
            source,
            filename=str(p),
            nguồn_python=(p.suffix.lower() == ".py"),
        )
        return KếtQuảLint(str(p), tuple(chẩn_đoán))

    # ── Kiểm tra AST ────────────────────────────────────────────────────

    def _kiểm_tra_ast(self, tree: ast.AST, filename: str) -> list[ChẩnĐoán]:
        kết_quả: list[ChẩnĐoán] = []
        imports = _ThuThậpImport()
        imports.visit(tree)

        # Lưu vị trí gán ĐẦU TIÊN của mỗi tên để W005 báo đúng dòng/cột
        # và để chỉ thị noqa W005 trên chính dòng gán có thể tắt cảnh báo.
        tên_đã_gán: dict[str, tuple[int, int]] = {}
        for node in ast.walk(tree):
            dòng, cột = _vị_trí(node)
            kết_quả.extend(self._kiểm_tra_nút(node, dòng, cột, filename))
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                tên_đã_gán.setdefault(node.id, (dòng, cột))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                tên_đã_gán.setdefault(node.name, (dòng, cột))
            elif isinstance(node, ast.arg):
                tên_đã_gán.setdefault(node.arg, (dòng, cột))

        if self.kiểm_tra_import_thừa and not imports.có_all:
            kết_quả.extend(self._kiểm_tra_import_thừa(imports, filename))
        if self.kiểm_tra_che_khuất_builtin:
            kết_quả.extend(self._kiểm_tra_che_khuất_builtin(tên_đã_gán, filename))
        kết_quả.extend(self._kiểm_tra_hàm(tree, filename))
        return kết_quả

    def _kiểm_tra_nút(
        self, node: ast.AST, dòng: int, cột: int, filename: str
    ) -> list[ChẩnĐoán]:
        ra: list[ChẩnĐoán] = []
        ra.extend(self._kt_except(node, dòng, cột, filename))
        ra.extend(self._kt_compare(node, dòng, cột, filename))
        ra.extend(self._kt_assert(node, dòng, cột, filename))
        ra.extend(self._kt_import_sao(node, dòng, cột, filename))
        ra.extend(self._kt_call(node, dòng, cột, filename))
        ra.extend(self._kt_raise(node, dòng, cột, filename))
        ra.extend(self._kt_default(node, dòng, cột, filename))
        return ra

    def _kt_except(self, node: ast.AST, dòng: int, cột: int, filename: str) -> list[ChẩnĐoán]:
        if not isinstance(node, ast.ExceptHandler):
            return []
        if node.type is None:
            return [ChẩnĐoán(
                "E001", LỖI, dòng, cột,
                "Bắt ngoại lệ trần `except:` sẽ nuốt cả KeyboardInterrupt/SystemExit.",
                "Bắt cụ thể `except ValueError:` hoặc tối thiểu `except Exception:`.",
                filename,
            )]
        if isinstance(node.type, ast.Name) and node.type.id == "BaseException":
            return [ChẩnĐoán(
                "E002", LỖI, dòng, cột,
                "Bắt `BaseException` sẽ chặn cả tín hiệu thoát chương trình.",
                "Chỉ bắt `Exception` hoặc ngoại lệ cụ thể.",
                filename,
            )]
        if (
            isinstance(node.type, ast.Name)
            and node.type.id == "Exception"
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Pass)
        ):
            return [ChẩnĐoán(
                "W001", CẢNH_BÁO, dòng, cột,
                "Khối `except Exception: pass` nuốt lỗi âm thầm.",
                "Ghi log, xử lý cụ thể hoặc để lỗi lan truyền.",
                filename,
            )]
        return []

    def _kt_compare(self, node: ast.AST, dòng: int, cột: int, filename: str) -> list[ChẩnĐoán]:
        if not isinstance(node, ast.Compare):
            return []
        for op, comparator in zip(node.ops, node.comparators):
            if isinstance(op, (ast.Eq, ast.NotEq)) and _là_hằng(comparator):
                if comparator.value is None or isinstance(comparator.value, bool):
                    return [ChẩnĐoán(
                        "E003", LỖI, dòng, cột,
                        f"So sánh `==`/`!=` với hằng {comparator.value!r} là bẫy Python.",
                        "Dùng `is` / `is not` cho None/True/False.",
                        filename,
                    )]
        return []

    def _kt_assert(self, node: ast.AST, dòng: int, cột: int, filename: str) -> list[ChẩnĐoán]:
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Tuple):
            return [ChẩnĐoán(
                "E004", LỖI, dòng, cột,
                "`assert (điều_kiện, \"thông_báo\")` tạo tuple luôn đúng, không bao giờ báo lỗi.",
                "Viết `assert điều_kiện, \"thông_báo\"` (không có ngoặc bao ngoài).",
                filename,
            )]
        return []

    def _kt_import_sao(self, node: ast.AST, dòng: int, cột: int, filename: str) -> list[ChẩnĐoán]:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return [ChẩnĐoán(
                "W002", CẢNH_BÁO, dòng, cột,
                "`from ... import *` gây ô nhiễm không gian tên.",
                "Nhập tường minh từng tên cần dùng.",
                filename,
            )]
        return []

    def _kt_call(self, node: ast.AST, dòng: int, cột: int, filename: str) -> list[ChẩnĐoán]:
        if not isinstance(node, ast.Call):
            return []
        ra: list[ChẩnĐoán] = []
        tên = _tên_gọi(node.func)
        if tên in _HÀM_NGUY_HIỂM:
            ra.append(ChẩnĐoán(
                "S001", CẢNH_BÁO, dòng, cột,
                f"Gọi hàm nguy hiểm `{tên}()`.",
                _HÀM_NGUY_HIỂM[tên],
                filename,
            ))
        if tên and tên.startswith("subprocess.") and _có_shell_true(node):
            ra.append(ChẩnĐoán(
                "S002", LỖI, dòng, cột,
                f"`{tên}(..., shell=True)` có nguy cơ command injection.",
                "Truyền danh sách đối số và để `shell=False`.",
                filename,
            ))
        # S003: yaml.load without SafeLoader
        if tên in ("yaml.load", "yaml.unsafe_load"):
            has_safe = any(kw.arg == "Loader" for kw in node.keywords)
            if not has_safe:
                ra.append(ChẩnĐoán("S003", LỖI, dòng, cột, f"`{tên}()` không có `Loader=SafeLoader` — nguy cơ thực thi mã tùy ý.", "Dùng `yaml.safe_load()` hoặc `Loader=yaml.SafeLoader`.", filename))
        # S004: requests/urllib without timeout (chỉ hàm thực hiện HTTP, không phải constructor Request)
        if tên and (tên == "urlopen" or tên.endswith(".urlopen") or tên.startswith("requests.")):
            has_timeout = any(kw.arg == "timeout" for kw in node.keywords)
            # urlopen(url, data, timeout, ...) - timeout is 3rd positional (index 2)
            has_positional_timeout = (tên == "urlopen" or tên.endswith(".urlopen")) and len(node.args) >= 3
            if not has_timeout and not has_positional_timeout:
                ra.append(ChẩnĐoán("S004", CẢNH_BÁO, dòng, cột, f"Gọi `{tên}()` không có `timeout` — có thể treo vô thời hạn.", "Truyền `timeout=10`.", filename))
        # S005: random for secrets (heuristic: token/password/secret/key near random)
        if tên and tên.startswith("random.") and tên.split(".")[-1] in ("randint", "random", "choice", "choices", "uuid4", "sample"):
            # Only flag when file also mentions token/secret/password? flag as info hint
            ra.append(ChẩnĐoán("S005", GỢI_Ý, dòng, cột, f"`{tên}()` dùng `random` (PRNG) — không an toàn cho token/mật khẩu.", "Dùng `secrets` (CSPRNG) cho bảo mật.", filename))
        # S006: sqlite execute with f-string / % formatting (SQL injection heuristic)
        if tên and ".execute" in tên and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, (ast.JoinedStr, ast.BinOp)):
                ra.append(ChẩnĐoán("S006", LỖI, dòng, cột, "Truy vấn SQL dùng f-string/`%` — nguy cơ SQL injection.", "Dùng tham số đánh dấu `?` (parameterized).", filename))
        # W011: open() without encoding (text mode) — tách khỏi W006 (độ dài hàm)
        if tên == "open" or (tên and tên == "io.open"):
            has_enc = any(kw.arg == "encoding" for kw in node.keywords)
            # mode positional? open(path, mode, ...) - if mode contains 'b' then binary, skip
            mode_is_binary = len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str) and "b" in node.args[1].value
            if not has_enc and not mode_is_binary:
                ra.append(ChẩnĐoán("W011", CẢNH_BÁO, dòng, cột, "`open()` không có `encoding=` — có thể lỗi font tiếng Việt trên Windows.", "Truyền `encoding='utf-8'`.", filename))
        return ra

    def _kt_raise(self, node: ast.AST, dòng: int, cột: int, filename: str) -> list[ChẩnĐoán]:
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            tên = _tên_gọi(node.exc.func)
            if tên in {"Exception", "BaseException"}:
                return [ChẩnĐoán(
                    "W003", CẢNH_BÁO, dòng, cột,
                    f"Ném ngoại lệ quá chung `{tên}`.",
                    "Dùng ngoại lệ cụ thể để người gọi xử lý chính xác.",
                    filename,
                )]
        return []

    def _kt_default(self, node: ast.AST, dòng: int, cột: int, filename: str) -> list[ChẩnĐoán]:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return []
        for default in list(node.args.defaults) + [
            d for d in node.args.kw_defaults if d is not None
        ]:
            if _là_khả_biến_mặc_định(default):
                return [ChẩnĐoán(
                    "E005", LỖI, dòng, cột,
                    f"Tham số mặc định khả biến trong hàm `{node.name}` dùng chung giữa các lần gọi.",
                    "Dùng `None` rồi khởi tạo bên trong hàm.",
                    filename,
                )]
        return []

    def _kiểm_tra_import_thừa(
        self, imports: _ThuThậpImport, filename: str
    ) -> list[ChẩnĐoán]:
        ra: list[ChẩnĐoán] = []
        for local, dòng, cột, _độ_dài in imports.imports:
            if local not in imports.đã_dùng:
                ra.append(ChẩnĐoán(
                    "W004", CẢNH_BÁO, dòng, cột,
                    f"Import `{local}` không được sử dụng.",
                    "Xóa import thừa hoặc dùng nó trong mã.",
                    filename,
                ))
        return ra

    def _kiểm_tra_che_khuất_builtin(
        self, tên_đã_gán: dict[str, tuple[int, int]], filename: str
    ) -> list[ChẩnĐoán]:
        ra: list[ChẩnĐoán] = []
        for tên in sorted(set(tên_đã_gán) & _BUILTIN_NAMES):
            dòng, cột = tên_đã_gán[tên]
            ra.append(ChẩnĐoán(
                "W005", CẢNH_BÁO, dòng, cột,
                f"Tên `{tên}` che khuất builtin của Python.",
                "Đổi tên biến/hàm để tránh lỗi khó tái hiện.",
                filename,
            ))
        return ra

    def _kiểm_tra_hàm(self, tree: ast.AST, filename: str) -> list[ChẩnĐoán]:
        ra: list[ChẩnĐoán] = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            dòng, cột = _vị_trí(node)
            độ_dài = int(getattr(node, "end_lineno", dòng) or dòng) - dòng + 1
            if độ_dài > self.độ_dài_hàm_tối_đa:
                ra.append(ChẩnĐoán(
                    "W006", CẢNH_BÁO, dòng, cột,
                    f"Hàm `{node.name}` dài {độ_dài} dòng (ngưỡng {self.độ_dài_hàm_tối_đa}).",
                    "Tách thành các hàm nhỏ hơn để dễ kiểm thử.",
                    filename,
                ))
            bộ_đếm = _ĐếmĐộPhứcTạp()
            bộ_đếm.visit(node)
            if bộ_đếm.điểm > self.độ_phức_tạp_tối_đa:
                ra.append(ChẩnĐoán(
                    "W007", CẢNH_BÁO, dòng, cột,
                    f"Hàm `{node.name}` có độ phức tạp {bộ_đếm.điểm} (ngưỡng {self.độ_phức_tạp_tối_đa}).",
                    "Tách nhánh hoặc dùng bảng ánh xạ để giảm độ phức tạp.",
                    filename,
                ))
        return ra

    # ── Kiểm tra văn bản gốc ────────────────────────────────────────────

    def _kiểm_tra_văn_bản(self, source: str, filename: str) -> list[ChẩnĐoán]:
        ra: list[ChẩnĐoán] = []
        for số, dòng in enumerate(source.splitlines(), start=1):
            if len(dòng) > self.độ_dài_dòng_tối_đa:
                ra.append(ChẩnĐoán(
                    "W008", CẢNH_BÁO, số, self.độ_dài_dòng_tối_đa + 1,
                    f"Dòng dài {len(dòng)} ký tự (ngưỡng {self.độ_dài_dòng_tối_đa}).",
                    "Ngắt dòng để dễ đọc và dễ so sánh diff.",
                    filename,
                ))
            if dòng != dòng.rstrip():
                ra.append(ChẩnĐoán(
                    "W009", GỢI_Ý, số, max(1, len(dòng.rstrip()) + 1),
                    "Có khoảng trắng thừa ở cuối dòng.",
                    "Xóa khoảng trắng cuối dòng.",
                    filename,
                ))
            if dòng.startswith("\t") or re.match(r"^[ ]*\t", dòng):
                ra.append(ChẩnĐoán(
                    "W010", CẢNH_BÁO, số, 1,
                    "Dùng ký tự tab để thụt lề.",
                    "Dùng 4 dấu cách để thống nhất phong cách.",
                    filename,
                ))
            vị_trí_thẻ = dòng.find("#")
            phần_bình_luận = dòng[vị_trí_thẻ:] if vị_trí_thẻ >= 0 else ""
            for từ_khóa in ("TODO", "FIXME", "XXX"):
                if từ_khóa in phần_bình_luận:
                    ra.append(ChẩnĐoán(
                        "I001", GỢI_Ý, số, vị_trí_thẻ + phần_bình_luận.index(từ_khóa) + 1,
                        f"Còn đánh dấu `{từ_khóa}` chưa hoàn thiện.",
                        "Giải quyết hoặc chuyển thành issue có mã theo dõi.",
                        filename,
                    ))
                    break
        return ra


def lint_source(
    source: str,
    filename: str = "<nguồn>",
    *,
    nguồn_python: bool = False,
    linter: KynLinter | None = None,
) -> list[ChẩnĐoán]:
    """Hàm tiện ích lint một chuỗi mã nguồn."""
    return (linter or KynLinter()).lint_source(
        source, filename=filename, nguồn_python=nguồn_python
    )


def fix_source(source: str) -> str:
    """Tự sửa các lỗi lint an toàn: whitespace (W009/W010) + `== None/True/False` (E003).

    Dùng `tokenize` để chỉ thay `==`/`!=` khi kềm theo hằng singleton,
    không đụng vào chuỗi/comment. Idempotent.
    """
    import io
    import tokenize as _tok

    # 1) Whitespace: trim trailing + tabs -> 4 spaces (leading only is safe for style check)
    lines = source.split(chr(10))
    fixed_lines = [line.rstrip().replace("	", "    ") if line.lstrip() != line else line.rstrip() for line in lines]
    # The above is conservative: only expand tabs in leading indentation to avoid breaking string content
    # Re-do precisely: expand leading tabs only
    fixed_lines = []
    for line in source.split(chr(10)):
        stripped_leading = line.lstrip(" 	")
        leading = line[: len(line) - len(stripped_leading)]
        fixed_lines.append(leading.replace("	", "    ") + stripped_leading.rstrip())
    text = chr(10).join(fixed_lines)
    # 2) == None/True/False -> is; != -> is not (Python syntax via tokenize on transpiled? Apply to given source as-is;
    # For .kyn, `== Không` also matches pattern with NAME='Không' - treat as singleton too.
    try:
        toks = list(_tok.generate_tokens(io.StringIO(text).readline))
    except Exception:
        return text
    out = list(toks)
    # Map (row, col) token index for quick adjacency: operate on significant tokens (skip ENCODING/COMMENT/NL/NEWLINE/INDENT/DEDENT)
    sig = [i for i, tk in enumerate(out) if tk.type not in (_tok.ENCODING, _tok.COMMENT, _tok.NL, _tok.NEWLINE, _tok.INDENT, _tok.DEDENT)]
    SINGLETONS = {"None", "True", "False", "Không", "Đúng", "Sai"}
    for pos, ti in enumerate(sig):
        tk = out[ti]
        if tk.type != _tok.OP or tk.string not in ("==", "!="):
            continue
        # Check neighbours in sig order
        prev_tk = out[sig[pos - 1]] if pos > 0 else None
        next_tk = out[sig[pos + 1]] if pos + 1 < len(sig) else None
        # Case `x == None` where None follows == : replace `==` with `is`
        if next_tk is not None and next_tk.type == _tok.NAME and next_tk.string in SINGLETONS:
            out[ti] = tk._replace(string="is" if tk.string == "==" else "is not")
        elif prev_tk is not None and prev_tk.type == _tok.NAME and prev_tk.string in SINGLETONS:
            # `None == x` -> `None is x`
            out[ti] = tk._replace(string="is" if tk.string == "==" else "is not")
    try:
        return _tok.untokenize(out)
    except Exception:
        return text


def lint_file(path: pathlib.Path | str, linter: KynLinter | None = None) -> KếtQuảLint:
    """Hàm tiện ích lint một tệp."""
    return (linter or KynLinter()).lint_file(path)


__all__ = [
    "CẢNH_BÁO",
    "GỢI_Ý",
    "LỖI",
    "ChẩnĐoán",
    "KếtQuảLint",
    "KynLinter",
    "fix_source",
    "lint_file",
    "lint_source",
]
