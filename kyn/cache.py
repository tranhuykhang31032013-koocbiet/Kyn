"""
Hệ thống lưu bộ nhớ đệm Bytecode & Transpile Caching cho Kyn (`kyn/cache.py`) — Kyn 1.0.0.

Cơ chế hoạt động (phiên bản cache 3 — xác thực HMAC):
- Khóa băm tổ hợp (`compute_composite_cache_hash`) kết hợp:
  * nội dung mã nguồn `.kyn`,
  * `KynTranspiler.VERSION`, phiên bản Python và `sys.implementation.cache_tag`,
  * dấu vân tay từ điển / quy tắc ngữ cảnh / lá chắn AST,
  * trạng thái cờ biên dịch `optimize` và `fix_python`.
  Nhờ vậy bật/tắt `--opt` hoặc `--no-python-fixes` KHÔNG BAO GIỜ nạp nhầm bytecode cũ.
- Tệp cache dạng `magic + HMAC-SHA256 + payload` (payload là `marshal` bộ ba
  `(MAGIC, code_object, warnings_list)`). Khóa HMAC 32 byte/người dùng nằm NGOÀI
  thư mục dự án; đọc cache kiểm `hmac.compare_digest` TRƯỚC bất kỳ `marshal.loads`
  nào nên tệp `.pyc` giả trong repo độc hại không bao giờ được thực thi.
- Ghi tệp nguyên tử bằng `tempfile.mkstemp` + `os.replace`, không bao giờ để lại
  tệp `.pyc` dở dang khi tiến trình bị ngắt giữa chừng.
"""

import hashlib
import hmac
import marshal
import os
import pathlib
import sys
import tempfile
import types
from collections.abc import Sequence
from typing import Any

CACHE_FORMAT_VERSION = 3
CACHE_MAGIC = "KYN_CACHE_V3"
_CACHE_FILE_HEADER = b"KYNC\x03"
_HMAC_BYTES = 32
_KEY_BYTES = 32
_V2_MAGIC = b"KYN_CACHE_V2"
_STRICT_VALUES = {"1", "true", "yes", "on", "có"}


def _looks_like_v2(raw: bytes) -> bool:
    """Nhận diện tệp cache V2 mà KHÔNG cần `marshal.loads` dữ liệu chưa xác thực.

    Tệp V2 là `marshal` của bộ 4 phần tử, phần tử đầu là chuỗi `"KYN_CACHE_V2"`.
    Kiểm tra byte đầu (tuple marker) + substring magic trong 64 byte đầu. Tệp độc
    giả danh V2 sẽ được bỏ qua êm (không thực thi), không gây hại.
    """
    if not raw:
        return False
    return raw[0] in (0x28, 0x29, 0xA8, 0xA9) and _V2_MAGIC in raw[:64]


def _default_key_dir() -> pathlib.Path:
    """Thư mục chứa khóa HMAC, NGOÀI thư mục dự án.

    Windows `%LOCALAPPDATA%\\kyn`, macOS `~/Library/Caches/kyn`, Linux
    `$XDG_CACHE_HOME/kyn` hoặc `~/.cache/kyn`. `KYN_CACHE_KEY_DIR` cho phép
    ghi đè (dùng cho kiểm thử).
    """
    override = os.environ.get("KYN_CACHE_KEY_DIR", "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "").strip()
        if local:
            return pathlib.Path(local) / "kyn"
        return pathlib.Path.home() / "AppData" / "Local" / "kyn"
    if sys.platform == "darwin":
        return pathlib.Path.home() / "Library" / "Caches" / "kyn"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return pathlib.Path(xdg) / "kyn"
    return pathlib.Path.home() / ".cache" / "kyn"


def _read_valid_key(key_file: pathlib.Path) -> tuple[bytes | None, bool]:
    """Đọc khóa từ tệp; thử đọc lại vài lần (chống đọc lỗi thoáng qua).

    Trả về `(key, exists)`. Khóa là 32 byte ĐẦU của nội dung; tệp dài hơn
    32 byte vẫn được chấp nhận (một số môi trường chèn byte thừa sau dữ liệu —
    không làm yếu HMAC vì kẻ tấn công không đoán được khóa của người dùng).
    """
    try:
        if not key_file.is_file():
            return None, False
    except OSError:
        return None, True
    raw_data = b""
    for _ in range(3):
        try:
            raw_data = key_file.read_bytes()
            if len(raw_data) >= _KEY_BYTES:
                return raw_data[:_KEY_BYTES], True
        except FileNotFoundError:
            return None, False
        except OSError:
            continue
    return (raw_data[:_KEY_BYTES], True) if len(raw_data) >= _KEY_BYTES else (None, True)


def _load_or_create_key(key_dir: pathlib.Path) -> tuple[bytes | None, str | None]:
    """Nạp khóa HMAC 32 byte, tạo nguyên tử (`O_EXCL`) nếu chưa có.

    Trả về `(key, None)` hoặc `(None, thông báo lỗi)`. Tệp khóa có sẵn nhưng
    sai định dạng (không đọc được đúng 32 byte) được xóa để tạo lại: khóa hỏng
    không khôi phục được nên giữ lại chỉ làm tắt cache vĩnh viễn.
    """
    key_dir_path = pathlib.Path(key_dir)
    if key_dir_path.is_symlink():
        return None, f"Thư mục khóa cache '{key_dir_path}' là symlink — từ chối để đảm bảo an toàn."
    key_file = key_dir_path / "cache.key"
    try:
        key_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(key_file.parent, 0o700)
        except OSError:
            pass
    except OSError as exc:
        return None, f"Không tạo được thư mục khóa cache '{key_file.parent}': {exc}"
    key, exists = _read_valid_key(key_file)
    if key is not None:
        return key, None
    if exists:
        return None, f"Khóa cache tại '{key_file}' không hợp lệ (không đọc được đúng {_KEY_BYTES} byte)"
    key = os.urandom(_KEY_BYTES)
    # Ghi ra tên tạm duy nhất, đọc mở mới kiểm chứng, rồi replace sang cache.key
    # và kiểm chứng lại. Dùng `open("xb")` (binary + exclusive-create) chứ KHÔNG
    # dùng `os.open`+`os.write`: trên Windows, os.open thiếu O_BINARY sẽ bị lớp C
    # runtime chèn CR trước mọi byte LF, làm hỏng nội dung nhị phân.
    cuối_msg: str | None = None
    import time

    for vòng in range(12):
        if vòng:
            time.sleep(min(0.02 * vòng, 0.3))
        tmp_file = key_file.parent / f"cache.key.tmp.{os.urandom(8).hex()}"
        try:
            def _opener_600(path: str, flags: int) -> int:
                return os.open(
                    path,
                    flags | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                    0o600,
                )

            with open(tmp_file, "wb", opener=_opener_600) as fh:
                fh.write(key)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        except FileExistsError:
            continue
        except OSError as exc:
            return None, f"Không tạo được khóa cache tại '{tmp_file}': {exc}"
        try:
            raw_tmp = tmp_file.read_bytes()
            sạch = len(raw_tmp) >= len(key) and raw_tmp[: len(key)] == key
        except OSError:
            sạch = False
        if not sạch:
            cuối_msg = f"Khóa cache tạo ra bị ghi bẩn tại '{key_file}' (thử lại)"
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        try:
            os.replace(tmp_file, key_file)
        except OSError as exc:
            cuối_msg = f"Không đặt được khóa cache tại '{key_file}': {exc}"
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        try:
            raw = key_file.read_bytes()
        except OSError:
            raw = b""
        if len(raw) >= len(key) and raw[: len(key)] == key:
            try:
                os.chmod(key_file, 0o600)
            except OSError:
                pass  # Best-effort (Windows dùng ACL)
            return key, None
        # Tiến trình khác thắng race tạo khóa: KHÔNG xóa khóa của nó, nhận
        # lấy khóa hiện có trên đĩa (tránh ping-pong xóa/ghi khóa chéo).
        existing, _ = _read_valid_key(key_file)
        if existing is not None:
            return existing, None
        cuối_msg = f"Khóa cache tạo ra bị ghi bẩn tại '{key_file}' (thử lại)"
        try:
            key_file.unlink(missing_ok=True)
        except OSError:
            pass
    return None, cuối_msg or f"Không tạo được khóa cache tại '{key_file}'"


class CacheError(RuntimeError):
    """Lỗi cache khi chạy ở chế độ strict (``KYN_CACHE_STRICT=1``)."""


class KynCacheManager:
    """Quản lý lưu và nạp mã nguồn biên dịch từ bộ nhớ đệm một cách nguyên tử."""

    CACHE_FORMAT_VERSION = CACHE_FORMAT_VERSION

    def __init__(
        self,
        cache_dir_name: str = ".kyn_cache",
        *,
        strict: bool | None = None,
        on_warning: Any = None,
    ) -> None:
        self.cache_dir_name = cache_dir_name
        if strict is None:
            strict = os.environ.get("KYN_CACHE_STRICT", "").strip().lower() in _STRICT_VALUES
        self.strict = bool(strict)
        self.on_warning = on_warning
        self.last_error: str | None = None
        self._hmac_key: bytes | None = None
        self._key_warned = False

    def _report(self, message: str, error: BaseException | None = None) -> None:
        """Ghi nhận lỗi cache; strict thì ném lỗi, best-effort thì cảnh báo."""
        self.last_error = message
        if self.strict:
            raise CacheError(message) from error
        if self.on_warning is not None:
            self.on_warning(message)
        else:
            print(f"[Kyn Cache] {message}", file=sys.stderr)

    def _key(self) -> bytes | None:
        """Nạp/tạo khóa HMAC (cache kết quả thành công). `None` → cache tắt.

        Không tạo/đọc được khóa: best-effort cảnh báo một lần, strict `CacheError`.
        Thất bại KHÔNG được cache lại (lần gọi sau thử nạp lại) để strict luôn raise.
        """
        if self._hmac_key is not None:
            return self._hmac_key
        try:
            key, error = _load_or_create_key(_default_key_dir())
        except Exception as exc:  # Hiếm; không để cache làm sập chương trình
            key, error = None, f"Không nạp được khóa cache: {exc}"
        if error is not None:
            if self.strict:
                self._report(f"{error} — tắt cache.")
                return None  # Không tới được (strict đã raise)
            if not self._key_warned:
                self._key_warned = True
                self._report(f"{error} — tắt cache (chỉ cảnh báo một lần).")
            return None
        self._hmac_key = key
        return key

    # ─────────────────────────────────────────────────────────────────────
    # Đường dẫn & khóa băm
    # ─────────────────────────────────────────────────────────────────────

    def _get_cache_dir(self, source_path: pathlib.Path) -> pathlib.Path | None:
        """Trả về (và tạo nếu cần) thư mục cache nằm cạnh tệp nguồn.

        `None` nghĩa là cache bị tắt cho lần gọi này (thư mục là symlink
        hoặc không tạo được) — không bao giờ ghi qua symlink.
        """
        parent = pathlib.Path(source_path).parent
        candidates = [parent / self.cache_dir_name, parent / (self.cache_dir_name + "_safe")]
        for cache_dir in candidates:
            try:
                if cache_dir.is_symlink():
                    self._report(
                        f"Thư mục cache '{cache_dir}' là symlink — bỏ qua để chống tấn công symlink."
                    )
                    continue
                cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self._report(
                    f"Không tạo được thư mục cache '{cache_dir}': {exc}",
                    error=exc,
                )
                continue
            if cache_dir.is_symlink():
                self._report(
                    f"Thư mục cache '{cache_dir}' là symlink sau khi tạo — bỏ qua ghi cache."
                )
                continue
            return cache_dir
        return None

    def compute_hash(
        self,
        source_code: str,
        extra_salt: str = "",
        *,
        optimize: bool = False,
        fix_python: bool = True,
        transpiler: Any = None,
    ) -> str:
        """
        Tính khóa băm tổ hợp 16 ký tự đại diện cho toàn bộ trạng thái biên dịch.

        Tham số:
            source_code : Nội dung mã nguồn Kyn.
            extra_salt  : Muối bổ sung tuỳ chọn (tương thích API cũ).
            optimize    : Cờ bật/tắt bộ tối ưu hóa AST (`--opt`).
            fix_python  : Cờ bật/tắt bộ tự sửa lỗi Python (`--no-python-fixes`).
            transpiler  : Bộ biên dịch tuỳ chọn (mặc định `DEFAULT_TRANSPILER`).
        """
        # Import trễ để tránh vòng lặp import khi package khởi tạo.
        from .importer import compute_composite_cache_hash

        config = {
            "cache_format": self.CACHE_FORMAT_VERSION,
            "cache_tag": getattr(sys.implementation, "cache_tag", "") or "",
            "extra_salt": str(extra_salt),
            "fix_python": bool(fix_python),
            "optimize": bool(optimize),
        }
        composite = compute_composite_cache_hash(
            source_code,
            transpiler=transpiler,
            extra_config=config,
        )
        # Giữ độ dài 16 ký tự để tương thích tên tệp cache và hợp đồng cũ.
        return hashlib.sha256(composite.encode("utf-8")).hexdigest()[:16]

    def _cache_file(self, source_path: pathlib.Path, hash_value: str) -> pathlib.Path | None:
        """Tạo đường dẫn tệp cache chuẩn cho một cặp (nguồn, khóa băm)."""
        cache_dir = self._get_cache_dir(source_path)
        if cache_dir is None:
            return None
        return cache_dir / f"{pathlib.Path(source_path).stem}_{hash_value}.pyc"

    # ─────────────────────────────────────────────────────────────────────
    # Đọc / ghi gói cache nguyên tử
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_warnings(warnings: Sequence[str] | None) -> list:
        """Chuẩn hóa danh sách cảnh báo thành list[str] an toàn cho marshal."""
        if not warnings:
            return []
        return [str(item) for item in warnings]

    def _read_entry(
        self,
        source_path: pathlib.Path,
        source_code: str,
        *,
        optimize: bool,
        fix_python: bool,
        transpiler: Any,
    ) -> tuple[types.CodeType, list] | None:
        """Đọc gói cache và xác thực chặt chẽ trước khi `marshal.loads`.

        Tệp dạng `header + HMAC + payload`. Xác thực HMAC bằng
        `hmac.compare_digest` TRƯỚC khi giải mã; dữ liệu chưa xác thực không
        bao giờ chạm tới `marshal.loads`. Tệp V2 bị bỏ qua êm (không lỗi).
        """
        pyc_file: pathlib.Path | None = None
        try:
            # Nạp khóa trước: strict phải raise ngay cả khi chưa có tệp cache
            # (key không khả dụng là lỗi cấu hình, không phải miss êm).
            key = self._key()
            if key is None:
                return None  # Cache tắt (best-effort đã cảnh báo 1 lần)
            hash_value = self.compute_hash(
                source_code,
                optimize=optimize,
                fix_python=fix_python,
                transpiler=transpiler,
            )
            pyc_file = self._cache_file(source_path, hash_value)
            if pyc_file is None:
                return None
            if pyc_file.is_symlink():
                self._report(
                    f"Tệp cache '{pyc_file}' là symlink — bỏ qua để chống tấn công symlink."
                )
                return None
            if not pyc_file.is_file():
                return None
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            fd = os.open(pyc_file, flags)
            with os.fdopen(fd, "rb") as f:
                raw = f.read()
            if not raw.startswith(_CACHE_FILE_HEADER):
                if _looks_like_v2(raw):
                    # V2: bỏ qua êm — không lỗi kể cả strict, không xóa, không thực thi.
                    return None
                self._xóa_tệp_hỏng(pyc_file)
                self._report(f"Cache '{pyc_file}' có cấu trúc không hợp lệ (thiếu chữ ký HMAC).")
                return None
            offset = len(_CACHE_FILE_HEADER)
            digest, body = raw[offset:offset + _HMAC_BYTES], raw[offset + _HMAC_BYTES:]
            if len(digest) != _HMAC_BYTES or not body:
                self._xóa_tệp_hỏng(pyc_file)
                self._report(f"Cache '{pyc_file}' có cấu trúc không hợp lệ (thiếu chữ ký HMAC).")
                return None
            expected = hmac.new(key, _CACHE_FILE_HEADER + body, hashlib.sha256).digest()
            if not hmac.compare_digest(digest, expected):
                self._xóa_tệp_hỏng(pyc_file)
                self._report(
                    f"Cache '{pyc_file}' sai chữ ký HMAC — bỏ qua để chống nạp mã tùy ý."
                )
                return None
            payload = marshal.loads(body)
            if not isinstance(payload, tuple) or len(payload) != 4:
                self._xóa_tệp_hỏng(pyc_file)
                self._report(f"Cache '{pyc_file}' có cấu trúc không hợp lệ.")
                return None
            magic, stored_hash, code_obj, warnings = payload
            if magic != CACHE_MAGIC or stored_hash != hash_value:
                self._xóa_tệp_hỏng(pyc_file)
                self._report(f"Cache '{pyc_file}' có magic/hash không khớp.")
                return None
            if not isinstance(code_obj, types.CodeType):
                self._xóa_tệp_hỏng(pyc_file)
                self._report(f"Cache '{pyc_file}' không chứa code object hợp lệ.")
                return None
            if not isinstance(warnings, (list, tuple)):
                warnings = []
            return code_obj, [str(w) for w in warnings]
        except CacheError:
            raise
        except FileNotFoundError:
            return None
        except OSError as exc:
            self._xóa_tệp_hỏng(pyc_file)
            self._report(f"Không đọc được cache '{pyc_file}': {exc}", error=exc)
            return None
        except Exception as exc:
            self._xóa_tệp_hỏng(pyc_file)
            self._report(f"Cache '{pyc_file}' bị hỏng: {exc}", error=exc)
            return None

    @staticmethod
    def _xóa_tệp_hỏng(pyc_file: pathlib.Path | None) -> None:
        """Xóa tệp cache hỏng để lần sau biên dịch lại thay vì đọc lỗi lặp lại."""
        if pyc_file is None:
            return
        try:
            pyc_file.unlink(missing_ok=True)
        except OSError:
            return

    def _write_entry(
        self,
        source_path: pathlib.Path,
        source_code: str,
        code_obj: types.CodeType,
        warnings: Sequence[str] | None,
        *,
        optimize: bool,
        fix_python: bool,
        transpiler: Any,
    ) -> bool:
        """Ghi gói cache nguyên tử (ký HMAC); trả về True nếu ghi thành công."""
        tmp_name: str | None = None
        try:
            key = self._key()
            if key is None:
                return False  # Cache tắt (best-effort đã cảnh báo; strict đã raise)
            hash_value = self.compute_hash(
                source_code,
                optimize=optimize,
                fix_python=fix_python,
                transpiler=transpiler,
            )
            cache_dir = self._get_cache_dir(source_path)
            if cache_dir is None:
                return False  # Tắt cache (symlink/không tạo được thư mục)
            pyc_file = cache_dir / f"{pathlib.Path(source_path).stem}_{hash_value}.pyc"
            payload = (
                CACHE_MAGIC,
                hash_value,
                code_obj,
                self._normalize_warnings(warnings),
            )
            body = marshal.dumps(payload)
            digest = hmac.new(key, _CACHE_FILE_HEADER + body, hashlib.sha256).digest()
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{pathlib.Path(source_path).stem}_",
                suffix=".tmp",
                dir=str(cache_dir),
            )
            with os.fdopen(fd, "wb") as f:
                f.write(_CACHE_FILE_HEADER + digest + body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, pyc_file)
            tmp_name = None
            # Giới hạn 1000 file/cache dir chống đisk-exhaustion (giữ lại file mới nhất).
            try:
                entries = sorted(cache_dir.glob("*.pyc"), key=lambda fp: fp.stat().st_mtime)
                for stale in entries[:-1000] if len(entries) > 1000 else []:
                    try:
                        stale.unlink()
                    except OSError:
                        continue
            except OSError:
                pass
            return True
        except CacheError:
            raise
        except Exception as exc:
            self._report(
                f"Không ghi được cache cho '{source_path}': {exc}",
                error=exc,
            )
            return False
        finally:
            if tmp_name and os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    tmp_name = None

    # ─────────────────────────────────────────────────────────────────────
    # API công khai (tương thích ngược + API giàu thông tin)
    # ─────────────────────────────────────────────────────────────────────

    def get_cached_entry(
        self,
        source_path: pathlib.Path,
        source_code: str,
        *,
        optimize: bool = False,
        fix_python: bool = True,
        transpiler: Any = None,
    ) -> tuple[types.CodeType, list] | None:
        """Lấy `(code_object, warnings_list)` nếu cache hợp lệ, ngược lại `None`."""
        return self._read_entry(
            pathlib.Path(source_path),
            source_code,
            optimize=optimize,
            fix_python=fix_python,
            transpiler=transpiler,
        )

    def get_cached_code(
        self,
        source_path: pathlib.Path,
        source_code: str,
        *,
        optimize: bool = False,
        fix_python: bool = True,
        transpiler: Any = None,
    ) -> types.CodeType | None:
        """Lấy bytecode đã biên dịch sẵn nếu hợp lệ (tương thích API cũ)."""
        entry = self.get_cached_entry(
            source_path,
            source_code,
            optimize=optimize,
            fix_python=fix_python,
            transpiler=transpiler,
        )
        return entry[0] if entry is not None else None

    def save_cached_code(
        self,
        source_path: pathlib.Path,
        source_code: str,
        code_obj: types.CodeType,
        warnings: Sequence[str] | None = None,
        *,
        optimize: bool = False,
        fix_python: bool = True,
        transpiler: Any = None,
    ) -> bool:
        """Lưu bytecode (kèm cảnh báo AST) vào tệp cache bằng ghi nguyên tử."""
        return self._write_entry(
            pathlib.Path(source_path),
            source_code,
            code_obj,
            warnings,
            optimize=optimize,
            fix_python=fix_python,
            transpiler=transpiler,
        )

    def save_cached_entry(
        self,
        source_path: pathlib.Path,
        source_code: str,
        code_obj: types.CodeType,
        warnings: Sequence[str] | None = None,
        *,
        optimize: bool = False,
        fix_python: bool = True,
        transpiler: Any = None,
    ) -> None:
        """Bí danh rõ nghĩa của :meth:`save_cached_code`."""
        return self.save_cached_code(
            source_path,
            source_code,
            code_obj,
            warnings,
            optimize=optimize,
            fix_python=fix_python,
            transpiler=transpiler,
        )

    def cache_stats(self, directory: pathlib.Path | None = None) -> dict[str, Any]:
        """Thống kê số tệp, dung lượng và tuổi của cache trong một thư mục."""
        import time

        target_dir = pathlib.Path(directory) if directory is not None else pathlib.Path.cwd()
        tệp: list[pathlib.Path] = []
        try:
            for p in target_dir.rglob(self.cache_dir_name):
                if p.is_dir():
                    tệp.extend(f for f in p.glob("*.pyc") if f.is_file())
        except OSError as exc:
            self._report(f"Không đọc được thống kê cache: {exc}", error=exc)
            tệp.clear()
        now = time.time()
        tuổi = [max(0.0, now - f.stat().st_mtime) for f in tệp if f.exists()]
        return {
            "số_tệp": len(tệp),
            "tổng_byte": sum(f.stat().st_size for f in tệp if f.exists()),
            "tuổi_lớn_nhất_giây": max(tuổi) if tuổi else 0.0,
            "tuổi_nhỏ_nhất_giây": min(tuổi) if tuổi else 0.0,
        }

    def prune_cache(
        self,
        directory: pathlib.Path | None = None,
        *,
        max_age_days: float | None = None,
        max_size_mb: float | None = None,
    ) -> int:
        """Xóa cache cũ/quá dung lượng; trả về số tệp đã xóa."""
        import time

        target_dir = pathlib.Path(directory) if directory is not None else pathlib.Path.cwd()
        tệp: list[pathlib.Path] = []
        try:
            for p in target_dir.rglob(self.cache_dir_name):
                if p.is_dir():
                    tệp.extend(f for f in p.glob("*.pyc") if f.is_file())
        except OSError as exc:
            self._report(f"Không quét được cache để prune: {exc}", error=exc)
            return 0

        đã_xóa = 0
        if max_age_days is not None:
            ngưỡng = time.time() - max(0.0, float(max_age_days)) * 86400
            for f in list(tệp):
                try:
                    if f.stat().st_mtime < ngưỡng:
                        f.unlink()
                        tệp.remove(f)
                        đã_xóa += 1
                except OSError:
                    continue

        if max_size_mb is not None and tệp:
            giới_hạn = max(0.0, float(max_size_mb)) * 1024 * 1024
            tệp.sort(key=lambda f: f.stat().st_mtime)
            tổng = sum(f.stat().st_size for f in tệp)
            while tổng > giới_hạn and tệp:
                f = tệp.pop(0)
                try:
                    kích_thước = f.stat().st_size
                    f.unlink()
                    tổng -= kích_thước
                    đã_xóa += 1
                except OSError:
                    continue
        return đã_xóa

    def clear_cache(self, directory: pathlib.Path | None = None) -> int:
        """Xóa toàn bộ tệp cache (`.pyc` và tệp tạm) trong thư mục chỉ định."""
        target_dir = pathlib.Path(directory) if directory is not None else pathlib.Path.cwd()
        removed = 0
        try:
            cache_dirs = list(target_dir.rglob(self.cache_dir_name))
        except OSError as exc:
            self._report(f"Không quét được cache để xóa: {exc}", error=exc)
            return 0
        for p in cache_dirs:
            if not p.is_dir():
                continue
            for pattern in ("*.pyc", "*.tmp"):
                for f in p.glob(pattern):
                    try:
                        f.unlink()
                        removed += 1
                    except OSError:
                        continue
        return removed


DEFAULT_CACHE_MANAGER = KynCacheManager()
