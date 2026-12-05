#!/usr/bin/env python3
"""Đóng gói toàn bộ package ``kyn`` (bao gồm ``kyn.ml``) thành một zipapp.

Khác với ``kyn_single.py`` (bridge concat, không có ``kyn.ml``), file
``kyn_single_ml.pyz`` là một executable Python duy nhất, tự chứa package và
chạy được khi thư mục hiện tại không có thư mục ``kyn/``.

Chạy:
    python scripts/build_single_ml.py
    python scripts/build_single_ml.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import io
import pathlib
import shutil
import sys
import tempfile
import zipfile

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
PKG_DIR = ROOT_DIR / "kyn"
DEFAULT_OUT = ROOT_DIR / "kyn_single_ml.pyz"


def _copy_package(staging: pathlib.Path) -> None:
    shutil.copytree(
        PKG_DIR,
        staging / "kyn",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


_MAIN_SOURCE = """#!/usr/bin/env python3
from kyn.cli import main
raise SystemExit(main())
"""
_FIXED_DATE = (1980, 1, 1, 0, 0, 0)


def _add_bytes(archive: zipfile.ZipFile, name: str, payload: bytes, mode: int) -> None:
    info = zipfile.ZipInfo(name, date_time=_FIXED_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    # Tất định trên mọi nền tảng: create_system=3 (Unix) thay vì mặc định theo OS
    # build (0 trên Windows), và cố định phiên bản ZipSpec để header đồng nhất.
    info.create_system = 3
    info.create_version = 20
    info.extract_version = 20
    info.external_attr = mode << 16
    archive.writestr(info, payload, compresslevel=9)


def _manifest(payload: bytes) -> list[tuple[str, int, tuple[int, int, int, int, int, int], str]]:
    """Manifest từng tệp của zipapp: (tên, mode, ngày cố định, SHA-256 nội dung).

    Byte nén deflate phụ thuộc phiên bản zlib nên không so byte thô.
    SHA-256 tính trên nội dung đã chuẩn hóa CRLF→LF để checkout Windows
    (CRLF) và Linux (LF) cho cùng manifest.
    """
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries = []
        for info in archive.infolist():
            nội_dung = archive.read(info).replace(b"\r\n", b"\n")
            entries.append(
                (
                    info.filename,
                    info.external_attr >> 16,
                    tuple(info.date_time),
                    hashlib.sha256(nội_dung).hexdigest(),
                )
            )
        return entries


def _manifest_diff(checked: list, expected: list) -> str | None:
    """Trả về mô tả khác biệt đầu tiên, hoặc None nếu hai manifest bằng nhau."""
    if len(checked) != len(expected):
        return f"số tệp khác nhau: {len(checked)} (tệp gốc) vs {len(expected)} (build lại)"
    for index, (old, new) in enumerate(zip(checked, expected, strict=True)):
        if old != new:
            detail = (
                f"tệp thứ {index} khác: {old[0]!r} (gốc mode={oct(old[1])}, sha={old[3][:12]}…) "
                f"vs {new[0]!r} (build mode={oct(new[1])}, sha={new[3][:12]}…)"
            )
            return detail
    return None


def _build_bytes() -> bytes:
    with tempfile.TemporaryDirectory(prefix="kyn_zipapp_") as temporary:
        root = pathlib.Path(temporary)
        app_dir = root / "app"
        app_dir.mkdir()
        _copy_package(app_dir)
        target = root / "kyn_single_ml.pyz"
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            _add_bytes(archive, "__main__.py", _MAIN_SOURCE.encode("utf-8"), 0o755)
            for path in sorted(app_dir.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(app_dir).as_posix()
                _add_bytes(archive, relative, path.read_bytes(), 0o644)
        return target.read_bytes()


def build(output: pathlib.Path = DEFAULT_OUT, *, check: bool = False) -> pathlib.Path:
    output = pathlib.Path(output)
    payload = _build_bytes()
    if check:
        if not output.is_file():
            raise FileNotFoundError(f"Chưa có zipapp để kiểm tra: {output}")
        diff = _manifest_diff(_manifest(output.read_bytes()), _manifest(payload))
        if diff is not None:
            raise ValueError(f"{output} không khớp nội dung sinh ra ({diff}); hãy build lại.")
        return output
    output.write_bytes(payload)
    return output


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                continue
    parser = argparse.ArgumentParser(description="Đóng gói kyn + kyn.ml thành zipapp một file.")
    parser.add_argument("output", nargs="?", default=str(DEFAULT_OUT))
    parser.add_argument("--check", action="store_true", help="Chỉ kiểm tra, không ghi đĩa.")
    args = parser.parse_args(argv)
    try:
        built = build(pathlib.Path(args.output), check=args.check)
    except (OSError, ValueError) as exc:
        print(f"[build_single_ml] LỖI: {exc}", file=sys.stderr)
        return 1
    digest = hashlib.sha256(built.read_bytes()).hexdigest()
    action = "OK" if args.check else "Đã đóng gói"
    print(f"[build_single_ml] {action}: {built} ({built.stat().st_size} bytes, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
