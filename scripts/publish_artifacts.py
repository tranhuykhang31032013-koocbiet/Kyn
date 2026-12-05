import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR.parent / "Thành_Quả"

SOURCE_ROOTS = (
    "engine", "demo_samples", "kyn", "tests", "scripts", "docs",
    "package.json", "package-lock.json", "pyproject.toml", "kyn_single.py",
    "kyn_single_ml.pyz", "conftest.py", "kyn.cmd", "README.md", "CHANGELOG.md",
    "LICENSE", "LICENSE.md", "LICENSE.txt",
)
REQUIRED_DIRS = ("engine", "demo_samples", "kyn", "tests", "scripts")
REQUIRED_FILES = (
    "package.json", "pyproject.toml", "README.md", "engine/cli.mjs",
    "engine/index.mjs", "kyn/__init__.py", "scripts/build_single.py",
)
IGNORED_NAMES = frozenset({
    "__pycache__", ".pytest_cache", ".hypothesis", ".ruff_cache", ".git",
    ".kyn_cache", "node_modules", "staging", "releases", "thành_quả",
    "secret", "secrets", ".secrets", "credentials", ".credentials",
})
IGNORED_SUFFIXES = frozenset({".pyc", ".pyo", ".tmp", ".pem", ".key", ".p12", ".pfx"})

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024

_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"(?i)(?:api[_-]?key|secret|password|token)\s*=\s*[\"'][A-Za-z0-9_\-]{24,}[\"']"),
)


def _is_link(path: pathlib.Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _ignored(path: pathlib.Path) -> bool:
    name = path.name.casefold()
    return (
        name in IGNORED_NAMES
        or name.startswith((".env", ".kyn-stage-", "secret.", "secrets.", "credentials.", ".secrets."))
        or path.suffix.casefold() in IGNORED_SUFFIXES
        or (path.is_dir() and name.startswith(("kyn_v", "Kyn_v", "kyn_v")))
    )


def _source_path(source_dir: pathlib.Path) -> pathlib.Path:
    source_dir = pathlib.Path(source_dir).expanduser().absolute()
    if _is_link(source_dir) or not source_dir.is_dir():
        raise ValueError(f"Source must be a real directory: {source_dir}")
    return source_dir.resolve()


def _required_path(source_dir: pathlib.Path, relative: str) -> pathlib.Path:
    path = source_dir
    for part in pathlib.PurePosixPath(relative).parts:
        path = path / part
        if _is_link(path) or _ignored(path):
            raise ValueError(f"Unsafe release source: {path}")
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _scan_for_secrets(path: pathlib.Path) -> None:
    """Dùng nội dung để phát hiện secret: raise ValueError nếu thấy mẫu có độ tin cậy cao."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"File too large ({path.stat().st_size} bytes > {MAX_FILE_BYTES}): {path}")
        # Chỉ quét file nhỏ nhị/nhăn bản văn bản; file nhịp thực thi không đuợc scan sâu.
        if path.suffix.lower() in {".pyc", ".pyo", ".kbc", ".pyz"} or path.stat().st_size > 5 * 1024 * 1024:
            return
        text = path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, UnicodeDecodeError):
        return
    for pat in _SECRET_PATTERNS:
        if pat.search(text):
            raise ValueError(f"Potential secret detected in {path} (pattern {pat.pattern[:24]}...) — remove before publishing.")


def _release_files(source_dir: pathlib.Path, excluded: tuple[pathlib.Path, ...] = ()):
    def walk(path: pathlib.Path):
        if _is_link(path) or _ignored(path):
            return
        if any(path == target or path.is_relative_to(target) for target in excluded):
            return
        if path.is_dir():
            for child in sorted(path.iterdir()):
                yield from walk(child)
        elif path.is_file():
            _scan_for_secrets(path)
            yield path

    for name in SOURCE_ROOTS:
        yield from walk(source_dir / name)


def _package(source_dir: pathlib.Path) -> dict:
    package = json.loads(_required_path(source_dir, "package.json").read_text(encoding="utf-8"))
    version = package.get("version") if isinstance(package, dict) else None
    if not isinstance(version, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?", version
    ):
        raise ValueError("package.json must contain a filename-safe engine version")
    return package


def _bridge_metadata(source_dir: pathlib.Path) -> dict:
    text = _required_path(source_dir, "pyproject.toml").read_text(encoding="utf-8")
    project = re.search(r"^\[project\][ \t]*\n(.*?)(?=^\[|\Z)", text, re.MULTILINE | re.DOTALL)
    if project is None:
        raise ValueError("pyproject.toml is missing [project]")
    result = {}
    for key in ("version", "requires-python"):
        match = re.search(
            rf"^[ \t]*{key}[ \t]*=[ \t]*[\"']([^\"']+)[\"'][ \t]*(?:#.*)?$",
            project.group(1), re.MULTILINE,
        )
        if match is None:
            raise ValueError(f"pyproject.toml is missing project.{key}")
        result[key] = match.group(1)
    return result


def build_release_zip(
    source_dir: pathlib.Path,
    zip_path: pathlib.Path,
    arc_prefix: str | None = None,
) -> None:
    source_dir = _source_path(source_dir)
    zip_path = pathlib.Path(zip_path).absolute()
    if arc_prefix is None:
        arc_prefix = f"Kyn_v{_package(source_dir)['version']}"
    prefix = pathlib.PurePosixPath(arc_prefix)
    if not arc_prefix or prefix.is_absolute() or ".." in prefix.parts or "\\" in arc_prefix or ":" in arc_prefix:
        raise ValueError("Archive prefix must be a safe relative directory")
    files = list(_release_files(source_dir, (zip_path.resolve(),)))
    total = sum(f.stat().st_size for f in files)
    if total > MAX_TOTAL_BYTES:
        raise ValueError(f"Release total {total} bytes exceeds limit {MAX_TOTAL_BYTES} bytes.")
    with zipfile.ZipFile(zip_path, "x", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, (prefix / file.relative_to(source_dir).as_posix()).as_posix())


def _prepare_bridge(source_dir: pathlib.Path, target: pathlib.Path) -> bool:
    script = _required_path(source_dir, "scripts/build_single.py")
    single = source_dir / "kyn_single.py"
    if _is_link(single):
        raise ValueError(f"Bridge must not be a symlink: {single}")
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-B", str(script)]
    try:
        subprocess.run(command + ["--check", str(single)], cwd=source_dir, env=env, check=True)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 1:
            raise
        subprocess.run(command + [str(target)], cwd=source_dir, env=env, check=True)
        subprocess.run(command + ["--check", str(target)], cwd=source_dir, env=env, check=True)
        return True
    if single != target:
        shutil.copy2(single, target)
    return False


def create_release(
    output_dir: pathlib.Path = OUTPUT_DIR,
    *,
    source_dir: pathlib.Path = ROOT_DIR,
) -> pathlib.Path:
    source_dir = _source_path(source_dir)
    output_dir = pathlib.Path(output_dir).expanduser().absolute()
    if _is_link(output_dir):
        raise ValueError(f"Output must not be a symlink: {output_dir}")
    output_dir = output_dir.resolve()
    if output_dir == source_dir:
        raise ValueError("Output must not be the source root")
    for name in REQUIRED_DIRS:
        if not _required_path(source_dir, name).is_dir():
            raise ValueError(f"Required source directory: {name}")
    for name in REQUIRED_FILES:
        if not _required_path(source_dir, name).is_file():
            raise ValueError(f"Required source file: {name}")
    package = _package(source_dir)
    bridge = _bridge_metadata(source_dir)
    version = package["version"]
    now = datetime.now(timezone.utc)
    release_name = f"Kyn_v{version}_{now:%Y%m%dT%H%M%S%fZ}_{uuid.uuid4().hex}"
    output_dir.mkdir(parents=True, exist_ok=True)
    stage = pathlib.Path(tempfile.mkdtemp(prefix=".kyn-stage-", dir=output_dir))
    release_dir = output_dir / release_name
    try:
        excluded = (output_dir,) if output_dir.is_relative_to(source_dir) else ()
        for file in _release_files(source_dir, excluded):
            relative = file.relative_to(source_dir)
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
        rebuilt = _prepare_bridge(stage, stage / "kyn_single.py")
        for name in REQUIRED_FILES + ("kyn_single.py",):
            if not _required_path(stage, name).is_file():
                raise ValueError(f"Missing staged file: {name}")
        staged_package = _package(stage)
        staged_bridge = _bridge_metadata(stage)
        if staged_package != package or staged_bridge != bridge:
            raise ValueError("Release metadata changed during staging; retry publication")
        release_zip = stage / f"Kyn_v{version}_release.zip"
        build_release_zip(stage, release_zip, arc_prefix=f"Kyn_v{version}")
        with zipfile.ZipFile(release_zip) as archive:
            bad_file = archive.testzip()
            if bad_file is not None:
                raise ValueError(f"Corrupt ZIP member: {bad_file}")
        digest = hashlib.sha256()
        with release_zip.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        manifest = {
            "schema_version": 1,
            "release": release_name,
            "created_at": now.isoformat().replace("+00:00", "Z"),
            "engine_version": version,
            "bridge_version": bridge["version"],
            "python_optional_for_core": True,
            "requirements": {
                "core": {"node": package.get("engines", {}).get("node")},
                "bridge": {"python": bridge["requires-python"]},
            },
            "commands": {
                "engine": [
                    "node engine/cli.mjs --help", "node engine/cli.mjs info",
                    "node engine/cli.mjs run <file.kyn|file.kbc>",
                    "node engine/cli.mjs check <file.kyn>",
                    "node engine/cli.mjs compile <file.kyn> -o <file.kbc>",
                    "node engine/cli.mjs dis <file.kyn|file.kbc>",
                    "node engine/cli.mjs tokens <file.kyn>", "node engine/cli.mjs ast <file.kyn>",
                    "node engine/cli.mjs repl", "node engine/cli.mjs lsp", "node engine/cli.mjs bench --json",
                ],
                "bridge": ["python kyn_single.py --help", "python kyn_single.py <file.kyn>"],
                "npm_scripts": package.get("scripts", {}),
            },
            "demos": [
                file.relative_to(stage).as_posix()
                for file in _release_files(stage)
                if file.relative_to(stage).parts[0] == "demo_samples"
            ],
            "validation": {"bridge_checked": True, "bridge_rebuilt": rebuilt, "zip_crc_checked": True},
            "runtime_tests_run": False,
            "zip": {"file": release_zip.name, "sha256": digest.hexdigest(), "size_bytes": release_zip.stat().st_size},
        }
        (stage / "release.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if release_dir.exists() or _is_link(release_dir):
            raise FileExistsError(release_dir)
        stage.rename(release_dir)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return release_dir


def publish(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = argparse.ArgumentParser(description="Publish an additive, staged Kyn engine and Python bridge release.")
    parser.add_argument("--output", type=pathlib.Path, default=OUTPUT_DIR, help="Parent directory for a new unique release")
    args = parser.parse_args(argv)
    try:
        release_dir = create_release(args.output)
    except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        print(f"Publication failed: {exc}", file=sys.stderr)
        return 1
    print(f"Published release: {release_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(publish())
