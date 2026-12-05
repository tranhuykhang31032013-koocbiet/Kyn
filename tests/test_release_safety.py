import hashlib
import io
import json
import pathlib
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from scripts import publish_artifacts as publisher

PAYLOAD = {
    "package.json": json.dumps({
        "name": "kyn-engine", "version": "9.0.0-dev", "type": "module",
        "engines": {"node": ">=24.0.0"},
        "scripts": {"test": "node --test engine/tests/*.test.mjs", "start": "node engine/cli.mjs"},
    }),
    "pyproject.toml": '[build-system]\nrequires = []\n\n[project]\nversion = "8.0.1"\nrequires-python = ">=3.10"\n',
    "engine/cli.mjs": "import './index.mjs';\n",
    "engine/index.mjs": "export const VERSION = '9.0.0-dev';\n",
    "engine/tests/core.test.mjs": "import 'node:test';\n",
    "demo_samples/core_demo.kyn": 'in("Xin chào")\n',
    "demo_samples/legacy_demo.kyn": "in_ra(42)\n",
    "demo_samples/nested/extra.kyn": "in_ra(43)\n",
    "kyn/__init__.py": '__version__ = "8.0.1"\n',
    "kyn/lexicon_files/default.json": "{}\n",
    "kyn_single.py": 'print("Python bridge 8.0.1")\n',
    "scripts/build_single.py": "raise SystemExit(0)\n",
    "scripts/check_lexicon.py": "raise SystemExit(0)\n",
    "tests/test_example.py": "def test_example():\n    assert True\n",
    "tests/data/example.kyn": "in_ra(1)\n",
    "conftest.py": "import pathlib\n",
    "README.md": "Existing bridge documentation\n",
    "CHANGELOG.md": "Existing changelog\n",
    "docs/architecture.md": "Existing architecture documentation\n",
    "LICENSE": "Existing license\n",
}
EXCLUDED = (
    "engine/__pycache__/bad.pyc", "engine/.pytest_cache/marker",
    "engine/.hypothesis/examples/marker", "kyn/.ruff_cache/marker",
    "scripts/.git/config", "kyn/.kyn_cache/cache",
    "engine/node_modules/pkg/index.mjs", "engine/staging/nested.zip",
    "engine/releases/old/data", "engine/.kyn-stage-leftover/marker",
    "engine/Kyn_v7.0.0_old/marker", "engine/.env", "demo_samples/.env.production",
    "kyn/secrets.json", "tests/secrets/password.txt", "engine/credentials.json",
    "kyn/.secrets.json", "engine/private.key", "scripts/obsolete.pyc",
    "demo_samples/draft.tmp", "engine/compiled.pyo", "private/customer.csv", "random_root.py",
)


def _write(path: pathlib.Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8"))


def _snapshot(root: pathlib.Path) -> dict:
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


def _assert_preserved(root: pathlib.Path, before: dict) -> None:
    for relative, content in before.items():
        path = root / relative
        if content is None:
            assert path.is_dir()
        else:
            assert path.read_bytes() == content


@pytest.fixture(autouse=True)
def block_processes(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Release safety tests must not invoke live build processes")
    monkeypatch.setattr(publisher.subprocess, "run", reject)


@pytest.fixture
def source_dir(tmp_path):
    source = tmp_path / "source"
    for relative, content in PAYLOAD.items():
        _write(source / relative, content)
    for relative in EXCLUDED:
        _write(source / relative, "must not ship")
    return source


@pytest.fixture
def prepared_source(source_dir, monkeypatch):
    def validate(stage, target):
        assert stage != source_dir
        assert stage.name.startswith(".kyn-stage-")
        assert target == stage / "kyn_single.py"
        assert target.read_bytes() == (source_dir / "kyn_single.py").read_bytes()
        assert (stage / "scripts/build_single.py").read_bytes() == (source_dir / "scripts/build_single.py").read_bytes()
        return False
    monkeypatch.setattr(publisher, "_prepare_bridge", validate)
    return source_dir


@pytest.fixture
def output_dir(tmp_path):
    output = tmp_path / "output"
    _write(output / "sentinel.txt", "keep sentinel")
    _write(output / "old-release/nested/keep.bin", "keep previous release")
    _write(output / ".kyn-stage-old/keep.txt", "not this invocation's stage")
    _write(output / "Kyn_v8.0.1_release.zip", "keep old archive")
    (output / "old-empty-directory").mkdir()
    return output


def test_release_preserves_output_and_contains_complete_payload(prepared_source, output_dir):
    before = _snapshot(output_dir)
    source_before = _snapshot(prepared_source)
    release = publisher.create_release(output_dir, source_dir=prepared_source)
    assert release.parent == output_dir
    assert re.fullmatch(r"Kyn_v9\.0\.0-dev_\d{8}T\d{12}Z_[0-9a-f]{32}", release.name)
    _assert_preserved(output_dir, before)
    assert _snapshot(prepared_source) == source_before
    assert set(output_dir.glob(".kyn-stage-*")) == {output_dir / ".kyn-stage-old"}
    with zipfile.ZipFile(release / "Kyn_v9.0.0-dev_release.zip") as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {f"Kyn_v9.0.0-dev/{name}" for name in PAYLOAD}
        for name, content in PAYLOAD.items():
            assert archive.read(f"Kyn_v9.0.0-dev/{name}") == content.encode("utf-8")
            assert (release / name).read_bytes() == content.encode("utf-8")
    assert not (release / "BẢN_BÁO_CÁO_THÀNH_QUẢ.md").exists()
    assert not (release / "Chạy_Thử_Kyn.bat").exists()
    assert not any((release / name).exists() for name in EXCLUDED)


def test_manifest_has_factual_versions_commands_and_sha(prepared_source, output_dir):
    release = publisher.create_release(output_dir, source_dir=prepared_source)
    manifest = json.loads((release / "release.json").read_text(encoding="utf-8"))
    archive = release / manifest["zip"]["file"]
    assert manifest["engine_version"] == "9.0.0-dev"
    assert manifest["bridge_version"] == "8.0.1"
    assert manifest["release"] == release.name
    assert datetime.fromisoformat(manifest["created_at"].replace("Z", "+00:00")).utcoffset().total_seconds() == 0
    assert manifest["python_optional_for_core"] is True
    assert manifest["runtime_tests_run"] is False
    assert manifest["requirements"] == {"core": {"node": ">=24.0.0"}, "bridge": {"python": ">=3.10"}}
    assert "node engine/cli.mjs info" in manifest["commands"]["engine"]
    assert "python kyn_single.py <file.kyn>" in manifest["commands"]["bridge"]
    assert manifest["commands"]["npm_scripts"]["test"] == "node --test engine/tests/*.test.mjs"
    assert set(manifest["demos"]) == {name for name in PAYLOAD if name.startswith("demo_samples/")}
    assert manifest["validation"] == {"bridge_checked": True, "bridge_rebuilt": False, "zip_crc_checked": True}
    assert manifest["zip"]["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert manifest["zip"]["size_bytes"] == archive.stat().st_size


def test_releases_are_unique_even_with_identical_utc_time(prepared_source, output_dir, monkeypatch):
    instant = datetime(2026, 11, 22, tzinfo=timezone.utc)
    monkeypatch.setattr(publisher, "datetime", SimpleNamespace(now=lambda tz: instant))
    first = publisher.create_release(output_dir, source_dir=prepared_source)
    before = _snapshot(first)
    second = publisher.create_release(output_dir, source_dir=prepared_source)
    assert first != second
    assert "20261122T000000000000Z" in first.name
    assert "20261122T000000000000Z" in second.name
    assert _snapshot(first) == before
    assert first.is_dir() and second.is_dir()


@pytest.mark.parametrize("failure", ["bridge", "zip", "manifest", "rename"])
def test_failure_only_removes_its_own_stage(prepared_source, output_dir, monkeypatch, failure):
    before = _snapshot(output_dir)
    source_before = _snapshot(prepared_source)
    if failure == "bridge":
        def fail(stage, target):
            assert stage.parent == output_dir
            raise OSError("bridge validation failed")
        monkeypatch.setattr(publisher, "_prepare_bridge", fail)
    elif failure == "zip":
        def fail(stage, target, arc_prefix):
            assert stage.parent == output_dir
            target.write_bytes(b"partial archive")
            raise OSError("archive failed")
        monkeypatch.setattr(publisher, "build_release_zip", fail)
    elif failure == "manifest":
        original = pathlib.Path.write_text
        def fail(path, *args, **kwargs):
            if path.name == "release.json":
                raise OSError("manifest failed")
            return original(path, *args, **kwargs)
        monkeypatch.setattr(pathlib.Path, "write_text", fail)
    else:
        def fail(path, target):
            assert path.parent == output_dir
            assert (path / "release.json").is_file()
            raise OSError("rename failed")
        monkeypatch.setattr(pathlib.Path, "rename", fail)
    with pytest.raises(OSError):
        publisher.create_release(output_dir, source_dir=prepared_source)
    assert _snapshot(output_dir) == before
    assert _snapshot(prepared_source) == source_before


def test_corrupt_zip_is_not_published(prepared_source, output_dir, monkeypatch):
    before = _snapshot(output_dir)
    original = publisher.build_release_zip
    def corrupt(stage, target, arc_prefix):
        original(stage, target, arc_prefix)
        target.write_bytes(b"not a ZIP")
    monkeypatch.setattr(publisher, "build_release_zip", corrupt)
    with pytest.raises(zipfile.BadZipFile):
        publisher.create_release(output_dir, source_dir=prepared_source)
    assert _snapshot(output_dir) == before


def test_release_name_collision_never_overwrites_old_directory(prepared_source, output_dir, monkeypatch):
    instant = datetime(2026, 11, 22, tzinfo=timezone.utc)
    monkeypatch.setattr(publisher, "datetime", SimpleNamespace(now=lambda tz: instant))
    monkeypatch.setattr(publisher.uuid, "uuid4", lambda: SimpleNamespace(hex="f" * 32))
    existing = output_dir / ("Kyn_v9.0.0-dev_20261122T000000000000Z_" + "f" * 32)
    _write(existing / "sentinel.txt", "collision must survive")
    before = _snapshot(output_dir)
    with pytest.raises(FileExistsError):
        publisher.create_release(output_dir, source_dir=prepared_source)
    assert _snapshot(output_dir) == before


def test_nested_output_cannot_recursively_include_releases(prepared_source):
    output = prepared_source / "engine/custom-output"
    _write(output / "sentinel.txt", "keep nested output")
    first = publisher.create_release(output, source_dir=prepared_source)
    second = publisher.create_release(output, source_dir=prepared_source)
    assert first != second
    assert (output / "sentinel.txt").read_text() == "keep nested output"
    for release in (first, second):
        with zipfile.ZipFile(release / "Kyn_v9.0.0-dev_release.zip") as archive:
            assert set(archive.namelist()) == {f"Kyn_v9.0.0-dev/{name}" for name in PAYLOAD}


def test_zip_helper_filters_roots_and_does_not_include_itself(source_dir):
    target = source_dir / "engine/archive.zip"
    publisher.build_release_zip(source_dir, target, arc_prefix="bundle")
    with zipfile.ZipFile(target) as archive:
        assert set(archive.namelist()) == {f"bundle/{name}" for name in PAYLOAD}
        assert "bundle/engine/archive.zip" not in archive.namelist()


def test_zip_helper_defaults_to_engine_version(source_dir, tmp_path):
    target = tmp_path / "archive.zip"
    publisher.build_release_zip(source_dir, target)
    with zipfile.ZipFile(target) as archive:
        assert all(name.startswith("Kyn_v9.0.0-dev/") for name in archive.namelist())


def test_zip_helper_never_overwrites_existing_target(source_dir, tmp_path):
    target = tmp_path / "existing.zip"
    target.write_bytes(b"must survive")
    with pytest.raises(FileExistsError):
        publisher.build_release_zip(source_dir, target, arc_prefix="bundle")
    assert target.read_bytes() == b"must survive"


@pytest.mark.parametrize("prefix", ["", "/absolute", "../outside", "safe/../bad", "C:\\temp"])
def test_zip_helper_rejects_unsafe_archive_prefix(source_dir, tmp_path, prefix):
    target = tmp_path / "archive.zip"
    with pytest.raises(ValueError):
        publisher.build_release_zip(source_dir, target, arc_prefix=prefix)
    assert not target.exists()


def test_engine_version_is_read_without_changing_bridge(prepared_source, output_dir):
    package_path = prepared_source / "package.json"
    package = json.loads(package_path.read_text())
    package["version"] = "10.2.3-rc.1+build.2"
    package_path.write_text(json.dumps(package), encoding="utf-8")
    bridge_before = (prepared_source / "pyproject.toml").read_bytes()
    release = publisher.create_release(output_dir, source_dir=prepared_source)
    manifest = json.loads((release / "release.json").read_text(encoding="utf-8"))
    assert release.name.startswith("Kyn_v10.2.3-rc.1+build.2_")
    assert manifest["engine_version"] == "10.2.3-rc.1+build.2"
    assert manifest["bridge_version"] == "8.0.1"
    assert (prepared_source / "pyproject.toml").read_bytes() == bridge_before


@pytest.mark.parametrize("version", ["../9.0.0", "9.0.0/unsafe", None, {}])
def test_unsafe_engine_version_leaves_output_untouched(prepared_source, output_dir, version):
    package_path = prepared_source / "package.json"
    package = json.loads(package_path.read_text())
    package["version"] = version
    package_path.write_text(json.dumps(package), encoding="utf-8")
    before = _snapshot(output_dir)
    with pytest.raises(ValueError):
        publisher.create_release(output_dir, source_dir=prepared_source)
    assert _snapshot(output_dir) == before


def test_symlink_files_directories_and_cycles_are_excluded(prepared_source, tmp_path):
    private = tmp_path / "private"
    _write(private / "secret.txt", "private data")
    try:
        (prepared_source / "engine/linked.mjs").symlink_to(private / "secret.txt")
        (prepared_source / "demo_samples/linked").symlink_to(private, target_is_directory=True)
        (prepared_source / "engine/recursive").symlink_to(prepared_source, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Creating symlinks is not supported by this Windows account")
    release = publisher.create_release(tmp_path / "linked-output", source_dir=prepared_source)
    with zipfile.ZipFile(release / "Kyn_v9.0.0-dev_release.zip") as archive:
        assert set(archive.namelist()) == {f"Kyn_v9.0.0-dev/{name}" for name in PAYLOAD}
    assert not (release / "engine/linked.mjs").exists()
    assert not (release / "demo_samples/linked").exists()
    assert not (release / "engine/recursive").exists()


def test_link_filter_does_not_traverse_detected_links(prepared_source, output_dir, monkeypatch):
    _write(prepared_source / "engine/linked.mjs", "must not ship")
    _write(prepared_source / "demo_samples/linked/secret.txt", "must not ship")
    original = publisher._is_link
    monkeypatch.setattr(publisher, "_is_link", lambda path: path.name in {"linked.mjs", "linked"} or original(path))
    release = publisher.create_release(output_dir, source_dir=prepared_source)
    with zipfile.ZipFile(release / "Kyn_v9.0.0-dev_release.zip") as archive:
        assert set(archive.namelist()) == {f"Kyn_v9.0.0-dev/{name}" for name in PAYLOAD}


def test_fresh_bridge_is_checked_in_stage_without_rebuild(source_dir, output_dir, monkeypatch):
    calls = []
    before = _snapshot(source_dir)
    def run(command, **kwargs):
        calls.append(command)
        stage = kwargs["cwd"]
        assert stage.parent == output_dir and stage.name.startswith(".kyn-stage-")
        assert command[:3] == [sys.executable, "-B", str(stage / "scripts/build_single.py")]
        assert command[-2:] == ["--check", str(stage / "kyn_single.py")]
        assert kwargs["check"] is True
        assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
        assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8"
        assert "shell" not in kwargs
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(publisher.subprocess, "run", run)
    release = publisher.create_release(output_dir, source_dir=source_dir)
    assert len(calls) == 1
    assert (release / "kyn_single.py").read_bytes() == (source_dir / "kyn_single.py").read_bytes()
    assert _snapshot(source_dir) == before


@pytest.mark.parametrize("missing", [False, True])
def test_failed_bridge_check_builds_only_stage_then_rechecks(source_dir, output_dir, monkeypatch, missing):
    single = source_dir / "kyn_single.py"
    if missing:
        single.unlink()
    else:
        single.write_bytes(b"stale bridge")
    before = _snapshot(source_dir)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        stage = kwargs["cwd"]
        assert stage.parent == output_dir and stage.name.startswith(".kyn-stage-")
        target = stage / "kyn_single.py"
        assert command[-1] == str(target)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, command)
        if "--check" not in command:
            target.write_bytes(b"rebuilt bridge")
        else:
            assert target.read_bytes() == b"rebuilt bridge"
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(publisher.subprocess, "run", run)
    release = publisher.create_release(output_dir, source_dir=source_dir)
    assert len(calls) == 3
    assert _snapshot(source_dir) == before
    manifest = json.loads((release / "release.json").read_text(encoding="utf-8"))
    assert manifest["validation"]["bridge_rebuilt"] is True
    assert (release / "kyn_single.py").read_bytes() == b"rebuilt bridge"
    with zipfile.ZipFile(release / manifest["zip"]["file"]) as archive:
        assert archive.read("Kyn_v9.0.0-dev/kyn_single.py") == b"rebuilt bridge"


def test_unexpected_bridge_process_failure_does_not_rebuild(source_dir, tmp_path, monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(2, command)
    monkeypatch.setattr(publisher.subprocess, "run", run)
    target = tmp_path / "bridge.py"
    with pytest.raises(subprocess.CalledProcessError):
        publisher._prepare_bridge(source_dir, target)
    assert len(calls) == 1
    assert not target.exists()


def test_cli_output_override_and_cp1252_console_are_safe(tmp_path, monkeypatch):
    output = tmp_path / "Thành_Quả"
    calls = []
    def create(target):
        calls.append(target)
        return target / "release"
    monkeypatch.setattr(publisher, "create_release", create)
    stdout_bytes, stderr_bytes = io.BytesIO(), io.BytesIO()
    stdout = io.TextIOWrapper(stdout_bytes, encoding="cp1252")
    stderr = io.TextIOWrapper(stderr_bytes, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    assert publisher.publish(["--output", str(output)]) == 0
    stdout.flush()
    assert stdout.encoding == stderr.encoding == "utf-8"
    assert str(output).encode("utf-8") in stdout_bytes.getvalue()
    assert calls == [output]
    assert not output.exists()


def test_cli_failure_returns_one_without_publishing(tmp_path, monkeypatch, capsys):
    def fail(target):
        raise OSError("validation failed")
    monkeypatch.setattr(publisher, "create_release", fail)
    assert publisher.publish(["--output", str(tmp_path / "output")]) == 1
    assert "Publication failed: validation failed" in capsys.readouterr().err
    assert not (tmp_path / "output").exists()
