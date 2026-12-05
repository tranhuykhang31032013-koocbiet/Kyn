"""Kiểm tra artifact zipapp ``kyn_single_ml.pyz`` thực sự chứa ``kyn.ml``."""

from __future__ import annotations

import importlib.util
import io
import os
import pathlib
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _builder():
    spec = importlib.util.spec_from_file_location(
        "kyn_build_single_ml", ROOT / "scripts" / "build_single_ml.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_zipapp_contains_ml_and_runs_without_source_tree(tmp_path: pathlib.Path) -> None:
    payload = _builder()._build_bytes()
    assert payload.startswith(b"PK")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = set(archive.namelist())
        assert "__main__.py" in names
        assert "kyn/ml/tensor.py" in names
        assert "kyn/lexicon_data.json" in names
        assert "kyn/cli.py" in names

    archive_path = tmp_path / "kyn_single_ml.pyz"
    archive_path.write_bytes(payload)
    program = tmp_path / "demo.kyn"
    program.write_text(
        "from kyn.ml import Tensor, Linear, Adam\n"
        'in_ra("SUM", Tensor([[1.0, 2.0], [3.0, 4.0]]).sum())\n'
        'in_ra("PARAMS", Linear(2, 1).num_parameters())\n'
        'in_ra("ADAM", Adam(Linear(2, 1).parameters(), lr=0.01).__class__.__name__)\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(archive_path), str(program)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert result.returncode == 0, result.stderr
    assert "SUM Tensor(10.0, shape=())" in result.stdout
    assert "PARAMS 3" in result.stdout
    assert "ADAM Adam" in result.stdout


def test_zipapp_build_is_reproducible(tmp_path: pathlib.Path) -> None:
    builder = _builder()
    artifact = tmp_path / "kyn_single_ml.pyz"
    builder.build(artifact)
    builder.build(artifact, check=True)
    assert artifact.is_file()
    # Byte nén deflate phụ thuộc zlib nên so theo manifest từng tệp
    # (tên, thứ tự, mode, ngày cố định, SHA-256 nội dung), không so byte thô.
    checked = builder._manifest(artifact.read_bytes())
    fresh = builder._manifest(builder._build_bytes())
    assert builder._manifest_diff(checked, fresh) is None

    # create_system phải là 3 (Unix) trên mọi OS build để artifact đồng nhất.
    with zipfile.ZipFile(artifact) as archive:
        for info in archive.infolist():
            assert info.create_system == 3, info.filename
            assert info.date_time == (1980, 1, 1, 0, 0, 0)


def test_manifest_detects_tampering(tmp_path: pathlib.Path) -> None:
    builder = _builder()
    artifact = tmp_path / "kyn_single_ml.pyz"
    builder.build(artifact)
    checked = builder._manifest(artifact.read_bytes())
    tampered = builder._manifest(builder._build_bytes())
    base = list(tampered)
    base[1] = (base[1][0], base[1][1], base[1][2], "0" * 64)
    assert builder._manifest_diff(checked, base) is not None
