"""Focused regressions for the legacy Python bridge CLI and single-file builder."""

import os
import pathlib
import subprocess
import sys

from kyn import cli
from kyn.transpiler import SourceMap

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
BUILD_SCRIPT = ROOT_DIR / "scripts" / "build_single.py"


def _run_python(*arguments: str, cwd: pathlib.Path = ROOT_DIR) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "cp1252"
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


def _source_arguments(tmp_path: pathlib.Path, mode: str, source: str) -> list[str]:
    if mode == "command":
        return ["-c", source]
    script = tmp_path / "script.kyn"
    script.write_text(source, encoding="utf-8")
    return [str(script)]


def _unexpected_execution(*args, **kwargs):
    raise AssertionError("Check/compile-only mode must not execute or start profiling")


def test_build_single_cli_utf8_build_and_check(tmp_path: pathlib.Path) -> None:
    target = tmp_path / "độc_lập.py"
    built = _run_python(str(BUILD_SCRIPT), str(target), cwd=tmp_path)
    assert built.returncode == 0, built.stderr
    assert "Đã đóng gói thành công" in built.stdout
    original = target.read_bytes()
    assert b"\r\n" not in original
    checked = _run_python(str(BUILD_SCRIPT), "--check", str(target), cwd=tmp_path)
    assert checked.returncode == 0, checked.stderr
    assert "khớp nội dung sinh ra" in checked.stdout
    assert target.read_bytes() == original
    assert not (tmp_path / "--check").exists()


def test_build_single_cli_utf8_check_rejects_stale_and_missing(tmp_path: pathlib.Path) -> None:
    stale = tmp_path / "stale.py"
    stale.write_text("# stale artifact\n", encoding="utf-8")
    original = stale.read_bytes()
    checked = _run_python(str(BUILD_SCRIPT), "--check", str(stale), cwd=tmp_path)
    assert checked.returncode == 1, checked.stderr
    assert "LỖI" in checked.stderr and "KHÔNG khớp" in checked.stderr
    assert "UnicodeEncodeError" not in checked.stderr
    assert stale.read_bytes() == original
    missing = tmp_path / "missing.py"
    checked = _run_python(str(BUILD_SCRIPT), "--check", str(missing), cwd=tmp_path)
    assert checked.returncode == 1, checked.stderr
    assert "Chưa có tệp" in checked.stderr
    assert not missing.exists()
    assert not (tmp_path / "--check").exists()


def test_build_single_cli_utf8_help() -> None:
    result = _run_python(str(BUILD_SCRIPT), "--help")
    assert result.returncode == 0, result.stderr
    assert "Đóng gói package" in result.stdout


def test_public_bridge_apis_preserve_custom_globals_and_stdout(capsys) -> None:
    source = 'events.append(6 * 7)\nin("xin chào")\n'
    env = {"events": []}
    result = cli.check_kyn_source(source, filename="<bridge>")
    assert len(result) == 5
    ok, translated, source_map, warnings, error = result
    assert ok and translated is not None and error is None
    assert isinstance(source_map, SourceMap) and isinstance(warnings, list)
    assert env == {"events": []}
    assert capsys.readouterr().out == ""
    assert cli.execute_kyn_source(source, filename="<bridge>", custom_globals=env, use_cache=False)
    assert env["events"] == [42]
    assert env["__file__"] == "<bridge>"
    assert capsys.readouterr().out == "xin chào\n"


def test_cli_check_command_never_executes(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)
    monkeypatch.setattr(cli, "KynProfiler", _unexpected_execution)
    source = 'in("RAN_SOURCE")\n1 / 0\n'
    for flags in (
        ["--check"],
        ["--check", "--strict"],
        ["--check", "--profile", "--optimize", "--no-cache", "--no-python-fixes"],
    ):
        assert cli.main(["-c", source, *flags]) == 0
        captured = capsys.readouterr()
        assert "[OK]" in captured.out
        assert "RAN_SOURCE" not in captured.out
        assert captured.err == ""


def test_cli_strict_check_warnings_match_file(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)
    monkeypatch.setattr(cli, "KynProfiler", _unexpected_execution)
    source = 'value = 1,\nin("RAN_SOURCE")\n'
    for mode in ("command", "file"):
        for flags, expected in ((["--check"], 0), (["--check", "--strict", "--profile"], 2)):
            assert cli.main([*_source_arguments(tmp_path, mode, source), *flags]) == expected
            captured = capsys.readouterr()
            assert "CẢNH BÁO KIỂM TRA Kyn" in captured.err
            assert "RAN_SOURCE" not in captured.out
            assert ("NGHIÊM NGẶT THẤT BẠI" in captured.err) == (expected == 2)


def test_cli_check_no_python_fixes_matches_file(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)
    source = "try:\n    1 / 0\nexcept:\n    caught = True\n"
    for mode in ("command", "file"):
        arguments = _source_arguments(tmp_path, mode, source)
        assert cli.main([*arguments, "--check", "--strict"]) == 2
        assert "except:" in capsys.readouterr().err
        assert cli.main([*arguments, "--check", "--strict", "--no-python-fixes"]) == 0
        assert capsys.readouterr().err == ""


def test_cli_show_python_check_matches_file(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)
    source = 'in("RAN_SOURCE")\n'
    for mode in ("command", "file"):
        assert cli.main([*_source_arguments(tmp_path, mode, source), "--show-python", "--check"]) == 0
        captured = capsys.readouterr()
        assert captured.out.count('print("RAN_SOURCE")') == 1
        assert "RAN_SOURCE" not in captured.out.splitlines()
        assert "[OK]" in captured.out
        assert captured.err == ""


def test_cli_compile_out_never_executes(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)
    monkeypatch.setattr(cli, "KynProfiler", _unexpected_execution)
    source = 'in("RAN_SOURCE")\n'
    translated = cli.check_kyn_source(source, fix_python=False)[1]
    for mode in ("command", "file"):
        for flags in ([], ["--check"], ["--profile"], ["--check", "--profile", "--strict"]):
            target = tmp_path / f"compiled_{mode}.py"
            assert cli.main([
                *_source_arguments(tmp_path, mode, source),
                "--compile-out", str(target), "--show-python", "--no-python-fixes",
                "--optimize", "--no-cache", *flags,
            ]) == 0
            assert target.read_text(encoding="utf-8") == translated
            captured = capsys.readouterr()
            assert "Đã biên dịch thành công" in captured.out
            assert "RAN_SOURCE" not in captured.out.splitlines()
            assert ("[OK]" in captured.out) == ("--check" in flags)
            assert captured.err == ""
    assert not list(tmp_path.glob(".kyn_out_*.tmp"))


def test_cli_compile_out_strict_check_writes_but_never_runs(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)
    monkeypatch.setattr(cli, "KynProfiler", _unexpected_execution)
    source = "value = 1,\n"
    for mode in ("command", "file"):
        target = tmp_path / f"strict_{mode}.py"
        assert cli.main([
            *_source_arguments(tmp_path, mode, source),
            "--compile-out", str(target), "--check", "--strict", "--profile",
        ]) == 2
        assert target.read_text(encoding="utf-8") == cli.check_kyn_source(source)[1]
        assert "NGHIÊM NGẶT THẤT BẠI" in capsys.readouterr().err


def test_cli_invalid_source_returns_one_and_preserves_compile_out(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)
    monkeypatch.setattr(cli, "KynProfiler", _unexpected_execution)
    source = "nếu x == :\n    bỏ qua\n"
    target = tmp_path / "existing.py"
    target.write_text("# original\n", encoding="utf-8")
    for mode in ("command", "file"):
        for flags in ([], ["--check"], ["--show-python"], ["--profile"], ["--compile-out", str(target)]):
            assert cli.main([*_source_arguments(tmp_path, mode, source), *flags]) == 1
            captured = capsys.readouterr()
            assert "SyntaxError" in captured.err
            assert "[OK]" not in captured.out
            assert target.read_text(encoding="utf-8") == "# original\n"


def test_cli_compile_out_write_failure_returns_one(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "execute_kyn_source", _unexpected_execution)

    def deny_write(*args, **kwargs):
        raise PermissionError("read-only destination")

    monkeypatch.setattr(cli, "_atomic_write_file", deny_write)
    for mode in ("command", "file"):
        assert cli.main([
            *_source_arguments(tmp_path, mode, "value = 1\n"),
            "--compile-out", str(tmp_path / "denied.py"),
        ]) == 1
        assert "read-only destination" in capsys.readouterr().err


def test_cli_execution_forwards_flags_and_preserves_stdout(tmp_path, monkeypatch, capsys) -> None:
    execute = cli.execute_kyn_source
    check = cli.check_kyn_source
    calls = []
    checks = []
    env = {}

    def record_execute(source, **kwargs):
        calls.append(kwargs)
        return execute(source, custom_globals=env, **kwargs)

    def record_check(source, **kwargs):
        checks.append(kwargs)
        return check(source, **kwargs)

    monkeypatch.setattr(cli, "execute_kyn_source", record_execute)
    monkeypatch.setattr(cli, "check_kyn_source", record_check)
    source = 'result = 6 * 7\nin("EXECUTED")\n'
    for mode in ("command", "file"):
        for flags in ([], ["--no-cache"], ["--optimize", "--no-cache", "--no-python-fixes", "--show-python"]):
            env.clear()
            arguments = _source_arguments(tmp_path, mode, source)
            assert cli.main([*arguments, *flags]) == 0
            expected_filename = "<string>" if mode == "command" else arguments[0]
            assert calls[-1] == {
                "filename": expected_filename,
                "show_warnings": True,
                "fix_python": "--no-python-fixes" not in flags,
                "optimize": "--optimize" in flags,
                "use_cache": "--no-cache" not in flags,
            }
            assert checks[-1]["fix_python"] == ("--no-python-fixes" not in flags)
            assert env["result"] == 42
            captured = capsys.readouterr()
            assert captured.out.splitlines().count("EXECUTED") == 1
            assert ('print("EXECUTED")' in captured.out) == ("--show-python" in flags)


def test_cli_profile_forwards_flags_and_always_stops(tmp_path, monkeypatch, capsys) -> None:
    events = []

    class FakeProfiler:
        def bắt_đầu(self):
            events.append("start")

        def dừng(self):
            events.append("stop")
            return "PROFILE_REPORT"

    monkeypatch.setattr(cli, "KynProfiler", FakeProfiler)
    for mode in ("command", "file"):
        for run_ok in (True, False):
            events.clear()

            def execute(source, **kwargs):
                events.append("execute")
                assert kwargs["fix_python"] is False
                assert kwargs["optimize"] is True
                assert kwargs["use_cache"] is False
                return run_ok

            monkeypatch.setattr(cli, "execute_kyn_source", execute)
            assert cli.main([
                *_source_arguments(tmp_path, mode, "value = 1\n"),
                "--profile", "--optimize", "--no-cache", "--no-python-fixes",
            ]) == (0 if run_ok else 1)
            assert events == ["start", "execute", "stop"]
            assert capsys.readouterr().out.count("PROFILE_REPORT") == 1


def test_cli_explicit_empty_command_is_not_repl(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "KynSmartREPL", _unexpected_execution)
    for option in ("-c", "--command"):
        assert cli.main([option, "", "--no-cache"]) == 0
        assert capsys.readouterr().out == ""
        assert cli.main([option, "", "--check", "--strict"]) == 0
        assert "[OK]" in capsys.readouterr().out
        target = tmp_path / "empty.py"
        assert cli.main([option, "", "--compile-out", str(target)]) == 0
        assert target.read_text(encoding="utf-8") == ""
        capsys.readouterr()
    assert cli.main(["-c", "", str(tmp_path / "does_not_exist.kyn")]) == 0


def test_cli_subprocess_utf8_command_and_error_exit_codes(tmp_path) -> None:
    result = _run_python("-m", "kyn", "-c", 'in("xin chào")', "--no-cache")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "xin chào\n"
    for source, error in (("nếu x == :", "SyntaxError"), ("1 / 0", "ZeroDivisionError")):
        result = _run_python("-m", "kyn", "-c", source, "--no-cache")
        assert result.returncode == 1, result.stderr
        assert error in result.stderr
        assert "UnicodeEncodeError" not in result.stderr
    marker = tmp_path / "ran.txt"
    source = f"mở tập tin({str(marker)!r}, 'w').close()\nin('RAN_SOURCE')\n"
    result = _run_python("-m", "kyn", "-c", source, "--check", "--profile")
    assert result.returncode == 0, result.stderr
    assert "[OK]" in result.stdout and "RAN_SOURCE" not in result.stdout
    assert not marker.exists()



def test_python_cli_short_flags_and_aliases(capsys) -> None:
    from kyn.cli import main as kyn_main

    assert kyn_main(["-s", "-O", "-c", "print(21 * 2)"]) == 0
    captured = capsys.readouterr()
    assert "42" in captured.out
    assert kyn_main(["v"]) == 0
