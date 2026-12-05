"""Đặc tả (characterization) cho `kyn.cli.main` — khóa hành vi trước khi refactor.

Mỗi test ghi lại hành vi quan sát được của CLI hiện tại: mã thoát, stdout/stderr,
hiệu ứng tệp. Việc refactor (tách subcommand) KHÔNG được làm thay đổi các hành vi này.
"""

import json
import pathlib

from kyn import cli
from kyn._version import BRIDGE_VERSION

# ── Trợ giúp ────────────────────────────────────────────────────────────────

def _readme_capture(monkeypatch, capsys):
    """Hứng stdout/stderr vào capsys mặc định của pytest (capsys fixture)."""
    return capsys


# ── Intercept --help / --version ────────────────────────────────────────────

def test_main_help_returns_zero(capsys) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "info" in out and "repl" in out


def test_main_help_dash_h(capsys) -> None:
    assert cli.main(["-h"]) == 0
    assert capsys.readouterr().out != ""


def test_main_version(capsys) -> None:
    assert cli.main(["--version"]) == 0
    out = capsys.readouterr().out
    assert f"Kyn v{BRIDGE_VERSION}" in out


# ── Subcommand: usage/help guard ────────────────────────────────────────────

def test_main_subcommand_help_guard(capsys) -> None:
    assert cli.main(["lint", "--help"]) == 0
    err = capsys.readouterr().err
    assert "kyn lint" in err


def test_main_to_py_missing_arg(capsys) -> None:
    assert cli.main(["to-py"]) == 1
    assert "to-py" in capsys.readouterr().err


def test_main_to_py_missing_file(capsys) -> None:
    assert cli.main(["to-py", "không_tồn_tại.kyn"]) == 1
    assert "Không tìm thấy" in capsys.readouterr().err


def test_main_to_py_compiles_file(tmp_path: pathlib.Path, capsys) -> None:
    src = tmp_path / "a.kyn"
    src.write_text('in_ra("xin chào")\n', encoding="utf-8")
    assert cli.main(["to-py", str(src)]) == 0
    out = capsys.readouterr().out
    assert "print" in out


def test_main_to_py_output_file(tmp_path: pathlib.Path, capsys) -> None:
    src = tmp_path / "a.kyn"
    src.write_text('in_ra("xin")\n', encoding="utf-8")
    out_py = tmp_path / "a.py"
    assert cli.main(["to-py", str(src), "-o", str(out_py)]) == 0
    assert out_py.is_file() and "print" in out_py.read_text(encoding="utf-8")


def test_main_fmt_missing_arg(capsys) -> None:
    assert cli.main(["fmt"]) == 1
    assert "fmt" in capsys.readouterr().err


def test_main_lint_missing_arg(capsys) -> None:
    assert cli.main(["lint"]) == 1
    assert "lint" in capsys.readouterr().err


def test_main_to_vn_missing_arg(capsys) -> None:
    assert cli.main(["to-vn"]) == 1
    assert "to-vn" in capsys.readouterr().err


def test_main_to_html_missing_arg(capsys) -> None:
    assert cli.main(["to-html"]) == 1
    assert "to-html" in capsys.readouterr().err


# ── Subcommand: info / doctor / bench (json) ─────────────────────────────────

def test_main_info_plain(capsys) -> None:
    assert cli.main(["info"]) == 0
    assert capsys.readouterr().out != ""


def test_main_doctor_json(capsys) -> None:
    assert cli.main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)


def test_main_bench_json(capsys) -> None:
    assert cli.main(["bench", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)


# ── Subcommand: repl / lsp (dispatch, patch runtime) ─────────────────────────

def test_main_repl_dispatch(monkeypatch, capsys) -> None:
    calls = []

    class FakeRepl:
        def run_interactive(self):
            calls.append("repl")
            return 0

    monkeypatch.setattr(cli, "KynSmartREPL", FakeRepl)
    assert cli.main(["repl"]) == 0
    assert calls == ["repl"]


def test_main_lsp_dispatch(monkeypatch) -> None:
    import kyn.lsp

    calls = []

    def fake_start_lsp_server():
        calls.append("lsp")
        return 0

    monkeypatch.setattr(kyn.lsp, "start_lsp_server", fake_start_lsp_server)
    assert cli.main(["lsp"]) == 0
    assert calls == ["lsp"]


# ── Subcommand: ide (patch web server) ──────────────────────────────────────

def test_main_ide_default_port(monkeypatch) -> None:
    import kyn.web_server

    ports = []

    class FakeServer:
        def serve_forever(self):
            return None

    monkeypatch.setattr(
        kyn.web_server, "start_web_ide", lambda port=7890: ports.append(port) or FakeServer()
    )
    assert cli.main(["ide"]) == 0
    assert ports == [7890]


def test_main_ide_numeric_port(monkeypatch) -> None:
    import kyn.web_server

    ports = []

    class FakeServer:
        def serve_forever(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(
        kyn.web_server, "start_web_ide", lambda port=7890: ports.append(port) or FakeServer()
    )
    assert cli.main(["ide", "9999"]) == 0
    assert ports == [9999]


def test_main_ide_non_numeric_port(monkeypatch) -> None:
    import kyn.web_server

    ports = []

    class FakeServer:
        def serve_forever(self):
            return None

    monkeypatch.setattr(
        kyn.web_server, "start_web_ide", lambda port=7890: ports.append(port) or FakeServer()
    )
    assert cli.main(["ide", "không_phải_số"]) == 0
    assert ports == [7890]


# ── Subcommand: init (patch scaffold) ───────────────────────────────────────

def test_main_init_dispatch(monkeypatch) -> None:
    calls = []

    def fake_init(target):
        calls.append(target)
        return 0

    monkeypatch.setattr(cli, "init_project", fake_init)
    assert cli.main(["init", "myproj"]) == 0
    assert calls == ["myproj"]
    calls.clear()
    assert cli.main(["init"]) == 0
    assert calls == [None]


# ── Subcommand: cache ───────────────────────────────────────────────────────

def test_main_clear_cache(monkeypatch, capsys) -> None:
    calls = []

    def fake_clear():
        calls.append("clear")
        return 3

    monkeypatch.setattr(cli.DEFAULT_CACHE_MANAGER, "clear_cache", fake_clear)
    assert cli.main(["clear-cache"]) == 0
    assert calls == ["clear"]
    assert "Đã xóa 3 tệp" in capsys.readouterr().out


def test_main_cache_stats(monkeypatch) -> None:
    calls = []

    def fake_cache(action, args):
        calls.append((action, args))
        return 0

    monkeypatch.setattr(cli, "_cmd_cache", fake_cache)
    assert cli.main(["cache-stats", "x"]) == 0
    assert calls == [("stats", ["x"])]
    assert cli.main(["cache-prune"]) == 0
    assert calls[-1] == ("prune", [])


# ── Argparse path: command flag / file ──────────────────────────────────────

def test_main_command_check_ok(capsys) -> None:
    assert cli.main(["-c", 'in_ra("xin")', "--check"]) == 0
    assert "[OK]" in capsys.readouterr().out


def test_main_command_check_syntax_error(capsys) -> None:
    assert cli.main(["-c", "hàm ( sai cú pháp", "--check"]) == 1


def test_main_file_check_ok(tmp_path: pathlib.Path, capsys) -> None:
    src = tmp_path / "ok.kyn"
    src.write_text('in_ra("hi")\n', encoding="utf-8")
    assert cli.main([str(src), "--check"]) == 0
    assert "[OK]" in capsys.readouterr().out


def test_main_file_not_found(capsys) -> None:
    assert cli.main(["missing.kyn"]) == 1
    assert "Không tìm thấy" in capsys.readouterr().err


def test_main_no_args_uses_repl(monkeypatch) -> None:
    calls = []

    class FakeRepl:
        def run_interactive(self):
            calls.append("repl")
            return 0

    monkeypatch.setattr(cli, "KynSmartREPL", FakeRepl)
    assert cli.main([]) == 0
    assert calls == ["repl"]


def test_main_check_without_file_errors(capsys) -> None:
    assert cli.main(["--check"]) == 1
    assert "--check" in capsys.readouterr().err


def test_main_version_flag_after_parse(capsys) -> None:
    assert cli.main(["-c", "", "--version"]) == 0
    out = capsys.readouterr().out
    assert f"Kyn v{BRIDGE_VERSION}" in out


def test_main_unknown_subcommand_falls_to_file_error(capsys) -> None:
    """Tên lạ → đường argparse → coi như đường dẫn tệp không tồn tại."""
    assert cli.main(["lệnh_lạ_xyz"]) == 1
    assert "Không tìm thấy" in capsys.readouterr().err
