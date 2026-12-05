# -*- coding: utf-8 -*-
"""Kiểm thử bảo mật Web IDE: token mỗi phiên + kiểm tra Host/Origin/Content-Type.

Tham chiếu nhiệm vụ release hardening mục 1: CSRF/DNS-rebinding từ trang web
bất kỳ không được chạy mã trên máy người dùng khi IDE đang mở.
"""

from __future__ import annotations

import http.client
import json
import re
import threading

import pytest

from kyn.web_server import start_web_ide

TOKEN_RE = re.compile(r'const KYN_TOKEN = "(?P<token>[^"]+)"')


def _request(port: int, method: str, path: str, headers: dict[str, str], body: bytes | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.putrequest(method, path, skip_host=True)
    for key, value in headers.items():
        conn.putheader(key, value)
    if body is not None:
        conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, dict(resp.getheaders()), data


@pytest.fixture(scope="module")
def ide():
    server = start_web_ide(port=0, open_browser=False)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Lấy token từ HTML của GET / như trình duyệt thật
    status, _, data = _request(port, "GET", "/", {"Host": f"127.0.0.1:{port}"})
    assert status == 200
    html = data.decode("utf-8")
    match = TOKEN_RE.search(html)
    assert match, "GET / phải chèn token mỗi phiên vào HTML"
    yield {"server": server, "port": port, "token": match.group("token")}
    server.shutdown()


def _valid_headers(ide, **extra):
    headers = {
        "Host": f"127.0.0.1:{ide['port']}",
        "Content-Type": "application/json",
        "X-Kyn-Token": ide["token"],
    }
    headers.update(extra)
    return headers


def _code(marker) -> bytes:
    text = f"open('{marker.as_posix()}', 'w', encoding='utf-8').write('pwned')"
    return json.dumps({"code": text}).encode("utf-8")


def test_no_token_403(ide, tmp_path):
    marker = tmp_path / "pwned.txt"
    headers = {
        "Host": f"127.0.0.1:{ide['port']}",
        "Content-Type": "application/json",
    }
    status, _, _ = _request(ide["port"], "POST", "/api/run", headers, _code(marker))
    assert status == 403
    assert not marker.exists()


def test_wrong_token_403(ide, tmp_path):
    marker = tmp_path / "pwned.txt"
    headers = _valid_headers(ide, **{"X-Kyn-Token": "sai-token"})
    status, _, _ = _request(ide["port"], "POST", "/api/run", headers, _code(marker))
    assert status == 403
    assert not marker.exists()


def test_bad_origin_403(ide, tmp_path):
    marker = tmp_path / "pwned.txt"
    headers = _valid_headers(ide, Origin="http://evil.example")
    status, _, _ = _request(ide["port"], "POST", "/api/run", headers, _code(marker))
    assert status == 403
    assert not marker.exists()


def test_bad_host_403(ide, tmp_path):
    marker = tmp_path / "pwned.txt"
    headers = _valid_headers(ide, Host="evil.example")
    status, _, _ = _request(ide["port"], "POST", "/api/run", headers, _code(marker))
    assert status == 403
    assert not marker.exists()


def test_text_plain_415(ide, tmp_path):
    marker = tmp_path / "pwned.txt"
    headers = _valid_headers(ide, **{"Content-Type": "text/plain"})
    status, _, _ = _request(ide["port"], "POST", "/api/run", headers, _code(marker))
    assert status == 415
    assert not marker.exists()


def test_get_bad_origin_403(ide):
    headers = {"Host": f"127.0.0.1:{ide['port']}", "Origin": "http://evil.example"}
    status, _, _ = _request(ide["port"], "GET", "/", headers)
    assert status == 403


def test_get_index_security_headers(ide):
    status, headers, data = _request(
        ide["port"], "GET", "/", {"Host": f"127.0.0.1:{ide['port']}"}
    )
    assert status == 200
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("Cache-Control") == "no-store"
    assert headers.get("X-Frame-Options") == "DENY"
    html = data.decode("utf-8")
    assert "__KYN_TOKEN__" not in html


def test_valid_run_200(ide, tmp_path):
    marker = tmp_path / "pwned.txt"
    status, headers, data = _request(
        ide["port"], "POST", "/api/run", _valid_headers(ide), _code(marker)
    )
    assert status == 200
    assert marker.exists()
    payload = json.loads(data.decode("utf-8"))
    assert payload["success"] is True
    for key in headers:
        assert not key.lower().startswith("access-control-allow")


def test_format_requires_token(ide):
    headers = {
        "Host": f"127.0.0.1:{ide['port']}",
        "Content-Type": "application/json",
    }
    body = json.dumps({"code": "in_ra('x')"}).encode("utf-8")
    status, _, _ = _request(ide["port"], "POST", "/api/format", headers, body)
    assert status == 403


def test_run_timeout_infinite_loop_504_then_server_alive(ide, monkeypatch):
    import kyn.web_server as web_server

    monkeypatch.setattr(web_server, "_IDE_RUN_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(web_server, "_IDE_RUN_GRACE_SECONDS", 5.0)
    loop_body = json.dumps({"code": "trong khi Đúng:\n    bỏ qua\n"}).encode("utf-8")
    status, _, data = _request(ide["port"], "POST", "/api/run", _valid_headers(ide), loop_body)
    assert status == 504
    payload = json.loads(data.decode("utf-8"))
    assert payload["success"] is False
    # Server không chết: request bình thường vẫn chạy được sau timeout.
    ok_body = json.dumps({"code": "in_ra(6 * 7)\n"}).encode("utf-8")
    status, _, data = _request(ide["port"], "POST", "/api/run", _valid_headers(ide), ok_body)
    assert status == 200
    payload = json.loads(data.decode("utf-8"))
    assert payload["success"] is True
    assert "42" in payload["output"]


def test_run_payload_limit_413(ide):
    body = json.dumps({"code": "x = '" + "A" * 2_000_000 + "'\n"}).encode("utf-8")
    status, _, _ = _request(ide["port"], "POST", "/api/run", _valid_headers(ide), body)
    assert status == 413
