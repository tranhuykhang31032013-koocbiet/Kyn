"""Contract test cho OpenAI-compatible provider qua HTTP server cục bộ."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kyn.ml import LLMConfig, LLMError, OpenAICompatibleProvider


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: dict[str, object] = {}

    def log_message(self, *_args: object) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self) -> None:  # noqa: N802 - HTTP method name
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        self.state["last_request"] = {
            "path": self.path,
            "authorization": self.headers.get("Authorization"),
            "payload": payload,
        }
        if "/nonexistent" in self.path:
            self._send(404, b'{"error":"not found"}')
            return
        mode = self.state.get("mode", "complete")
        if mode == "retry" and not self.state.get("failed_once"):
            self.state["failed_once"] = True
            self._send(503, b'{"error":"busy"}')
            return
        if mode == "slow":
            time.sleep(0.25)
        if mode == "bad_json":
            self._send(200, b"not-json")
            return
        if mode == "bad_shape":
            self._send(200, b'{"choices":[]}')
            return
        if mode == "bad_sse":
            self._send(200, b"data: {not-json}\n", "text/event-stream")
            return
        if payload.get("stream"):
            body = (
                b'data: {"choices":[{"delta":{"content":"Xin "}}]}\n'
                b'data: {"choices":[{"delta":{"content":"ch\xc3\xa0o"}}]}\n'
                b'data: {"choices":[],"usage":{"total_tokens":2}}\n'
                b"data: [DONE]\n"
            )
            self._send(200, body, "text/event-stream")
            return
        body = json.dumps(
            {
                "choices": [
                    {"message": {"content": "Xin chào từ server"}},
                ]
            }
        ).encode("utf-8")
        self._send(200, body)


@pytest.fixture(scope="module")
def server() -> tuple[ThreadingHTTPServer, str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address[:2]
    try:
        yield httpd, f"http://{host}:{port}/v1"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def _config(base_url: str, **kwargs: object) -> LLMConfig:
    options: dict[str, object] = {"timeout": 1.0, "max_retries": 0}
    options.update(kwargs)
    return LLMConfig(
        provider="openai",
        model="contract-model",
        base_url=base_url,
        api_key_env="KYN_CONTRACT_KEY",
        **options,
    )


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KYN_CONTRACT_KEY", "contract-secret")
    _Handler.state.clear()


def test_complete_sends_auth_and_parses_content(server: tuple[ThreadingHTTPServer, str]) -> None:
    _, base_url = server
    provider = OpenAICompatibleProvider(_config(base_url), sleeper=lambda _: None)
    result = provider.complete(
        [{"role": "user", "content": "chào"}], temperature=0.2, max_tokens=16
    )
    assert result == "Xin chào từ server"
    request = _Handler.state["last_request"]
    assert request["path"].endswith("/chat/completions")
    assert request["authorization"] == "Bearer contract-secret"
    assert request["payload"]["temperature"] == 0.2
    assert request["payload"]["max_tokens"] == 16
    assert request["payload"]["stream"] is False


def test_stream_skips_usage_event_and_collects_deltas(
    server: tuple[ThreadingHTTPServer, str]
) -> None:
    _, base_url = server
    _Handler.state["mode"] = "stream"
    provider = OpenAICompatibleProvider(_config(base_url), sleeper=lambda _: None)
    assert "".join(provider.stream([{"role": "user", "content": "chào"}])) == "Xin chào"


def test_retry_is_bounded_and_eventually_succeeds(
    server: tuple[ThreadingHTTPServer, str]
) -> None:
    _, base_url = server
    _Handler.state["mode"] = "retry"
    delays: list[float] = []
    provider = OpenAICompatibleProvider(
        _config(base_url, max_retries=2),
        sleeper=delays.append,
    )
    assert provider.complete([{"role": "user", "content": "x"}]) == "Xin chào từ server"
    assert _Handler.state["failed_once"] is True
    assert len(delays) == 1
    assert 0 < delays[0] <= 8.1


def test_non_retryable_http_error_is_reported(
    server: tuple[ThreadingHTTPServer, str]
) -> None:
    _, base_url = server
    provider = OpenAICompatibleProvider(
        _config(base_url + "/nonexistent"), sleeper=lambda _: None
    )
    with pytest.raises(LLMError, match="HTTP 404"):
        provider.complete([{"role": "user", "content": "x"}])


def test_timeout_is_wrapped_as_llm_error(
    server: tuple[ThreadingHTTPServer, str]
) -> None:
    _, base_url = server
    _Handler.state["mode"] = "slow"
    provider = OpenAICompatibleProvider(
        _config(base_url, timeout=0.05, max_retries=0), sleeper=lambda _: None
    )
    with pytest.raises(LLMError, match="Lỗi mạng"):
        provider.complete([{"role": "user", "content": "x"}])


@pytest.mark.parametrize("mode", ["bad_json", "bad_shape"])
def test_malformed_responses_are_rejected(
    server: tuple[ThreadingHTTPServer, str], mode: str
) -> None:
    _, base_url = server
    _Handler.state["mode"] = mode
    provider = OpenAICompatibleProvider(_config(base_url), sleeper=lambda _: None)
    with pytest.raises(LLMError, match="cấu trúc chat completions"):
        provider.complete([{"role": "user", "content": "x"}])


def test_stream_rejects_malformed_sse(server: tuple[ThreadingHTTPServer, str]) -> None:
    _, base_url = server
    _Handler.state["mode"] = "bad_sse"
    provider = OpenAICompatibleProvider(_config(base_url), sleeper=lambda _: None)
    with pytest.raises(LLMError, match="JSON không hợp lệ"):
        list(provider.stream([{"role": "user", "content": "x"}]))
