"""
Kiểm thử Language Server Protocol của Kyn (`tests/test_v73_lsp.py`) — v1.0.0.

Bao phủ:
- Khung Content-Length, initialize/shutdown/exit, lỗi JSON-RPC.
- Chẩn đoán realtime, sửa đổi full và incremental, xóa chẩn đoán khi đóng.
- Completion theo tiền tố và sau dấu chấm.
- Hover ánh xạ Kyn → Python, document symbols, formatting.
- Chuyển đổi vị trí UTF-16 cho emoji.
"""

import io
import json
from typing import Any

from kyn.lsp import (
    JSONRPC_METHOD_NOT_FOUND,
    KynLSP,
    _offset_to_position,
    _position_to_offset,
)


def _khung(message: dict[str, Any]) -> bytes:
    payload = json.dumps(message, ensure_ascii=False).encode("utf-8")
    return f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload


def _đọc_khung(data: bytes) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    vị_trí = 0
    while vị_trí < len(data):
        kết_thúc = data.find(b"\r\n\r\n", vị_trí)
        if kết_thúc < 0:
            break
        header = data[vị_trí:kết_thúc].decode("ascii")
        length = 0
        for dòng in header.split("\r\n"):
            if dòng.lower().startswith("content-length:"):
                length = int(dòng.split(":", 1)[1].strip())
        start = kết_thúc + 4
        body = data[start:start + length]
        messages.append(json.loads(body.decode("utf-8")))
        vị_trí = start + length
    return messages


def _máy_chủ() -> tuple[KynLSP, io.BytesIO]:
    output = io.BytesIO()
    return KynLSP(io.BytesIO(), output), output


def _mở(server: KynLSP, text: str, uri: str = "file:///demo.kyn", version: int = 1) -> None:
    server.handle_message({
        "jsonrpc": "2.0",
        "method": "textDocument/didOpen",
        "params": {
            "textDocument": {"uri": uri, "text": text, "version": version}
        },
    })


def test_initialize_capabilities() -> None:
    server, _ = _máy_chủ()
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
    })
    assert response is not None
    result = response["result"]
    assert result["serverInfo"]["name"] == "Kyn Language Server"
    assert result["serverInfo"]["version"] == "1.0.1001"
    capabilities = result["capabilities"]
    assert capabilities["positionEncoding"] == "utf-16"
    assert capabilities["hoverProvider"] is True
    assert capabilities["documentSymbolProvider"] is True
    assert capabilities["textDocumentSync"]["change"] == 1


def test_did_open_publishes_lint_diagnostic() -> None:
    server, output = _máy_chủ()
    _mở(server, "x = 1\ntry:\n    pass\nexcept:\n    pass\n")
    messages = _đọc_khung(output.getvalue())
    chẩn_đoán = messages[-1]["params"]["diagnostics"]
    assert any(d["code"] == "E001" for d in chẩn_đoán)
    assert all(d["source"] == "kyn" for d in chẩn_đoán)


def test_did_change_full_text_clears_diagnostics() -> None:
    server, output = _máy_chủ()
    uri = "file:///demo.kyn"
    _mở(server, "try:\n    pass\nexcept:\n    pass\n")
    server.handle_message({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": {"uri": uri, "version": 2},
            "contentChanges": [{"text": "x = 1\n"}],
        },
    })
    messages = _đọc_khung(output.getvalue())
    assert messages[-1]["params"]["version"] == 2
    assert messages[-1]["params"]["diagnostics"] == []


def test_incremental_change_uses_utf16_range() -> None:
    server, _ = _máy_chủ()
    uri = "file:///demo.kyn"
    _mở(server, "x = 1\n")
    server.handle_message({
        "jsonrpc": "2.0",
        "method": "textDocument/didChange",
        "params": {
            "textDocument": {"uri": uri, "version": 2},
            "contentChanges": [{
                "range": {
                    "start": {"line": 0, "character": 0},
                    "end": {"line": 0, "character": 1},
                },
                "text": "y",
            }],
        },
    })
    assert server.documents[uri]["text"] == "y = 1\n"


def test_completion_by_prefix_and_after_dot() -> None:
    server, _ = _máy_chủ()
    uri = "file:///demo.kyn"
    _mở(server, "in_\n")
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 2, "method": "textDocument/completion",
        "params": {
            "textDocument": {"uri": uri},
            "position": {"line": 0, "character": 3},
        },
    })
    labels = {item["label"] for item in response["result"]["items"]}
    assert "in_ra" in labels

    _mở(server, "s = 'abc'.\n", version=2)
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 3, "method": "textDocument/completion",
        "params": {
            "textDocument": {"uri": uri},
            "position": {"line": 0, "character": 11},
        },
    })
    labels = {item["label"] for item in response["result"]["items"]}
    assert "nối" in labels


def test_hover_maps_vietnamese_keyword() -> None:
    server, _ = _máy_chủ()
    uri = "file:///demo.kyn"
    _mở(server, "in_ra(1)\n")
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 4, "method": "textDocument/hover",
        "params": {
            "textDocument": {"uri": uri},
            "position": {"line": 0, "character": 2},
        },
    })
    assert response is not None
    assert "print" in response["result"]["contents"]["value"]


def test_document_symbols_nested_class() -> None:
    server, _ = _máy_chủ()
    uri = "file:///demo.kyn"
    _mở(server, "hàm f(x):\n    trả về x\n\nlớp A:\n    hàm m(self):\n        trả về 1\n")
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 5, "method": "textDocument/documentSymbol",
        "params": {"textDocument": {"uri": uri}},
    })
    symbols = response["result"]
    assert [s["name"] for s in symbols] == ["f", "A"]
    assert symbols[1]["children"][0]["name"] == "m"
    assert symbols[1]["children"][0]["kind"] == 6


def test_formatting_returns_full_document_edit() -> None:
    server, _ = _máy_chủ()
    uri = "file:///demo.kyn"
    _mở(server, "x=1\n")
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 6, "method": "textDocument/formatting",
        "params": {"textDocument": {"uri": uri}, "options": {}},
    })
    edits = response["result"]
    assert len(edits) == 1
    assert edits[0]["newText"] == "x = 1\n"


def test_unknown_method_returns_jsonrpc_error() -> None:
    server, _ = _máy_chủ()
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 7, "method": "không/tồn_tại", "params": {},
    })
    assert response is not None
    assert response["error"]["code"] == JSONRPC_METHOD_NOT_FOUND


def test_exit_notification_stops_server() -> None:
    data = _khung({
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
    }) + _khung({"jsonrpc": "2.0", "method": "exit", "params": {}})
    output = io.BytesIO()
    server = KynLSP(io.BytesIO(data), output)
    assert server.serve_forever() == 0
    messages = _đọc_khung(output.getvalue())
    assert messages[0]["id"] == 1


def test_utf16_positions_handle_emoji() -> None:
    text = "x = '😀'\n"
    offset = _position_to_offset(text, {"line": 0, "character": 7})
    assert offset == 6
    assert _offset_to_position(text, offset)["character"] == 7


def test_single_file_bundle_supports_lsp(tmp_path) -> None:
    import pathlib
    import subprocess
    import sys

    root = pathlib.Path(__file__).resolve().parent.parent
    single = tmp_path / "kyn_single.py"
    subprocess.run(
        [sys.executable, str(root / "scripts" / "build_single.py"), str(single)],
        check=True,
        capture_output=True,
        timeout=30,
    )
    payload = _khung({
        "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
    }) + _khung({"jsonrpc": "2.0", "method": "exit", "params": {}})
    kết_quả = subprocess.run(
        [sys.executable, str(single), "lsp"],
        input=payload,
        capture_output=True,
        timeout=15,
    )
    assert kết_quả.returncode == 0, kết_quả.stderr.decode("utf-8", "replace")
    messages = _đọc_khung(kết_quả.stdout)
    assert messages[0]["result"]["serverInfo"]["version"] == "1.0.1001"
