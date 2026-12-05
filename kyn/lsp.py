"""
Máy chủ Ngôn ngữ Kyn — Language Server Protocol thuần thư viện chuẩn
(`kyn/lsp.py`) — Kyn 1.0.0.

Tính năng:
- Giao thức JSON-RPC 2.0 qua stdio với khung `Content-Length` chuẩn LSP.
- Đồng bộ tài liệu kiểu Full (`textDocument/didOpen`, `didChange`, `didSave`,
  `didClose`) và áp dụng được cả thay đổi tăng dần nếu client gửi `range`.
- Chẩn đoán thời gian thực từ `KynLinter` (lỗi cú pháp, bẫy ngữ nghĩa,
  an ninh, phong cách) với vị trí UTF-16 đúng chuẩn LSP.
- Gợi ý hoàn thành (completion) theo tiền tố tiếng Việt/Python, có nhận biết
  ngữ cảnh sau dấu chấm.
- Hover hiển thị ánh xạ `Kyn → Python` và mô tả builtin.
- Document symbols cho hàm/lớp/phương thức từ AST đã dịch.
- Format toàn tài liệu bằng `KynFormatter`.

Chạy:
    kyn lsp
    python -m kyn lsp

Không in bất kỳ log nào ra stdout; stdout chỉ dành cho giao thức.
"""

from __future__ import annotations

import ast
import builtins
import json
import sys
import threading
from collections.abc import Sequence
from typing import Any, BinaryIO

from ._version import BRIDGE_VERSION
from .formatter import KynFormatter
from .lexicon import BASE_VIETNAMESE_DICTIONARY, DOT_METHOD_DICTIONARY
from .linter import CẢNH_BÁO, GỢI_Ý, LỖI, ChẩnĐoán, KynLinter
from .transpiler import DEFAULT_TRANSPILER

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)
LSP_VERSION = BRIDGE_VERSION

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

_TEXT_DOCUMENT_SYNC_FULL = 1
_SEVERITY = {LỖI: 1, CẢNH_BÁO: 2, GỢI_Ý: 3}

# Từ khóa hay dùng để gợi ý khi ô hoàn thành đang trống.
_GỢI_Ý_NHANH = (
    "nếu", "nếu không", "nếu không phải", "còn nếu", "trong khi", "lặp với",
    "hàm", "lớp", "trả về", "in_ra", "in ra", "Đúng", "Sai", "không có",
    "thử", "ngoại trừ", "cuối cùng", "với", "như", "từ", "nhập", "xuất",
    "phạm vi", "danh_sách", "từ_điển", "bộ", "độ dài",
)

# Phương thức dấu chấm hay dùng khi hoàn thành ngay sau `đối_tượng.`.
_GỢI_Ý_DOT = (
    "độ dài", "nối", "tách", "thay_thế", "viết_hoa", "viết_thường",
    "bắt_đầu_bằng", "kết_thúc_bằng", "tìm", "đếm", "sắp_xếp", "đảo_ngược",
    "thêm", "xóa", "lấy", "cập_nhật", "khóa", "giá_trị", "các_khóa", "nối",
)


class LSPProtocolError(Exception):
    """Lỗi giao thức LSP có mã JSON-RPC tương ứng."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _utf16_len(text: str) -> int:
    """Độ dài chuỗi theo đơn vị UTF-16 (LSP dùng UTF-16 mặc định)."""
    return len(text.encode("utf-16-le")) // 2


def _char_to_utf16(line_text: str, char_index: int) -> int:
    """Đổi chỉ số ký tự Python (code point) sang cột UTF-16."""
    char_index = max(0, min(int(char_index), len(line_text)))
    return _utf16_len(line_text[:char_index])


def _line_start_offsets(text: str) -> list[int]:
    """Trả về offset bắt đầu của từng dòng (0-based)."""
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n":
            starts.append(index + 1)
    return starts


def _position_to_offset(text: str, position: dict[str, Any]) -> int:
    """Đổi vị trí LSP (line/character UTF-16) sang offset Python."""
    line = int(position.get("line", 0) or 0)
    character = int(position.get("character", 0) or 0)
    starts = _line_start_offsets(text)
    if line < 0:
        return 0
    if line >= len(starts):
        return len(text)
    line_start = starts[line]
    line_end = starts[line + 1] if line + 1 < len(starts) else len(text)
    line_text = text[line_start:line_end].rstrip("\r\n")
    # Duyệt theo đơn vị UTF-16 để hỗ trợ emoji và ký tự ngoài BMP.
    units = 0
    index = 0
    while index < len(line_text) and units < character:
        units += 2 if ord(line_text[index]) > 0xFFFF else 1
        index += 1
    return line_start + index


def _offset_to_position(text: str, offset: int) -> dict[str, int]:
    """Đổi offset Python sang vị trí LSP (UTF-16)."""
    offset = max(0, min(int(offset), len(text)))
    line = text.count("\n", 0, offset)
    line_start = text.rfind("\n", 0, offset) + 1
    return {
        "line": line,
        "character": _utf16_len(text[line_start:offset]),
    }


def _offset_for_line_col(text: str, line: int, col: int) -> int:
    """Đổi (dòng 0-based, cột ký tự 0-based) sang offset."""
    starts = _line_start_offsets(text)
    if not starts:
        return 0
    line = max(0, min(line, len(starts) - 1))
    line_start = starts[line]
    line_end = starts[line + 1] if line + 1 < len(starts) else len(text)
    line_text = text[line_start:line_end].rstrip("\r\n")
    return line_start + max(0, min(col, len(line_text)))


def _word_at(text: str, offset: int) -> tuple[int, int, str]:
    """Lấy từ chứa offset (hỗ trợ chữ Việt và dấu gạch dưới)."""
    if not text:
        return 0, 0, ""
    offset = max(0, min(offset, len(text)))
    start = offset
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        start -= 1
    end = offset
    while end < len(text) and (text[end].isalnum() or text[end] == "_"):
        end += 1
    return start, end, text[start:end]


def _first_line_doc(value: Any) -> str:
    """Lấy một dòng mô tả ngắn từ docstring/builtin."""
    doc = getattr(value, "__doc__", None)
    if not doc:
        return ""
    for line in str(doc).splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


class KynLSP:
    """Máy chủ LSP cho Kyn, có thể dùng trực tiếp trong test với stream giả."""

    def __init__(
        self,
        reader: BinaryIO,
        writer: BinaryIO,
        *,
        linter: KynLinter | None = None,
        formatter: KynFormatter | None = None,
    ) -> None:
        self.reader = reader
        self.writer = writer
        self.linter = linter or KynLinter()
        self.formatter = formatter or KynFormatter()
        self.documents: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._exit = False
        self._shutdown = False

    # ── Giao thức ─────────────────────────────────────────────────────

    def _read_headers(self) -> dict[str, str]:
        """Đọc phần header ASCII cho đến dòng trống."""
        headers: dict[str, str] = {}
        while True:
            line = self.reader.readline()
            if not line:
                return {}
            if line in (b"\r\n", b"\n"):
                return headers
            try:
                text = line.decode("ascii").strip()
                key, value = text.split(":", 1)
            except (UnicodeDecodeError, ValueError):
                raise LSPProtocolError(JSONRPC_PARSE_ERROR, "Header LSP không hợp lệ")
            headers[key.strip().lower()] = value.strip()

    @staticmethod
    def _content_length(headers: dict[str, str]) -> int:
        """Lấy và kiểm tra Content-Length dương."""
        try:
            length = int(headers.get("content-length", "0"))
        except ValueError:
            raise LSPProtocolError(JSONRPC_PARSE_ERROR, "Content-Length không hợp lệ")
        if length <= 0:
            raise LSPProtocolError(JSONRPC_PARSE_ERROR, "Content-Length phải dương")
        return length

    def _read_message(self) -> dict[str, Any] | None:
        """Đọc một message LSP có khung Content-Length."""
        headers = self._read_headers()
        if not headers:
            return None
        length = self._content_length(headers)
        raw = self.reader.read(length)
        if raw is None or len(raw) != length:
            raise LSPProtocolError(JSONRPC_PARSE_ERROR, "Body LSP bị thiếu")
        try:
            message = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LSPProtocolError(JSONRPC_PARSE_ERROR, f"JSON không hợp lệ: {exc}")
        if not isinstance(message, dict):
            raise LSPProtocolError(JSONRPC_INVALID_REQUEST, "Message phải là object")
        return message

    def _write_message(self, message: dict[str, Any]) -> None:
        """Ghi một message LSP với khung Content-Length."""
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        frame = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload
        with self._lock:
            self.writer.write(frame)
            self.writer.flush()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        self._write_message({"jsonrpc": "2.0", "method": method, "params": params})

    def _error_response(self, request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """
        Xử lý một message và trả về response JSON-RPC (nếu là request).

        Notification `initialized`, `exit`, `textDocument/*` không trả response.
        """
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            params = {}

        if method == "exit":
            self._exit = True
            return None

        try:
            result = self._dispatch(str(method or ""), params)
        except LSPProtocolError as exc:
            if request_id is not None:
                return self._error_response(request_id, exc.code, exc.message)
            return None
        except Exception as exc:
            if request_id is not None:
                return self._error_response(
                    request_id, JSONRPC_INTERNAL_ERROR, f"Lỗi nội bộ LSP: {exc}"
                )
            return None

        if request_id is None:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def serve_forever(self) -> int:
        """Vòng lặp chính; trả về 0 khi client đóng stdin hoặc gửi `exit`."""
        while not self._exit:
            try:
                message = self._read_message()
            except LSPProtocolError as exc:
                self._write_message(self._error_response(None, exc.code, exc.message))
                continue
            except (OSError, ValueError):
                break
            if message is None:
                break
            response = self.handle_message(message)
            if response is not None:
                self._write_message(response)
        return 0

    def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "initialize":
            return self._initialize(params)
        if method in ("initialized", "workspace/didChangeConfiguration"):
            return None
        if method == "shutdown":
            self._shutdown = True
            return None
        if method == "textDocument/didOpen":
            self._did_open(params)
            return None
        if method == "textDocument/didChange":
            self._did_change(params)
            return None
        if method == "textDocument/didSave":
            self._did_save(params)
            return None
        if method == "textDocument/didClose":
            self._did_close(params)
            return None
        if method == "textDocument/completion":
            return self._completion(params)
        if method == "textDocument/hover":
            return self._hover(params)
        if method == "textDocument/documentSymbol":
            return self._document_symbols(params)
        if method == "textDocument/formatting":
            return self._formatting(params)
        raise LSPProtocolError(JSONRPC_METHOD_NOT_FOUND, f"Không hỗ trợ phương thức: {method}")

    # ── Khởi tạo ──────────────────────────────────────────────────────

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "capabilities": {
                "positionEncoding": "utf-16",
                "textDocumentSync": {
                    "openClose": True,
                    "change": _TEXT_DOCUMENT_SYNC_FULL,
                    "save": {"includeText": True},
                },
                "completionProvider": {
                    "triggerCharacters": [".", "_"],
                    "resolveProvider": False,
                },
                "hoverProvider": True,
                "documentSymbolProvider": True,
                "documentFormattingProvider": True,
            },
            "serverInfo": {"name": "Kyn Language Server", "version": LSP_VERSION},
        }

    # ── Đồng bộ tài liệu ──────────────────────────────────────────────

    def _document(self, params: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        text_document = params.get("textDocument") or {}
        uri = str(text_document.get("uri") or "")
        return uri, text_document

    def _did_open(self, params: dict[str, Any]) -> None:
        uri, text_document = self._document(params)
        if not uri:
            return
        self.documents[uri] = {
            "text": str(text_document.get("text") or ""),
            "version": text_document.get("version"),
        }
        self._publish_diagnostics(uri)

    def _did_change(self, params: dict[str, Any]) -> None:
        uri, text_document = self._document(params)
        document = self.documents.get(uri)
        if document is None:
            return
        changes = params.get("contentChanges") or []
        if isinstance(changes, list):
            document["text"] = self._apply_changes(document["text"], changes)
        document["version"] = text_document.get("version", document.get("version"))
        self._publish_diagnostics(uri)

    def _did_save(self, params: dict[str, Any]) -> None:
        uri, text_document = self._document(params)
        document = self.documents.get(uri)
        if document is None:
            return
        text = text_document.get("text")
        if isinstance(text, str):
            document["text"] = text
        self._publish_diagnostics(uri)

    def _did_close(self, params: dict[str, Any]) -> None:
        uri, _ = self._document(params)
        self.documents.pop(uri, None)
        self._notify("textDocument/publishDiagnostics", {"uri": uri, "diagnostics": []})

    @staticmethod
    def _apply_changes(text: str, changes: Sequence[dict[str, Any]]) -> str:
        current = text
        for change in changes:
            if not isinstance(change, dict):
                continue
            replacement = str(change.get("text") or "")
            change_range = change.get("range")
            if not isinstance(change_range, dict):
                current = replacement
                continue
            start = _position_to_offset(current, change_range.get("start") or {})
            end = _position_to_offset(current, change_range.get("end") or {})
            if end < start:
                start, end = end, start
            current = current[:start] + replacement + current[end:]
        return current

    # ── Chẩn đoán ─────────────────────────────────────────────────────

    def _publish_diagnostics(self, uri: str) -> None:
        document = self.documents.get(uri)
        if document is None:
            return
        text = str(document.get("text") or "")
        try:
            findings = self.linter.lint_source(text, filename=uri)
        except Exception as exc:
            findings = [
                ChẩnĐoán(
                    "E000", LỖI, 1, 1,
                    f"Không thể phân tích mã nguồn: {exc}",
                    "Kiểm tra lại cú pháp Kyn.",
                    uri,
                )
            ]
        diagnostics = [self._to_lsp_diagnostic(item, text) for item in findings]
        params: dict[str, Any] = {"uri": uri, "diagnostics": diagnostics}
        if document.get("version") is not None:
            params["version"] = document["version"]
        self._notify("textDocument/publishDiagnostics", params)

    @staticmethod
    def _to_lsp_diagnostic(item: ChẩnĐoán, text: str) -> dict[str, Any]:
        lines = text.splitlines()
        line = max(0, int(item.dòng or 1) - 1)
        col = max(0, int(item.cột or 1) - 1)
        line_text = lines[line] if line < len(lines) else ""
        col = min(col, len(line_text))
        start_char = _char_to_utf16(line_text, col)
        end_col = min(len(line_text), col + 1)
        end_char = _char_to_utf16(line_text, end_col)
        if end_char <= start_char:
            end_char = start_char + 1
        message = item.thông_điệp
        if item.gợi_ý:
            message = f"{message}\n\n{item.gợi_ý}"
        return {
            "range": {
                "start": {"line": line, "character": start_char},
                "end": {"line": line, "character": end_char},
            },
            "severity": _SEVERITY.get(item.mức_độ, 3),
            "code": item.mã,
            "source": "kyn",
            "message": message,
        }

    # ── Hoàn thành ────────────────────────────────────────────────────

    def _completion(self, params: dict[str, Any]) -> dict[str, Any]:
        uri, _ = self._document(params)
        document = self.documents.get(uri)
        if document is None:
            return {"isIncomplete": False, "items": []}
        text = str(document.get("text") or "")
        position = params.get("position") or {}
        offset = _position_to_offset(text, position)
        start = offset
        while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
            start -= 1
        prefix = text[start:offset]
        before = text[max(0, start - 1):start]
        dot_context = before == "."
        source = DOT_METHOD_DICTIONARY if dot_context else BASE_VIETNAMESE_DICTIONARY
        labels = self._completion_labels(source, prefix, dot_context)
        items = [
            {
                "label": label,
                "kind": 3 if label.isupper() or label in dir(builtins) else 14,
                "detail": f"Kyn → Python: {target}",
                "insertText": label,
                "sortText": f"{index:04d}",
            }
            for index, (label, target) in enumerate(labels)
        ]
        return {"isIncomplete": False, "items": items}

    @staticmethod
    def _completion_labels(
        source: dict[str, str], prefix: str, dot_context: bool
    ) -> list[tuple[str, str]]:
        lowered = prefix.lower()
        labels: list[tuple[str, str]] = []
        if prefix:
            for label, target in source.items():
                if label.lower().startswith(lowered):
                    labels.append((label, target))
                    if len(labels) >= 200:
                        break
        else:
            quick = _GỢI_Ý_DOT if dot_context else _GỢI_Ý_NHANH
            for label in quick:
                target = source.get(label)
                if target:
                    labels.append((label, target))
        if not labels and not dot_context:
            for name in ("print", "len", "range", "list", "dict", "set", "sum", "min", "max"):
                labels.append((name, name))
        labels.sort(key=lambda item: (len(item[0]), item[0].lower()))
        return labels

    # ── Hover ─────────────────────────────────────────────────────────

    def _hover(self, params: dict[str, Any]) -> dict[str, Any] | None:
        uri, _ = self._document(params)
        document = self.documents.get(uri)
        if document is None:
            return None
        text = str(document.get("text") or "")
        offset = _position_to_offset(text, params.get("position") or {})
        start, end, word = _word_at(text, offset)
        if not word:
            return None
        mapping = BASE_VIETNAMESE_DICTIONARY.get(word) or DOT_METHOD_DICTIONARY.get(word)
        parts: list[str] = []
        if mapping:
            parts.append(f"**`{word}`** → Python `{mapping}`")
        builtin = getattr(builtins, word, None)
        if builtin is not None:
            doc = _first_line_doc(builtin)
            if doc:
                parts.append(doc)
        if not parts:
            return None
        return {
            "contents": {"kind": "markdown", "value": "\n\n".join(parts)},
            "range": {
                "start": _offset_to_position(text, start),
                "end": _offset_to_position(text, end),
            },
        }

    # ── Biểu tượng tài liệu ────────────────────────────────────────────

    def _document_symbols(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        uri, _ = self._document(params)
        document = self.documents.get(uri)
        if document is None:
            return []
        text = str(document.get("text") or "")
        try:
            python_source = DEFAULT_TRANSPILER.transpile(text)
            tree = ast.parse(python_source, filename=uri)
        except Exception:
            return []
        return self._symbols_from_body(tree.body, text, None)

    def _symbols_from_body(
        self,
        body: Sequence[ast.stmt],
        text: str,
        parent_kind: str | None,
    ) -> list[dict[str, Any]]:
        symbols: list[dict[str, Any]] = []
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = 6 if parent_kind == "class" else 12
                symbols.append(self._symbol(node, kind, text, parent_kind))
            elif isinstance(node, ast.ClassDef):
                symbols.append(self._symbol(node, 5, text, "class"))
        return symbols

    def _symbol(
        self,
        node: Any,
        kind: int,
        text: str,
        parent_kind: str | None,
    ) -> dict[str, Any]:
        name = str(getattr(node, "name", ""))
        line = max(0, int(getattr(node, "lineno", 1) or 1) - 1)
        end_line = max(line, int(getattr(node, "end_lineno", line + 1) or line + 1) - 1)
        col = max(0, int(getattr(node, "col_offset", 0) or 0))
        start = _offset_for_line_col(text, line, col)
        end = _offset_for_line_col(text, end_line, 10 ** 6)
        selection_end = _offset_for_line_col(text, line, col + len(name))
        children: list[dict[str, Any]] = []
        body = getattr(node, "body", [])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            child_parent = "class" if isinstance(node, ast.ClassDef) else "function"
            children = self._symbols_from_body(body, text, child_parent)
        return {
            "name": name,
            "kind": kind,
            "range": {
                "start": _offset_to_position(text, start),
                "end": _offset_to_position(text, end),
            },
            "selectionRange": {
                "start": _offset_to_position(text, start),
                "end": _offset_to_position(text, selection_end),
            },
            "children": children,
        }

    # ── Định dạng ─────────────────────────────────────────────────────

    def _formatting(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        uri, _ = self._document(params)
        document = self.documents.get(uri)
        if document is None:
            return []
        text = str(document.get("text") or "")
        try:
            formatted = self.formatter.format_source(text)
        except Exception:
            return []
        if formatted == text:
            return []
        return [{
            "range": {
                "start": {"line": 0, "character": 0},
                "end": _offset_to_position(text, len(text)),
            },
            "newText": formatted,
        }]


def start_lsp_server(
    reader: BinaryIO | None = None,
    writer: BinaryIO | None = None,
) -> int:
    """Khởi động máy chủ LSP trên stdio (hoặc stream được truyền vào)."""
    input_stream = reader if reader is not None else sys.stdin.buffer
    output_stream = writer if writer is not None else sys.stdout.buffer
    server = KynLSP(input_stream, output_stream)
    try:
        return server.serve_forever()
    except KeyboardInterrupt:
        return 0
