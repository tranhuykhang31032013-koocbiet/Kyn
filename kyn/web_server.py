"""
Trình soạn thảo mã nguồn & Sân chơi tương tác Web IDE cho Kyn (`kyn/web_server.py`).

Chỉ cần gõ:
    kyn ide
    python kyn_single.py ide

Trình duyệt sẽ mở một IDE đồ họa lộng lẫy, hỗ trợ viết mã Kyn tiếng Việt trực tiếp,
chạy code thời gian thực, format code và xem profiler!
"""

import hmac
import json
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ._version import BRIDGE_VERSION

# Khóa bảo vệ việc chuyển hướng stdout/stderr khi nhiều request chạy song song.
_IDE_EXEC_LOCK = threading.Lock()

# Giới hạn thời gian thực thi cho `/api/run`: quá `TIMEOUT` giây thì hủy
# bằng trace-deadline (vòng lặp vô hạn không thể treo server IDE).
_IDE_RUN_TIMEOUT_SECONDS = 10.0
_IDE_RUN_GRACE_SECONDS = 5.0


IDE_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <title>Kyn Web IDE — Môi Trường Lập Trình Python Tiếng Việt</title>
    <style>
        :root {
            --bg-color: #0f172a;
            --panel-bg: #1e293b;
            --border-color: #334155;
            --accent-color: #38bdf8;
            --accent-hover: #0284c7;
            --text-color: #f8fafc;
            --text-muted: #94a3b8;
            --success-color: #4ade80;
            --error-color: #f87171;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", monospace;
            background: var(--bg-color);
            color: var(--text-color);
            display: flex;
            flex-direction: column;
            height: 100vh;
            overflow: hidden;
        }
        header {
            background: var(--panel-bg);
            border-bottom: 1px solid var(--border-color);
            padding: 10px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .logo {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--accent-color);
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .badge {
            background: rgba(56, 189, 248, 0.15);
            color: var(--accent-color);
            font-size: 0.75rem;
            padding: 3px 8px;
            border-radius: 9999px;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }
        .actions {
            display: flex;
            gap: 10px;
        }
        button {
            background: var(--accent-color);
            color: #0f172a;
            border: none;
            padding: 8px 16px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.9rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 6px;
            transition: all 0.2s;
        }
        button:hover { background: var(--accent-hover); color: white; }
        button.secondary {
            background: #334155;
            color: var(--text-color);
        }
        button.secondary:hover { background: #475569; }
        main {
            display: flex;
            flex: 1;
            height: calc(100vh - 60px);
        }
        .editor-pane {
            flex: 1;
            display: flex;
            flex-direction: column;
            border-right: 1px solid var(--border-color);
        }
        .pane-header {
            background: #1e293b;
            padding: 8px 16px;
            font-size: 0.85rem;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border-color);
            display: flex;
            justify-content: space-between;
        }
        textarea#editor {
            flex: 1;
            background: #090d16;
            color: #f1f5f9;
            border: none;
            padding: 16px;
            font-family: Consolas, "Fira Code", monospace;
            font-size: 1rem;
            line-height: 1.6;
            resize: none;
            outline: none;
            tab-size: 4;
        }
        .console-pane {
            flex: 1;
            display: flex;
            flex-direction: column;
            background: #020617;
        }
        pre#output {
            flex: 1;
            padding: 16px;
            font-family: Consolas, "Fira Code", monospace;
            font-size: 0.95rem;
            line-height: 1.5;
            overflow-y: auto;
            white-space: pre-wrap;
            color: #38bdf8;
        }
    </style>
</head>
<body>
    <header>
        <div class="logo">
            <span>🇻🇳 Kyn Web IDE</span>
            <span class="badge">v__KYN_VERSION__</span>
        </div>
        <div class="actions">
            <button class="secondary" onclick="loadSample()">📂 Mã Mẫu</button>
            <button class="secondary" onclick="formatCode()">✨ Định Dạng</button>
            <button onclick="runCode()">▶ Chạy Mã (Run)</button>
        </div>
    </header>
    <main>
        <div class="editor-pane">
            <div class="pane-header">
                <span>MÃ NGUỒN KYN (TIẾNG VIỆT)</span>
                <span>UTF-8</span>
            </div>
            <textarea id="editor" spellcheck="false"></textarea>
        </div>
        <div class="console-pane">
            <div class="pane-header">
                <span>CỬA SỔ ĐẦU RA (OUTPUT CONSOLE)</span>
                <span id="status">Sẵn sàng</span>
            </div>
            <pre id="output">Nhấn "▶ Chạy Mã" để thực thi chương trình...</pre>
        </div>
    </main>

    <script>
        const KYN_TOKEN = "__KYN_TOKEN__";
        const SAMPLE_CODE = `# Ví dụ Kyn v__KYN_VERSION__: Tính toán & Cấu trúc dữ liệu
in_ra("=== CHÀO MỪNG ĐẾN VỚI KYN SIÊU CẤP ===")

# Sử dụng cấu trúc dữ liệu tiếng Việt
ngăn_xếp = NgănXếp()
cho x trong phạm_vi(1, 6):
    ngăn_xếp.đẩy(x * 10)

in_ra("Các phần tử đã đẩy vào:", ngăn_xếp)
in_ra("Phần tử trên đỉnh:", ngăn_xếp.đỉnh())
in_ra("Lấy ra một phần tử:", ngăn_xếp.lấy())

# Thuật toán toán học tối ưu dựng sẵn
số_n = 10
in_ra(f"Fibonacci({số_n}) =", fibonacci(số_n))
in_ra(f"Ước chung lớn nhất GCD(84, 180) =", ước_chung_lớn_nhất(84, 180))
in_ra("Kiểm tra 97 có là số nguyên tố?", kiểm_tra_nguyên_tố(97))

# Thao tác ma trận thuần không cần numpy
m1 = MaTrận([[1, 2], [3, 4]])
m2 = MaTrận([[5, 6], [7, 8]])
in_ra("\\nPhép nhân hai ma trận (m1 @ m2):\\n", m1 @ m2)
`;

        const editor = document.getElementById("editor");
        const output = document.getElementById("output");
        const status = document.getElementById("status");

        editor.value = SAMPLE_CODE;

        function loadSample() {
            editor.value = SAMPLE_CODE;
        }

        async function runCode() {
            status.textContent = "Đang chạy...";
            status.style.color = "#38bdf8";
            output.textContent = "Đang thực thi mã nguồn...\n";
            try {
                const res = await fetch("/api/run", {
                    method: "POST",
                    headers: { "Content-Type": "application/json", "X-Kyn-Token": KYN_TOKEN },
                    body: JSON.stringify({ code: editor.value })
                });
                const data = await res.json();
                output.textContent = data.output || data.error || "(Không có kết quả in ra)";
                status.textContent = data.success ? "Thành công" : "Có lỗi";
                status.style.color = data.success ? "#4ade80" : "#f87171";
            } catch (err) {
                output.textContent = "Lỗi kết nối máy chủ IDE: " + err;
                status.textContent = "Lỗi";
                status.style.color = "#f87171";
            }
        }

        async function formatCode() {
            try {
                const res = await fetch("/api/format", {
                    method: "POST",
                    headers: { "Content-Type": "application/json", "X-Kyn-Token": KYN_TOKEN },
                    body: JSON.stringify({ code: editor.value })
                });
                const data = await res.json();
                if (data.formatted) {
                    editor.value = data.formatted;
                }
            } catch (err) {
                alert("Lỗi định dạng: " + err);
            }
        }
    </script>
</body>
</html>
""".replace("__KYN_VERSION__", BRIDGE_VERSION)


def start_web_ide(port: int = 7890, open_browser: bool = True) -> ThreadingHTTPServer:
    """Khởi động Web IDE server và tự động mở trình duyệt.

    Mô hình bảo mật (chỉ localhost, KHÔNG phải sandbox):
    - Token ngẫu nhiên mỗi phiên (`secrets.token_urlsafe(32)`), chèn vào HTML.
    - Mọi request đều kiểm tra `Host` (phải là 127.0.0.1/localhost kèm cổng thực).
    - Nếu có `Origin`, nó phải khớp chính server này.
    - `/api/run` và `/api/format` yêu cầu header `X-Kyn-Token` khớp token.
    """
    import io
    import sys

    class IDEHandler(BaseHTTPRequestHandler):
        """HTTP handler giới hạn kích thước, chỉ phục vụ đúng route IDE."""

        MAX_REQUEST_BYTES = 1_000_000
        _CÁC_PHƯƠNG_THỨC = ("GET", "POST")

        def log_message(self, format: str, *args: Any) -> None:
            pass  # Tắt log mặc định để giữ console sạch sẽ.

        # -- Bảo mật: Host / Origin / Token / Content-Type --

        def _cổng_thực(self) -> int:
            """Cổng thật mà server đang nghe (dùng `server_address`, không dùng tham số `port`)."""
            return int(self.server.server_address[1])

        def _kiểm_tra_host_origin(self) -> bool:
            """Chặn CSRF/DNS-rebinding: Host phải khớp server, Origin (nếu có) phải khớp server."""
            port = self._cổng_thực()
            host = self.headers.get("Host", "")
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                self._gửi_json({"lỗi": "Host không hợp lệ cho Web IDE localhost"}, 403)
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin not in (
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
            ):
                self._gửi_json({"lỗi": "Origin không hợp lệ"}, 403)
                return False
            return True

        def _kiểm_tra_token(self) -> bool:
            token_thực = getattr(self.server, "kyn_ide_token", "")
            token_gửi = self.headers.get("X-Kyn-Token", "")
            try:
                ok = hmac.compare_digest(
                    str(token_gửi).encode("utf-8"),
                    str(token_thực).encode("utf-8"),
                )
            except (TypeError, ValueError):
                ok = False
            if not ok:
                self._gửi_json({"lỗi": "Thiếu hoặc sai token phiên Web IDE"}, 403)
                return False
            return True

        def _kiểm_tra_content_type_json(self) -> bool:
            loại = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if loại != "application/json":
                self._gửi_json({"lỗi": "POST yêu cầu Content-Type: application/json"}, 415)
                return False
            return True

        def _gửi_json(self, dữ_liệu: Any, mã: int = 200) -> None:
            nội_dung = json.dumps(dữ_liệu, ensure_ascii=False).encode("utf-8")
            self.send_response(mã)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(nội_dung)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            if mã == 413 or self.close_connection:
                self.close_connection = True
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(nội_dung)

        def _gửi_html(self, nội_dung: str, mã: int = 200) -> None:
            nội_dung_bytes = nội_dung.encode("utf-8")
            self.send_response(mã)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(nội_dung_bytes)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(nội_dung_bytes)

        def _đọc_json(self) -> dict | None:
            """Đọc body JSON có giới hạn kích thước; trả None nếu không hợp lệ."""
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except (TypeError, ValueError):
                self._gửi_json({"lỗi": "Content-Length không hợp lệ"}, 400)
                return None
            if length < 0:
                self._gửi_json({"lỗi": "Content-Length không hợp lệ"}, 400)
                return None
            if length > self.MAX_REQUEST_BYTES:
                # Non-blocking drain trong tối đa 50ms: vừa tránh block khi client chỉ
                # gửi header Content-Length giả, vừa tránh RST/BrokenPipe khi client
                # đang đẩy body thật qua loopback.
                import select as _select
                sock = getattr(self, "connection", None)
                if sock is not None:
                    deadline = time.monotonic() + 0.05
                    drained = 0
                    while drained < min(length, 16 * 1024 * 1024):
                        wait = max(0.0, deadline - time.monotonic())
                        if wait <= 0:
                            break
                        ready, _, _ = _select.select([sock], [], [], wait)
                        if not ready:
                            break
                        try:
                            chunk = sock.recv(65536)
                        except OSError:
                            break
                        if not chunk:
                            break
                        drained += len(chunk)
                self.close_connection = True
                self._gửi_json(
                    {"lỗi": f"Yêu cầu quá lớn (tối đa {self.MAX_REQUEST_BYTES} byte)"},
                    413,
                )
                return None
            try:
                raw = self.rfile.read(length).decode("utf-8")
                data = json.loads(raw) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._gửi_json({"lỗi": "Body phải là JSON UTF-8 hợp lệ"}, 400)
                return None
            if not isinstance(data, dict):
                self._gửi_json({"lỗi": "Body JSON phải là một đối tượng"}, 400)
                return None
            return data

        def do_GET(self) -> None:
            if not self._kiểm_tra_host_origin():
                return
            if self.path in ("/", "/index.html"):
                token = getattr(self.server, "kyn_ide_token", "")
                self._gửi_html(IDE_HTML_TEMPLATE.replace("__KYN_TOKEN__", token))
            else:
                self._gửi_json({"lỗi": "Không tìm thấy tài nguyên"}, 404)

        def do_POST(self) -> None:
            if not self._kiểm_tra_host_origin():
                return
            if self.path not in ("/api/run", "/api/format"):
                self._gửi_json({"lỗi": "Không tìm thấy tài nguyên"}, 404)
                return
            if not self._kiểm_tra_content_type_json():
                return
            if not self._kiểm_tra_token():
                return
            data = self._đọc_json()
            if data is None:
                return
            code = data.get("code", "")
            if not isinstance(code, str):
                self._gửi_json({"lỗi": "Trường 'code' phải là chuỗi"}, 400)
                return

            if self.path == "/api/run":
                self._xử_lý_chạy(code)
            else:
                self._xử_lý_định_dạng(code)

        def _xử_lý_chạy(self, code: str) -> None:
            from .cli import execute_kyn_source

            outcome: dict[str, Any] = {}

            def _worker() -> None:
                # Chụp stdout/stderr trong vùng khóa để tránh tranh chấp đa luồng.
                with _IDE_EXEC_LOCK:
                    old_stdout, old_stderr = sys.stdout, sys.stderr
                    captured_out, captured_err = io.StringIO(), io.StringIO()
                    sys.stdout, sys.stderr = captured_out, captured_err
                    ok = False
                    deadline = time.monotonic() + _IDE_RUN_TIMEOUT_SECONDS
                    tick = [0]
                    timed_out_holder = [False]

                    def _tracer(frame, event, arg):  # deadline cho vòng lặp vô hạn
                        # Chỉ trace frame mã người dùng (<web_ide> / *.kyn) để
                        # transpiler/runtime không bị chậm; frame khác bỏ qua.
                        filename = frame.f_code.co_filename
                        if filename != "<web_ide>" and not filename.endswith(".kyn"):
                            return None
                        tick[0] += 1
                        if tick[0] % 1000 == 0 and time.monotonic() > deadline:
                            timed_out_holder[0] = True
                            raise TimeoutError("Hết thời gian thực thi (timeout)")
                        return _tracer
                    old_trace = sys.gettrace()
                    sys.settrace(_tracer)
                    try:
                        ok = execute_kyn_source(code, filename="<web_ide>")
                    except BaseException as exc:  # kyn: noqa E002
                        captured_err.write(chr(10) + f"[Ngoại Lệ] {type(exc).__name__}: {exc}" + chr(10))
                    finally:
                        sys.settrace(old_trace)
                        sys.stdout, sys.stderr = old_stdout, old_stderr
                    timed_out = timed_out_holder[0]
                    full_out = captured_out.getvalue()
                    if captured_err.getvalue():
                        full_out += chr(10) + captured_err.getvalue()
                    outcome["ok"] = ok and not timed_out
                    outcome["timed_out"] = timed_out
                    outcome["output"] = full_out

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()
            thread.join(timeout=_IDE_RUN_TIMEOUT_SECONDS + _IDE_RUN_GRACE_SECONDS)
            if thread.is_alive():
                # Trace không hủy được (ví dụ chờ C-level dài): trả timeout,
                # thread daemon sẽ thoát khi tiến trình dừng; server vẫn sống.
                self._gửi_json(
                    {
                        "success": False,
                        "output": "Hết thời gian thực thi (timeout): vòng lặp có thể vô hạn. Server vẫn hoạt động.",
                    },
                    504,
                )
                return
            if outcome.get("timed_out"):
                self._gửi_json(
                    {"success": False, "output": outcome.get("output", "") or "Hết thời gian thực thi (timeout)."},
                    504,
                )
                return
            self._gửi_json({"success": outcome.get("ok", False), "output": outcome.get("output", "")})

        def _xử_lý_định_dạng(self, code: str) -> None:
            from .formatter import KynFormatter
            try:
                formatted = KynFormatter().format_source(code)
            except Exception as exc:
                self._gửi_json({"lỗi": f"Không thể định dạng: {exc}"}, 400)
                return
            self._gửi_json({"formatted": formatted})

        def _phương_thức_không_hỗ_trợ(self) -> None:
            if not self._kiểm_tra_host_origin():
                return
            self.send_response(405)
            self.send_header("Allow", ", ".join(self._CÁC_PHƯƠNG_THỨC))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            nội_dung = json.dumps(
                {"lỗi": "Phương thức không được hỗ trợ", "được_phép": list(self._CÁC_PHƯƠNG_THỨC)},
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_header("Content-Length", str(len(nội_dung)))
            self.end_headers()
            self.wfile.write(nội_dung)

        do_PUT = do_DELETE = do_PATCH = do_HEAD = _phương_thức_không_hỗ_trợ

    server = ThreadingHTTPServer(("127.0.0.1", port), IDEHandler)
    server.daemon_threads = True
    server.kyn_ide_port = server.server_address[1]
    server.kyn_ide_token = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{server.kyn_ide_port}/"
    print(f"\n✨ [Kyn Web IDE] Đang chạy tại {url}")
    print("   Nhấn Ctrl+C để dừng máy chủ IDE.\n")

    if open_browser:
        threading.Thread(target=lambda: (time.sleep(0.5), webbrowser.open(url)), daemon=True).start()

    return server
