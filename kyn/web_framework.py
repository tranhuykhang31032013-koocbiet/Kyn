"""
Micro Web Framework tiếng Việt thuần stdlib cho Kyn (`kyn/web_framework.py`) — Kyn 1.0.0.

Cung cấp:
- `MáyChủWeb`: Khung ứng dụng Web HTTP/REST API với bộ định tuyến (router) decorator.
- Hỗ trợ đầy đủ `GET`, `POST`, `PUT`, `DELETE`, `PATCH`, `OPTIONS`.
- **Tham số đường dẫn động** kiểu `/api/nguoi_dung/<id>` hoặc `/api/nguoi_dung/<int:id>`.
- `ThreadingHTTPServer`: mỗi request chạy trong một luồng riêng, không treo khi có
  nhiều request song song (khắc phục nhược điểm `HTTPServer` đơn luồng).
- `phản_hồi_json`: Trả về JSON với Content-Type chuẩn và HTTP status code.
- `phản_hồi_html`: Trả về văn bản HTML.
"""

import json
import urllib.parse
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ._version import BRIDGE_VERSION

__version__ = BRIDGE_VERSION  # single source of truth (kyn/_version.py)


class YêuCầu:
    """Đối tượng đóng gói HTTP Request."""

    def __init__(
        self,
        đường_dẫn: str,
        phương_thức: str,
        tham_số: dict[str, Any],
        thân_nội_dung: Any = None,
        tham_số_đường_dẫn: dict[str, Any] | None = None,
    ) -> None:
        self.đường_dẫn = đường_dẫn
        self.phương_thức = phương_thức
        self.tham_số = tham_số
        self.thân_nội_dung = thân_nội_dung
        self.dữ_liệu = thân_nội_dung
        self.tham_số_đường_dẫn = tham_số_đường_dẫn or {}

    path = property(lambda self: self.đường_dẫn)
    method = property(lambda self: self.phương_thức)
    params = property(lambda self: self.tham_số)
    body = property(lambda self: self.thân_nội_dung)
    path_params = property(lambda self: self.tham_số_đường_dẫn)

    def __repr__(self) -> str:
        return (
            f"YêuCầu({self.phương_thức} {self.đường_dẫn}, "
            f"tham_số={self.tham_số!r}, tham_số_đường_dẫn={self.tham_số_đường_dẫn!r})"
        )


class PhảnHồi:
    """Đối tượng đóng gói HTTP Response."""

    def __init__(
        self,
        nội_dung: str,
        mã_trạng_thái: int = 200,
        loại_nội_dung: str = "text/html; charset=utf-8",
        tiêu_đề: dict[str, str] | None = None,
    ) -> None:
        self.nội_dung = nội_dung
        self.mã_trạng_thái = mã_trạng_thái
        self.loại_nội_dung = loại_nội_dung
        self.tiêu_đề = dict(tiêu_đề or {})

    def __repr__(self) -> str:
        return f"PhảnHồi(status={self.mã_trạng_thái}, type={self.loại_nội_dung!r})"


def phản_hồi_json(dữ_liệu: Any, mã_trạng_thái: int = 200) -> PhảnHồi:
    """Tạo phản hồi dạng JSON."""
    return PhảnHồi(
        nội_dung=json.dumps(dữ_liệu, ensure_ascii=False, indent=2, default=str),
        mã_trạng_thái=mã_trạng_thái,
        loại_nội_dung="application/json; charset=utf-8",
    )


def phản_hồi_html(nội_dung_html: str, mã_trạng_thái: int = 200) -> PhảnHồi:
    """Tạo phản hồi dạng HTML."""
    return PhảnHồi(
        nội_dung=nội_dung_html,
        mã_trạng_thái=mã_trạng_thái,
        loại_nội_dung="text/html; charset=utf-8",
    )


def _tách_đường_dẫn(đường_dẫn: str) -> list[str]:
    """Tách đường dẫn thành các đoạn, bỏ dấu `/` thừa."""
    cleaned = đường_dẫn.strip()
    if cleaned in ("", "/"):
        return []
    return [urllib.parse.unquote(seg) for seg in cleaned.strip("/").split("/")]


def _biên_dịch_mẫu(mẫu: str) -> list[tuple[str, str | None, str]]:
    """
    Biên dịch mẫu tuyến đường thành danh sách đoạn.

    Mỗi phần tử: `(loại, tên_tham_số, giá_trị)` với:
    - `("literal", None, "api")`
    - `("param", "id", "str")` cho `<id>` hoặc `<str:id>`
    - `("param", "id", "int")` cho `<int:id>`
    """
    các_đoạn: list[tuple[str, str | None, str]] = []
    for đoạn in _tách_đường_dẫn(mẫu):
        if đoạn.startswith("<") and đoạn.endswith(">"):
            bên_trong = đoạn[1:-1].strip()
            if ":" in bên_trong:
                kiểu, tên = bên_trong.split(":", 1)
                kiểu = kiểu.strip().lower()
                tên = tên.strip()
            else:
                kiểu, tên = "str", bên_trong
            if not tên:
                raise ValueError(f"Mẫu tuyến đường có tham số rỗng: {mẫu!r}")
            if kiểu not in ("str", "int", "float", "path"):
                raise ValueError(
                    f"Kiểu tham số đường dẫn '{kiểu}' không hỗ trợ (str/int/float/path)."
                )
            các_đoạn.append(("param", tên, kiểu))
        else:
            các_đoạn.append(("literal", None, đoạn))
    return các_đoạn


def _chuyển_kiểu(giá_trị: str, kiểu: str) -> Any:
    """Chuyển giá trị chuỗi của tham số đường dẫn sang kiểu mong muốn."""
    if kiểu == "int":
        return int(giá_trị)
    if kiểu == "float":
        return float(giá_trị)
    return giá_trị


class _ThânYêuCầuQuáLớn(Exception):
    """Body vượt giới hạn cấu hình của máy chủ."""


class MáyChủWeb:
    """Máy chủ ứng dụng Web / REST API tiếng Việt (đa luồng, định tuyến động)."""

    def __init__(self, tên: str = "Ứng Dụng Kyn Web", max_body_bytes: int = 1_000_000) -> None:
        self.tên = tên
        self.max_body_bytes = max(0, int(max_body_bytes))
        self.các_tuyến_đường: dict[tuple[str, str], Callable[[YêuCầu], Any]] = {}
        # Danh sách (phương_thức, mẫu_gốc, mẫu_đã_biên_dịch, handler) theo thứ tự đăng ký.
        self._tuyến_động: list[
            tuple[str, str, list[tuple[str, str | None, str]], Callable[[YêuCầu], Any]]
        ] = []

    def tuyến_đường(
        self,
        đường_dẫn: str,
        phương_thức: str | Sequence[str] = "GET",
    ) -> Callable:
        """
        Decorator đăng ký endpoint cho URL và (các) method HTTP.

        Ví dụ::

            @ứng_dụng.tuyến_đường("/api/nguoi_dung/<int:id>", "GET")
            hàm lấy_người_dùng(req):
                return phản_hồi_json({"id": req.tham_số_đường_dẫn["id"]})
        """
        if isinstance(phương_thức, str):
            các_phương_thức = [phương_thức.upper()]
        else:
            các_phương_thức = [str(m).upper() for m in phương_thức]
        mẫu = _biên_dịch_mẫu(đường_dẫn)

        def decorator(hàm: Callable) -> Callable:
            for method in các_phương_thức:
                self.các_tuyến_đường[(method, đường_dẫn)] = hàm
                self._tuyến_động.append((method, đường_dẫn, mẫu, hàm))
            return hàm

        return decorator

    route = tuyến_đường

    # ── Định tuyến ───────────────────────────────────────────────────────

    def _khớp_tuyến_đường(
        self, phương_thức: str, đường_dẫn: str
    ) -> tuple[Callable[[YêuCầu], Any], dict[str, Any], str] | None:
        """Tìm handler phù hợp; trả về `(handler, tham_số_đường_dẫn, mẫu_gốc)`."""
        # 1. Ưu tiên khớp chính xác (nhanh, không cần biên dịch động).
        handler_tĩnh = self.các_tuyến_đường.get((phương_thức, đường_dẫn))
        if handler_tĩnh is not None:
            return handler_tĩnh, {}, đường_dẫn

        các_đoạn = _tách_đường_dẫn(đường_dẫn)
        for method, mẫu_gốc, mẫu, handler in self._tuyến_động:
            if method != phương_thức:
                continue
            if len(mẫu) != len(các_đoạn):
                continue
            tham_số: dict[str, Any] = {}
            hợp_lệ = True
            for (loại, tên, kiểu), giá_trị in zip(mẫu, các_đoạn):
                if loại == "literal":
                    if giá_trị != kiểu:
                        hợp_lệ = False
                        break
                else:
                    try:
                        tham_số[tên] = _chuyển_kiểu(giá_trị, kiểu)
                    except (TypeError, ValueError):
                        hợp_lệ = False
                        break
            if hợp_lệ:
                return handler, tham_số, mẫu_gốc
        return None

    def _các_phương_thức_cho_đường_dẫn(self, đường_dẫn: str) -> list[str]:
        """Liệt kê các method được hỗ trợ cho một đường dẫn (dùng cho 405)."""
        các_đoạn = _tách_đường_dẫn(đường_dẫn)
        methods: list[str] = []
        # Tuyến tĩnh cùng đường dẫn cũng phải xuất hiện trong header Allow.
        for (method_tĩnh, đường_tĩnh) in self.các_tuyến_đường:
            if đường_tĩnh == đường_dẫn and method_tĩnh not in methods:
                methods.append(method_tĩnh)
        for method, _mẫu_gốc, mẫu, _handler in self._tuyến_động:
            if len(mẫu) != len(các_đoạn):
                continue
            khớp = True
            for (loại, _tên, kiểu), giá_trị in zip(mẫu, các_đoạn):
                if loại == "literal" and giá_trị != kiểu:
                    khớp = False
                    break
            if khớp and method not in methods:
                methods.append(method)
        return methods

    def xử_lý_yêu_cầu(self, req: YêuCầu) -> PhảnHồi:
        """Xử lý điều hướng tuyến đường và gọi handler tương ứng."""
        kết_quả = self._khớp_tuyến_đường(
            req.phương_thức.upper(), req.đường_dẫn
        )
        if kết_quả is None:
            methods = self._các_phương_thức_cho_đường_dẫn(req.đường_dẫn)
            if methods:
                res = phản_hồi_json(
                    {
                        "lỗi": "Phương thức không được hỗ trợ",
                        "mã": 405,
                        "phương_thức": req.phương_thức,
                        "được_phép": methods,
                    },
                    405,
                )
                res.tiêu_đề["Allow"] = ", ".join(methods)
                return res
            return phản_hồi_json(
                {
                    "lỗi": "Không tìm thấy tuyến đường",
                    "mã": 404,
                    "đường_dẫn": req.đường_dẫn,
                },
                404,
            )

        handler, tham_số_đường_dẫn, _mẫu = kết_quả
        req.tham_số_đường_dẫn = tham_số_đường_dẫn
        # Gộp tham số đường dẫn vào tham số chung; tham số đường dẫn được ưu tiên.
        if tham_số_đường_dẫn:
            gộp = dict(req.tham_số)
            gộp.update(tham_số_đường_dẫn)
            req.tham_số = gộp
        try:
            res = handler(req)
            if isinstance(res, PhảnHồi):
                return res
            if isinstance(res, (dict, list)):
                return phản_hồi_json(res)
            return phản_hồi_html(str(res))
        except Exception as exc:
            return phản_hồi_json(
                {"lỗi": "Lỗi nội bộ máy chủ", "chi_tiết": str(exc)}, 500
            )

    # ── Máy chủ HTTP ─────────────────────────────────────────────────────

    def khởi_chạy(
        self,
        cổng: int = 8080,
        máy_chủ: str = "127.0.0.1",
        in_thông_báo: bool = True,
    ) -> ThreadingHTTPServer:
        """
        Khởi động máy chủ đa luồng lắng nghe cổng HTTP.

        Trả về:
            `ThreadingHTTPServer` (chưa gọi `serve_forever`).
        """
        app_self = self

        class KynRequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "Kyn/1.0"
            sys_version = ""
            timeout = 30

            def log_message(self, format: str, *args: Any) -> None:
                pass  # Tắt log mặc định để giữ console sạch sẽ

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

            def do_PUT(self) -> None:
                self._handle("PUT")

            def do_DELETE(self) -> None:
                self._handle("DELETE")

            def do_PATCH(self) -> None:
                self._handle("PATCH")

            def do_OPTIONS(self) -> None:
                self._handle("OPTIONS")

            def do_HEAD(self) -> None:
                self._handle("HEAD")

            def _đọc_thân(self) -> Any:
                """Đọc và parse JSON body (hoặc trả chuỗi thô nếu không phải JSON)."""
                if "Content-Length" not in self.headers:
                    return None
                try:
                    length = int(self.headers["Content-Length"])
                except (TypeError, ValueError):
                    return None
                if length <= 0:
                    return None
                if length > app_self.max_body_bytes:
                    raise _ThânYêuCầuQuáLớn(
                        f"Body {length} byte vượt giới hạn {app_self.max_body_bytes} byte"
                    )
                try:
                    raw_body = self.rfile.read(length).decode("utf-8")
                except Exception:
                    return None
                try:
                    return json.loads(raw_body)
                except Exception:
                    return raw_body

            def _handle(self, method: str) -> None:
                try:
                    if len(self.headers) > 100:
                        res = phản_hồi_json({"lỗi": "Quá nhiều header"}, 431)
                    else:
                        parsed = urllib.parse.urlparse(self.path)
                        params = dict(urllib.parse.parse_qsl(parsed.query))
                        body = self._đọc_thân()
                        req = YêuCầu(parsed.path, method, params, body)
                        res = app_self.xử_lý_yêu_cầu(req)
                except _ThânYêuCầuQuáLớn as exc:
                    res = phản_hồi_json({"lỗi": "Yêu cầu quá lớn", "chi_tiết": str(exc)}, 413)
                except Exception as exc:
                    res = phản_hồi_json(
                        {"lỗi": "Lỗi xử lý yêu cầu", "chi_tiết": str(exc)}, 500
                    )
                try:
                    encoded = res.nội_dung.encode("utf-8")
                    self.send_response(res.mã_trạng_thái)
                    def _clean(s: object) -> str:
                        return str(s).replace("\r", "").replace("\n", "")
                    self.send_header("Content-Type", _clean(res.loại_nội_dung))
                    self.send_header("Content-Length", str(len(encoded)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("X-Frame-Options", "SAMEORIGIN")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                    for khóa, giá_trị in res.tiêu_đề.items():
                        self.send_header(_clean(khóa), _clean(giá_trị))
                    self.end_headers()
                    if method != "HEAD":
                        self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    return

        server = ThreadingHTTPServer((máy_chủ, cổng), KynRequestHandler)
        server.daemon_threads = True
        if in_thông_báo:
            print(
                f"🚀 [Kyn Web] {self.tên} đang chạy tại "
                f"http://{máy_chủ}:{server.server_address[1]}/"
            )
        return server
