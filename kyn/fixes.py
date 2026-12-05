"""
Bộ sửa lỗi ngớ ngẩn của Python (`kyn/fixes.py`) — Kyn 1.0.0.

Python có một số "bẫy" nổi tiếng khiến người mới (và cả người lâu năm) mất thời gian:
- Tham số mặc định khả biến dùng chung giữa các lần gọi.
- Closure bắt biến vòng lặp theo tham chiếu (late binding), cho ra kết quả sai.
- `except:` trần nuốt luôn cả `KeyboardInterrupt`/`SystemExit`.
- So sánh `x == None` thay vì `x is None`.
- `0.1 + 0.2 != 0.3` do biểu diễn nhị phân IEEE 754.
- `round(2.5) == 2` do làm tròn chẵn (banker's rounding).
- Chia cho 0, chỉ số âm/ngoài phạm vi, sắp xếp danh sách lẫn `None`.
- Walrus operator (`:=`) dùng sai ngữ cảnh.
- Nối chuỗi bằng `+` trong vòng lặp thay vì `join()`.
- So sánh thừa với `dict.keys()` / `dict.values()`.
- `time.sleep()` trong async context.
- Global mutable state (biến global là list/dict).

Module này cung cấp:
1. `PythonBugFixer` — biến đổi AST để sửa các lỗi an toàn (không đổi hành vi đúng).
2. Các hàm runtime tiếng Việt giúp tránh các bẫy còn lại.
3. Bộ tiện ích mở rộng v6: JSON, CSV, HTTP, logging, datetime, hash, base64,
   UUID, format số, chuỗi, dedup, flatten và nhiều hơn nữa.
"""

import ast
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from ._version import BRIDGE_VERSION

FIXER_VERSION = BRIDGE_VERSION  # single source of truth


def _extract_target_names(target: ast.AST) -> set[str]:
    """Trích xuất tên biến được gán bởi đích vòng lặp `for`."""
    return {
        sub.id
        for sub in ast.walk(target)
        if isinstance(sub, ast.Name) and isinstance(getattr(sub, "ctx", None), ast.Store)
    }


class _LoopClosureBinder(ast.NodeTransformer):
    """
    Gắn biến vòng lặp làm tham số mặc định cho `lambda` và hàm lồng nhau,
    sửa lỗi late-binding closure kinh điển của Python.
    """

    def __init__(self, loop_vars: set[str]) -> None:
        self.loop_vars = loop_vars

    def _bind_lambda(self, node: ast.Lambda) -> ast.Lambda:
        self.generic_visit(node)
        existing = {a.arg for a in node.args.posonlyargs}
        existing |= {a.arg for a in node.args.args}
        existing |= {a.arg for a in node.args.kwonlyargs}
        if node.args.vararg:
            existing.add(node.args.vararg.arg)
        if node.args.kwarg:
            existing.add(node.args.kwarg.arg)

        used = {
            sub.id
            for sub in ast.walk(node.body)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
        to_bind = sorted((used & self.loop_vars) - existing)
        for var_name in to_bind:
            if node.args.vararg is not None or node.args.kwonlyargs:
                node.args.kwonlyargs.append(ast.arg(arg=var_name))
                node.args.kw_defaults.append(ast.Name(id=var_name, ctx=ast.Load()))
            else:
                node.args.args.append(ast.arg(arg=var_name))
                node.args.defaults.append(ast.Name(id=var_name, ctx=ast.Load()))
        return node

    def _bind_function(self, node: ast.AST) -> ast.AST:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node
        # Không đi vào thân hàm khi tìm biến sử dụng: biến vòng lặp bên ngoài
        # chỉ cần bind nếu chính thân hàm tham chiếu tới nó.
        existing = {a.arg for a in node.args.posonlyargs}
        existing |= {a.arg for a in node.args.args}
        existing |= {a.arg for a in node.args.kwonlyargs}
        if node.args.vararg:
            existing.add(node.args.vararg.arg)
        if node.args.kwarg:
            existing.add(node.args.kwarg.arg)

        def collect_loads(stmts: Iterable[ast.stmt]) -> set[str]:
            found: set[str] = set()

            def walk(current: ast.AST) -> None:
                if isinstance(
                    current,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef),
                ):
                    return
                if isinstance(current, ast.Name) and isinstance(current.ctx, ast.Load):
                    found.add(current.id)
                for child in ast.iter_child_nodes(current):
                    walk(child)

            for stmt in stmts:
                walk(stmt)
            return found

        used = collect_loads(node.body)
        to_bind = sorted((used & self.loop_vars) - existing)
        for var_name in to_bind:
            if node.args.vararg is not None or node.args.kwonlyargs:
                node.args.kwonlyargs.append(ast.arg(arg=var_name))
                node.args.kw_defaults.append(ast.Name(id=var_name, ctx=ast.Load()))
            else:
                node.args.args.append(ast.arg(arg=var_name))
                node.args.defaults.append(ast.Name(id=var_name, ctx=ast.Load()))
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        return self._bind_lambda(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        return self._bind_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        return self._bind_function(node)


class PythonBugFixer(ast.NodeTransformer):
    """Sửa các lỗi ngớ ngẩn an toàn của Python ở mức AST và thu thập cảnh báo."""

    def __init__(self) -> None:
        super().__init__()
        self.warnings: list[str] = []

    # --- 1. `except:` trần -> `except Exception:` -------------------------
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        self.generic_visit(node)
        if node.body and all(isinstance(stmt, ast.Pass) for stmt in node.body):
            self.warnings.append(
                f"Dòng {getattr(node, 'lineno', '?')}: khối `except ...: pass` đang nuốt im lặng "
                "mọi lỗi. Hãy ghi log, xử lý cụ thể, hoặc bỏ hẳn khối except nếu không cần."
            )
        if node.type is None:
            node.type = ast.Name(id="Exception", ctx=ast.Load())
            ast.copy_location(node.type, node)
            if all(isinstance(stmt, ast.Pass) for stmt in node.body):
                self.warnings.append(
                    f"Dòng {getattr(node, 'lineno', '?')}: `except:` trần đi kèm `pass` "
                    "đã được đổi thành `except Exception:` — trước đây đoạn mã này nuốt cả "
                    "KeyboardInterrupt/SystemExit và che giấu mọi lỗi."
                )
            else:
                self.warnings.append(
                    f"Dòng {getattr(node, 'lineno', '?')}: `except:` trần đã được đổi thành "
                    "`except Exception:` để không nuốt KeyboardInterrupt/SystemExit."
                )
        return node

    def _warn_identity_with_literal(self, node: ast.Compare) -> None:
        """Cảnh báo `x is 5` / `x is "a"` — `is` chỉ đúng cho singleton, không so sánh giá trị."""
        for op, comp in zip(node.ops, node.comparators):
            if not isinstance(op, (ast.Is, ast.IsNot)):
                continue
            if not isinstance(comp, ast.Constant):
                continue
            if comp.value is None or isinstance(comp.value, bool) or comp.value is Ellipsis:
                continue
            self.warnings.append(
                f"Dòng {getattr(node, 'lineno', '?')}: dùng `is`/`is not` với hằng số "
                f"{comp.value!r} là lỗi ngớ ngẩn của Python; hãy dùng `==`/`!=`."
            )

    def _warn_risky_compare(self, node: ast.Compare) -> None:
        """Cảnh báo các so sánh số thực bằng đúng (`==`/`!=`) hoặc so sánh bằng `True/False`."""
        lineno = getattr(node, "lineno", "?")
        operands = [node.left] + list(node.comparators)
        for left_op, op, right_op in zip(operands, node.ops, operands[1:]):
            if not isinstance(op, (ast.Eq, ast.NotEq)):
                continue
            for side in (left_op, right_op):
                if isinstance(side, ast.Constant) and isinstance(side.value, float):
                    self.warnings.append(
                        f"Dòng {lineno}: So sánh số thực bằng `==`/`!=` có thể sai do sai số nhị phân "
                        "(0.1 + 0.2 != 0.3). Hãy dùng `gần_bằng(a, b)`."
                    )
                    break
            for side in (left_op, right_op):
                if isinstance(side, ast.Constant) and isinstance(side.value, bool):
                    self.warnings.append(
                        f"Dòng {lineno}: So sánh trực tiếp với `True`/`False` dễ sai; "
                        "hãy dùng `nếu x:` hoặc `nếu không x:`."
                    )
                    break

    # --- 3. Late-binding closure trong vòng lặp ---------------------------
    def _fix_loop_closures(self, node: ast.AST, body: list[ast.stmt]) -> None:
        loop_vars = _extract_target_names(getattr(node, "target", ast.Name(id="_")))
        if not loop_vars:
            return
        binder = _LoopClosureBinder(loop_vars)
        node.body = [binder.visit(stmt) for stmt in body]

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
        self.generic_visit(node)
        self._fix_loop_closures(node, node.body)
        return node

    # --- 4. Cảnh báo nhân bản nông danh sách lồng nhau --------------------
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.op, ast.Mult)
            and isinstance(node.left, ast.List)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, int)
            and node.right.value > 1
            and any(
                isinstance(
                    elt,
                    (
                        ast.List,
                        ast.Dict,
                        ast.Set,
                        ast.ListComp,
                        ast.DictComp,
                        ast.SetComp,
                        ast.BinOp,
                        ast.Call,
                        ast.Name,
                    ),
                )
                for elt in node.left.elts
            )
        ):
            self.warnings.append(
                f"Dòng {getattr(node, 'lineno', '?')}: nhân bản danh sách lồng nhau "
                "(`[[...]] * n`) tạo ra các tham chiếu dùng chung, không phải bản sao độc lập."
            )
        return node

    # --- 5. Cảnh báo gán chuỗi nhiều đích cho giá trị khả biến --------------
    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        if len(node.targets) > 1 and isinstance(
            node.value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)
        ):
            self.warnings.append(
                f"Dòng {getattr(node, 'lineno', '?')}: `a = b = [...]` khiến nhiều tên cùng "
                "trỏ vào một đối tượng khả biến; hãy tạo bản sao riêng cho từng tên."
            )
        return node

    # --- 6. Cảnh báo `range(len(x))` và sửa `open()` thiếu encoding ---------
    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Name)
            and node.args[0].func.id == "len"
        ):
            self.warnings.append(
                f"Dòng {getattr(node, 'lineno', '?')}: `range(len(x))` thường là dấu hiệu "
                "cần dùng `enumerate(x)` hoặc lặp trực tiếp `for phần_tử in x`."
            )
        self._fix_open_encoding(node)
        return node

    def _fix_open_encoding(self, node: ast.Call) -> None:
        """
        Thêm `encoding="utf-8"` cho `open()` mở tệp văn bản mà không chỉ định mã hóa.

        Trên Windows, `open("tệp.txt")` mặc định dùng bảng mã ANSI (cp1258/cp1252...),
        khiến tiếng Việt bị lỗi mojibake hoặc `UnicodeDecodeError`. Đây là một trong
        những "lỗi ngớ ngẩn" tốn thời gian nhất của Python với người Việt.
        """
        func = node.func
        is_open = (isinstance(func, ast.Name) and func.id == "open") or (
            isinstance(func, ast.Attribute) and func.attr == "open"
        )
        if not is_open:
            return
        if any(kw.arg == "encoding" for kw in node.keywords):
            return
        # Tham số vị trí thứ 4 trở đi đã có thể là encoding/errors/newline.
        if len(node.args) >= 4:
            return

        mode = "r"
        if len(node.args) >= 2:
            mode_arg = node.args[1]
            if isinstance(mode_arg, ast.Constant) and isinstance(mode_arg.value, str):
                mode = mode_arg.value
        for kw in node.keywords:
            if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                mode = kw.value.value
        if "b" in mode:
            return
        node.keywords.append(
            ast.keyword(arg="encoding", value=ast.Constant(value="utf-8"))
        )
        self.warnings.append(
            f"Dòng {getattr(node, 'lineno', '?')}: `open()` mở tệp văn bản thiếu `encoding` "
            "đã được bổ sung `encoding='utf-8'` để tránh lỗi tiếng Việt trên Windows."
        )

    # --- 7. Phát hiện walrus operator dùng sai ngữ cảnh --------------------
    def visit_NamedExpr(self, node: ast.NamedExpr) -> ast.AST:
        """Cảnh báo khi walrus operator (`:=`) xuất hiện ngoài ngữ cảnh được khuyến nghị."""
        self.generic_visit(node)
        # Walrus hợp lệ trong: comprehension, while, if — cảnh báo nếu gặp ở nơi khác
        # Chúng ta không thể kiểm tra cha trực tiếp từ node, nên chỉ ghi nhận
        # để caller xử lý; ở đây cảnh báo chung về khả năng dùng sai.
        self.warnings.append(
            f"Dòng {getattr(node, 'lineno', '?')}: walrus operator (`:=`) phát hiện. "
            "Chỉ dùng trong điều kiện `while`/`if` hoặc comprehension; "
            "tránh dùng trong biểu thức phức tạp vì giảm độ dễ đọc."
        )
        return node

    # --- 8. Phát hiện nối chuỗi str + str trong vòng lặp -------------------
    def _is_str_concat(self, node: ast.AST) -> bool:
        """Kiểm tra node có phải phép cộng chuỗi không."""
        return (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Add)
        ) or (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.BinOp)
            and isinstance(node.value.op, ast.Add)
        )

    @staticmethod
    def _là_biểu_thức_chuỗi(node: ast.AST) -> bool:
        """Đoán chắc chắn một biểu thức là chuỗi (tránh cảnh báo nhầm phép cộng số)."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, str)
        if isinstance(node, ast.JoinedStr):
            return True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "str":
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            return PythonBugFixer._là_biểu_thức_chuỗi(node.left)
        return False

    def _check_str_concat_in_loop(self, body: list[ast.stmt], lineno: int) -> None:
        """Duyệt thân vòng lặp để tìm nối chuỗi bằng `+`/`+=` (chỉ khi chắc chắn là chuỗi)."""
        for stmt in body:
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add):
                if not self._là_biểu_thức_chuỗi(stmt.value):
                    continue
                self.warnings.append(
                    f"Dòng {getattr(stmt, 'lineno', lineno)}: nối chuỗi bằng `+=` trong vòng lặp "
                    "tạo ra nhiều đối tượng string trung gian. "
                    "Hãy dùng `list.append()` rồi `''.join(danh_sách)` để tối ưu hiệu năng."
                )
            elif (
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.BinOp)
                and isinstance(stmt.value.op, ast.Add)
            ):
                if not (
                    self._là_biểu_thức_chuỗi(stmt.value.left)
                    or self._là_biểu_thức_chuỗi(stmt.value.right)
                ):
                    continue
                self.warnings.append(
                    f"Dòng {getattr(stmt, 'lineno', lineno)}: nối chuỗi bằng `+` trong vòng lặp "
                    "tạo ra nhiều đối tượng string trung gian. "
                    "Hãy dùng `list.append()` rồi `''.join(danh_sách)` để tối ưu hiệu năng."
                )

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        self._fix_loop_closures(node, node.body)
        self._check_str_concat_in_loop(node.body, getattr(node, "lineno", 0))
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        self._check_str_concat_in_loop(node.body, getattr(node, "lineno", 0))
        return node

    # --- 9. `x == None` -> `x is None` & so sánh thừa với dict.keys() ------
    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        operands = [node.left] + list(node.comparators)
        new_ops: list[ast.cmpop] = []
        changed = False
        for left_op, op, right_op in zip(operands, node.ops, operands[1:]):
            has_none = (
                (isinstance(left_op, ast.Constant) and left_op.value is None)
                or (isinstance(right_op, ast.Constant) and right_op.value is None)
            )
            if has_none and isinstance(op, ast.Eq):
                new_ops.append(ast.Is())
                changed = True
            elif has_none and isinstance(op, ast.NotEq):
                new_ops.append(ast.IsNot())
                changed = True
            else:
                new_ops.append(op)
        if changed:
            node.ops = new_ops
        self._warn_risky_compare(node)
        self._warn_identity_with_literal(node)
        # Phát hiện so sánh thừa với dict.keys() / dict.values()
        for comp in [node.left] + list(node.comparators):
            if (
                isinstance(comp, ast.Call)
                and isinstance(comp.func, ast.Attribute)
                and comp.func.attr in ("keys", "values", "items")
                and not comp.args
                and not comp.keywords
            ):
                self.warnings.append(
                    f"Dòng {getattr(node, 'lineno', '?')}: so sánh với `.{comp.func.attr}()` "
                    f"thường thừa. Với `.keys()` hãy so sánh trực tiếp với dict; "
                    f"với `.values()` hãy dùng `in dict.values()` hoặc chuyển thành `list`."
                )
        return node

    # --- 10. Phát hiện time.sleep() trong async context ---------------------
    def _check_time_sleep_in_async(self, body: list[ast.stmt], lineno: int) -> None:
        """Duyệt thân hàm async để tìm lời gọi `time.sleep()`."""
        for node in ast.walk(ast.Module(body=body, type_ignores=[])):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "sleep"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "time"
            ):
                self.warnings.append(
                    f"Dòng {getattr(node, 'lineno', lineno)}: `time.sleep()` được dùng trong "
                    "hàm async — sẽ chặn toàn bộ event loop. "
                    "Hãy dùng `await asyncio.sleep()` thay thế."
                )

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        self._check_time_sleep_in_async(node.body, getattr(node, "lineno", 0))
        return node

    # --- 10b. Tự sửa bẫy assert (điều_kiện, "thông_báo") -------------------
    def visit_Assert(self, node: ast.Assert) -> ast.AST:
        """Sửa bẫy Python assert 2-tuple: `assert (x > 0, 'msg')` luôn luôn đúng."""
        self.generic_visit(node)
        if isinstance(node.test, ast.Tuple) and len(node.test.elts) == 2 and node.msg is None:
            self.warnings.append(
                f"Dòng {getattr(node, 'lineno', '?')}: `assert (điều_kiện, thông_báo)` là bẫy kinh điển "
                "của Python (luôn luôn True vì tuple không rỗng). Kyn đã tự động sửa thành `assert điều_kiện, thông_báo`."
            )
            test_node, msg_node = node.test.elts
            node.test = test_node
            node.msg = msg_node
        return node

    # --- 11. Phát hiện global mutable state bị biến đổi trong hàm/method --
    # Chỉ cảnh báo khi biến global list/dict/set THỰC SỰ bị biến đổi bên trong
    # một hàm/method: gọi phương thức biến đổi (append/extend/pop/remove/clear/
    # update/add/setdefault), gán phần tử/attribute, `+=`, hoặc `global` + gán
    # lại. Biến chỉ đọc (chỉ truyền vào hàm khác, lặp, in, None-check...) KHÔNG
    # cảnh báo — tránh false positive như dict cấu hình dùng một lần ở demo.
    _PHƯƠNG_THỨC_BIẾN_ĐỔI = {
        "append",
        "extend",
        "pop",
        "remove",
        "clear",
        "update",
        "add",
        "setdefault",
    }

    @staticmethod
    def _tên_biến_của_đích(target: ast.AST) -> list[str]:
        """Tên gốc của đích gán (bóc mọi `x[k]`/`x.attr` lồng nhau)."""
        gốc = target
        while isinstance(gốc, (ast.Subscript, ast.Attribute)):
            gốc = gốc.value
        if isinstance(gốc, ast.Name):
            return [gốc.id]
        if isinstance(gốc, (ast.Tuple, ast.List)):
            tên: list[str] = []
            for phần in gốc.elts:
                tên.extend(PythonBugFixer._tên_biến_của_đích(phần))
            return tên
        return []

    @staticmethod
    def _walk_không_lồng_hàm(node: ast.AST):
        """Duyệt cây nhưng không xuống hàm/class/lambda con (xóa phạm vi)."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        yield node
        for node_con in ast.iter_child_nodes(node):
            yield from PythonBugFixer._walk_không_lồng_hàm(node_con)

    @staticmethod
    def _tìm_global_bị_biến_đổi(tree: ast.AST, names: set[str]) -> set[str]:
        """Tìm ứng viên bị biến đổi trong hàm/method (có phân tích phạm vi).

        Mỗi frame lưu bound/global; sự kiện ghi frame index. Hậu xử lý: sự kiện
        trong frame mà tên bị bound cục bộ (và không khai báo `global`) là chạm
        biến cục bộ, không phải global; `global` + gán lại thì tính là biến đổi.
        """
        sự_kiện: list[tuple[int, str]] = []
        khung: list[dict[str, set[str]]] = []
        stack: list[int] = []

        class _Quét(ast.NodeVisitor):
            def _vào_hàm(self, node: ast.AST) -> None:
                global_ở_hàm: set[str] = set()
                for stmt in node.body:  # type: ignore[attr-defined]
                    for sub in PythonBugFixer._walk_không_lồng_hàm(stmt):
                        if isinstance(sub, ast.Global):
                            global_ở_hàm.update(sub.names)
                khung.append({"global": global_ở_hàm, "bound": set()})
                stack.append(len(khung) - 1)
                self.generic_visit(node)
                stack.pop()

            visit_FunctionDef = _vào_hàm
            visit_AsyncFunctionDef = _vào_hàm

            def visit_Lambda(self, node: ast.Lambda) -> None:
                khung.append({"global": set(), "bound": set()})
                stack.append(len(khung) - 1)
                self.generic_visit(node)
                stack.pop()

            def _ghi_sự_kiện(self, tên: str) -> None:
                if tên in names and stack:
                    sự_kiện.append((stack[-1], tên))

            def _ghi_bound(self, tên: str) -> None:
                if stack:
                    khung[stack[-1]]["bound"].add(tên)

            def visit_Call(self, node: ast.Call) -> None:
                func = node.func
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr in PythonBugFixer._PHƯƠNG_THỨC_BIẾN_ĐỔI
                    and isinstance(func.value, ast.Name)
                ):
                    self._ghi_sự_kiện(func.value.id)
                self.generic_visit(node)

            def _xử_lý_đích_gán(self, target: ast.AST, *, tăng: bool = False) -> None:
                if isinstance(target, ast.Name):
                    self._ghi_bound(target.id)
                    if tăng:
                        self._ghi_sự_kiện(target.id)  # `name += ...` biến đổi tại chỗ
                elif isinstance(target, (ast.Subscript, ast.Attribute)):
                    for tên in PythonBugFixer._tên_biến_của_đích(target):
                        self._ghi_sự_kiện(tên)  # gán phần tử/attribute
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for phần in target.elts:
                        self._xử_lý_đích_gán(phần, tăng=tăng)

            def visit_Assign(self, node: ast.Assign) -> None:
                for target in node.targets:
                    self._xử_lý_đích_gán(target)
                self.generic_visit(node)

            def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
                self._xử_lý_đích_gán(node.target)
                self.generic_visit(node)

            def visit_AugAssign(self, node: ast.AugAssign) -> None:
                self._xử_lý_đích_gán(node.target, tăng=True)
                self.generic_visit(node)

            def visit_For(self, node: ast.For) -> None:
                self._xử_lý_đích_gán(node.target)
                self.generic_visit(node)

            visit_AsyncFor = visit_For

            def visit_With(self, node: ast.With) -> None:
                for item in node.items:
                    if item.optional_vars is not None:
                        self._xử_lý_đích_gán(item.optional_vars)
                self.generic_visit(node)

            visit_AsyncWith = visit_With

            def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
                if isinstance(node.target, ast.Name):
                    self._ghi_bound(node.target.id)
                self.generic_visit(node)

        _Quét().visit(tree)

        mutated: set[str] = set()
        for i, khung_i in enumerate(khung):
            # `global tên` + gán lại tên trong cùng hàm → biến đổi global.
            for tên in khung_i["global"] & khung_i["bound"] & names:
                mutated.add(tên)
        for i, tên in sự_kiện:
            khung_i = khung[i]
            if tên in khung_i["global"] or tên not in khung_i["bound"]:
                mutated.add(tên)
        return mutated

    def visit_Module(self, node: ast.Module) -> ast.AST:
        """Phát hiện biến global ở module level được gán list/dict (và bị biến đổi)."""
        self.generic_visit(node)
        ứng_viên: list[tuple[str, ast.stmt]] = []
        for stmt in node.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and isinstance(
                        stmt.value, (ast.List, ast.Dict, ast.Set)
                    ):
                        kind_vn = {"List": "danh sách", "Dict": "từ điển", "Set": "tập hợp"}.get(
                            type(stmt.value).__name__, type(stmt.value).__name__
                        )
                        ứng_viên.append((target.id, stmt))
        if ứng_viên:
            đã_biến_đổi = self._tìm_global_bị_biến_đổi(node, {n for n, _ in ứng_viên})
            for name, stmt in ứng_viên:
                if name not in đã_biến_đổi:
                    continue
                kind_vn = {"List": "danh sách", "Dict": "từ điển", "Set": "tập hợp"}.get(
                    type(stmt.value).__name__ if isinstance(stmt, ast.Assign) else "List",
                    "danh sách",
                )
                self.warnings.append(
                    f"Dòng {getattr(stmt, 'lineno', '?')}: biến global `{name}` "
                    f"là {kind_vn} khả biến (mutable) — chia sẻ trạng thái giữa các "
                    "module/thread có thể gây lỗi khó tái hiện. "
                    "Hãy dùng hằng (tuple/frozenset) hoặc đóng gói trong class."
                )
        return node

    def fix(self, tree: ast.AST) -> ast.AST:
        """Chạy toàn bộ bộ sửa lỗi và trả về cây AST đã biến đổi."""
        fixed = self.visit(tree)
        ast.fix_missing_locations(fixed)
        return fixed


def apply_python_bug_fixes(tree: ast.AST) -> tuple[ast.AST, list[str]]:
    """Áp dụng `PythonBugFixer` và trả về `(tree, warnings)`."""
    fixer = PythonBugFixer()
    fixed = fixer.fix(tree)
    return fixed, list(fixer.warnings)


# ---------------------------------------------------------------------------
# Hàm runtime tiếng Việt giúp tránh các bẫy còn lại của Python
# ---------------------------------------------------------------------------
def làm_tròn(gia_tri: float, chu_so: int = 0) -> float | int:
    """Làm tròn nửa lên (half-up) thay vì làm tròn chẵn kiểu `round()` của Python."""
    if not isinstance(gia_tri, (int, float)) or isinstance(gia_tri, bool):
        raise TypeError("làm_tròn() chỉ nhận số thực hoặc số nguyên.")
    quant = Decimal(1).scaleb(-chu_so)
    rounded = Decimal(str(gia_tri)).quantize(quant, rounding=ROUND_HALF_UP)
    return int(rounded) if chu_so == 0 else float(rounded)


def gần_bằng(a: float, b: float, nguong: float = 1e-9) -> bool:
    """So sánh hai số thực với sai số cho phép, tránh bẫy `0.1 + 0.2 != 0.3`."""
    return math.isclose(a, b, rel_tol=nguong, abs_tol=nguong)


def chia_an_toàn(a: float, b: float, mac_dinh: Any = None) -> Any:
    """Chia an toàn: trả về `mac_dinh` thay vì ném `ZeroDivisionError` khi mẫu bằng 0."""
    try:
        return a / b
    except ZeroDivisionError:
        return mac_dinh


def lấy_an_toàn(dãy: Sequence[Any], chỉ_số: int, mac_dinh: Any = None) -> Any:
    """
    Lấy phần tử an toàn: hỗ trợ chỉ số âm kiểu Python nhưng trả `mac_dinh`
    thay vì ném `IndexError` khi vượt phạm vi.
    """
    try:
        return dãy[chỉ_số]
    except (IndexError, KeyError, TypeError):
        return mac_dinh


def sắp_xếp_an_toàn(
    dãy: Iterable[Any], ngược: bool = False
) -> list[Any]:
    """
    Sắp xếp an toàn với dữ liệu lẫn lộn `None`, số và chuỗi.
    `None` luôn đứng cuối; các giá trị còn lại so sánh theo `str` khi khác kiểu.
    """
    items = list(dãy)
    numbers = [
        value for value in items
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    texts = [
        value for value in items
        if value is not None
        and not (isinstance(value, (int, float)) and not isinstance(value, bool))
    ]
    nones = [value for value in items if value is None]
    return (
        sorted(numbers, reverse=ngược)
        + sorted(texts, key=str, reverse=ngược)
        + nones
    )


def in_an_toàn(*gia_tri: Any, sep: str = " ", end: str = "\n") -> None:
    """In ra màn hình, tự rút gọn nhiễu số thực (`0.30000000000000004` -> `0.3`)."""
    def fmt(value: Any) -> Any:
        if isinstance(value, float):
            trimmed = round(value, 12)
            if trimmed == int(trimmed) and abs(trimmed) < 1e16:
                return str(int(trimmed)) if trimmed == value else repr(trimmed)
            return repr(trimmed)
        return value

    print(*(fmt(v) for v in gia_tri), sep=sep, end=end)


def _nhập_giá_trị(câu_hỏi: str, kieu: type) -> Any:
    """Đọc dữ liệu từ bàn phím và ép kiểu, tự hỏi lại khi nhập sai thay vì crash."""
    while True:
        raw = input(câu_hỏi)
        try:
            if kieu is bool:
                return raw.strip().lower() in ("c", "co", "có", "d", "đ", "dung", "đúng", "y", "yes", "1", "true")
            return kieu(raw.strip())
        except (TypeError, ValueError):
            print(f"Giá trị {raw!r} không hợp lệ cho kiểu {kieu.__name__}. Vui lòng nhập lại.")


def nhập_số_nguyên(câu_hỏi: str = "") -> int:
    """`int(input())` an toàn: tự hỏi lại khi người dùng nhập không phải số nguyên."""
    return _nhập_giá_trị(câu_hỏi, int)


def nhập_số_thực(câu_hỏi: str = "") -> float:
    """`float(input())` an toàn: tự hỏi lại khi người dùng nhập không phải số thực."""
    return _nhập_giá_trị(câu_hỏi, float)


def nhập_đúng_sai(câu_hỏi: str = "") -> bool:
    """Đọc câu trả lời đúng/sai (`c/k`, `có/không`, `yes/no`)."""
    return _nhập_giá_trị(câu_hỏi, bool)


def nối_chuỗi(*gia_tri: Any, sep: str = "") -> str:
    """Nối nhiều giá trị thành chuỗi, tự đổi số/đối tượng sang chữ thay vì báo TypeError."""
    return sep.join(str(value) for value in gia_tri)


def mở_tệp(
    đường_dẫn: Any,
    chế_độ: str = "r",
    mã_hóa: str = "utf-8",
    **tùy_chọn: Any,
):
    """`open()` an toàn cho tiếng Việt: mặc định UTF-8 thay vì bảng mã ANSI của Windows."""
    if "b" in chế_độ:
        return open(đường_dẫn, chế_độ, **tùy_chọn)  # noqa: W011  (binary mode, khong can encoding)
    return open(đường_dẫn, chế_độ, encoding=mã_hóa, **tùy_chọn)


def đọc_tệp(đường_dẫn: Any, mã_hóa: str = "utf-8") -> str:
    """Đọc toàn bộ tệp văn bản với UTF-8, không cần quản lý `with`/`close`."""
    with open(đường_dẫn, "r", encoding=mã_hóa) as tệp:
        return tệp.read()


def ghi_tệp(đường_dẫn: Any, nội_dung: str, mã_hóa: str = "utf-8") -> int:
    """Ghi đè toàn bộ tệp văn bản với UTF-8; trả về số ký tự đã ghi."""
    with open(đường_dẫn, "w", encoding=mã_hóa) as tệp:
        return tệp.write(nội_dung)


def ghi_thêm_tệp(đường_dẫn: Any, nội_dung: str, mã_hóa: str = "utf-8") -> int:
    """Ghi nối thêm vào cuối tệp văn bản với UTF-8; trả về số ký tự đã ghi."""
    with open(đường_dẫn, "a", encoding=mã_hóa) as tệp:
        return tệp.write(nội_dung)


def chặn_giá_trị(gia_tri: float, nho: float, lon: float) -> float:
    """Chặn giá trị trong khoảng `[nho, lon]` (clamp), tránh chỉnh tay bằng if lồng nhau."""
    if nho > lon:
        nho, lon = lon, nho
    return max(nho, min(lon, gia_tri))


def bình_phương(gia_tri: float) -> float:
    """Bình phương `gia_tri`; viết `bình_phương(x)` thay vì `x ** 2`."""
    return gia_tri * gia_tri


def căn_bậc_hai(gia_tri: float) -> float:
    """Căn bậc hai an toàn: trả `0.0` cho số âm thay vì ném `ValueError`."""
    if gia_tri < 0:
        return 0.0
    return math.sqrt(gia_tri)


def chuyển_số_an_toàn(chuoi: Any, mac_dinh: Any = 0) -> Any:
    """Đổi chuỗi sang số (int nếu được, ngược lại float); trả `mac_dinh` khi không hợp lệ."""
    if isinstance(chuoi, (int, float)) and not isinstance(chuoi, bool):
        return chuoi
    if not isinstance(chuoi, str):
        return mac_dinh
    text = chuoi.strip().replace(",", ".").replace(" ", "").replace("\u00a0", "")
    if not text:
        return mac_dinh
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return mac_dinh


def gộp_từ_điển(*các_từ_điển: Any) -> dict:
    """Gộp nhiều từ điển thành một từ điển mới (không sửa từ điển gốc)."""
    ket_qua: dict = {}
    for tđ in các_từ_điển:
        if tđ:
            ket_qua.update(tđ)
    return ket_qua


def đếm_phần_tử(dãy: Iterable[Any]) -> Counter:
    """Đếm số lần xuất hiện của từng phần tử, trả về `Counter`."""
    return Counter(dãy)


def xóa_an_toàn(dãy: Any, gia_tri: Any) -> bool:
    """Xóa phần tử nếu có; trả `True/False` thay vì ném `ValueError` khi không tìm thấy."""
    try:
        dãy.remove(gia_tri)
        return True
    except (ValueError, TypeError):
        return False


số_thực_chính_xác = Decimal


def cộng_chính_xác(*gia_tri: Any) -> Decimal:
    """Cộng chính xác bằng `Decimal` (dùng cho tiền tệ), tránh sai số nhị phân."""
    total = Decimal(0)
    for value in gia_tri:
        total += Decimal(str(value))
    return total


def trung_bình_chính_xác(dãy: Iterable[Any]) -> Decimal:
    """Tính trung bình cộng chính xác bằng `Decimal`."""
    values = [Decimal(str(v)) for v in dãy]
    if not values:
        raise ValueError("Không thể tính trung bình của dãy rỗng.")
    return sum(values) / Decimal(len(values))


# ---------------------------------------------------------------------------
# Hàm runtime mở rộng v6.0.0 (nay thuộc v1.0.0) — tiện ích JSON, CSV, HTTP, logging, datetime,
# mã hóa, UUID, format số, chuỗi, dedup, flatten
# ---------------------------------------------------------------------------

def tìm_kiếm_an_toàn(
    dãy: Iterable[Any],
    điều_kiện: Any,
    mặc_định: Any | None = None,
) -> Any | None:
    """
    Tìm phần tử đầu tiên thỏa điều kiện trong dãy, trả về `mặc_định` nếu không tìm thấy.

    Thay thế mẫu ``next(filter(điều_kiện, dãy), mặc_định)`` dễ đọc hơn.

    Args:
        dãy: Dãy hoặc iterable cần tìm kiếm.
        điều_kiện: Hàm nhận một phần tử, trả về bool.
        mặc_định: Giá trị trả về khi không tìm thấy (mặc định ``None``).

    Returns:
        Phần tử đầu tiên thỏa điều kiện hoặc ``mặc_định``.
    """
    return next(filter(điều_kiện, dãy), mặc_định)


def lọc_an_toàn(dãy: Iterable[Any], điều_kiện: Any) -> list[Any]:
    """
    Lọc dãy theo điều kiện và trả về list kết quả.

    Bọc ``filter()`` trả về ``list`` ngay lập tức, tránh các lỗi "iterator đã dùng".

    Args:
        dãy: Dãy hoặc iterable đầu vào.
        điều_kiện: Hàm nhận một phần tử, trả về bool.

    Returns:
        Danh sách phần tử thỏa điều kiện.
    """
    return list(filter(điều_kiện, dãy))


def ánh_xạ_an_toàn(dãy: Iterable[Any], hàm: Any) -> list[Any]:
    """
    Áp dụng hàm lên từng phần tử, bỏ qua phần tử gây lỗi, trả về list.

    Args:
        dãy: Dãy hoặc iterable đầu vào.
        hàm: Hàm biến đổi mỗi phần tử.

    Returns:
        Danh sách kết quả (không bao gồm phần tử gây ngoại lệ).
    """
    kết_quả: list[Any] = []
    for phần_tử in dãy:
        try:
            kết_quả.append(hàm(phần_tử))
        except Exception:
            # API "an toàn" cố ý bỏ phần tử lỗi; caller có thể dùng map/filter gốc
            # nếu cần thấy ngoại lệ.
            continue
    return kết_quả


def đọc_json(đường_dẫn: Any, mã_hóa: str = "utf-8") -> Any:
    """
    Đọc file JSON và trả về đối tượng Python.

    Args:
        đường_dẫn: Đường dẫn file JSON.
        mã_hóa: Bảng mã ký tự (mặc định ``"utf-8"``).

    Returns:
        Đối tượng Python tương ứng (dict, list, v.v.).

    Raises:
        FileNotFoundError: Khi file không tồn tại.
        json.JSONDecodeError: Khi nội dung không hợp lệ.
    """
    import json
    with open(đường_dẫn, "r", encoding=mã_hóa) as _f:
        return json.load(_f)


def ghi_json(
    đường_dẫn: Any,
    dữ_liệu: Any,
    thụt_lề: int = 2,
    mã_hóa: str = "utf-8",
) -> None:
    """
    Ghi đối tượng Python ra file JSON với định dạng đẹp.

    Args:
        đường_dẫn: Đường dẫn file đích.
        dữ_liệu: Đối tượng Python có thể serialize thành JSON.
        thụt_lề: Số khoảng trắng thụt lề (mặc định ``2``).
        mã_hóa: Bảng mã ký tự (mặc định ``"utf-8"``).
    """
    import json
    with open(đường_dẫn, "w", encoding=mã_hóa) as _f:
        json.dump(dữ_liệu, _f, indent=thụt_lề, ensure_ascii=False)


def đọc_csv(
    đường_dẫn: Any,
    có_tiêu_đề: bool = True,
    mã_hóa: str = "utf-8",
) -> list[Any]:
    """
    Đọc file CSV và trả về danh sách dict (khi ``có_tiêu_đề=True``) hoặc danh sách list.

    Args:
        đường_dẫn: Đường dẫn file CSV.
        có_tiêu_đề: Nếu ``True`` dòng đầu được dùng làm key dict (mặc định ``True``).
        mã_hóa: Bảng mã ký tự (mặc định ``"utf-8"``).

    Returns:
        ``list[dict]`` khi ``có_tiêu_đề=True``, ``list[list]`` khi ``False``.
    """
    import csv
    with open(đường_dẫn, "r", encoding=mã_hóa, newline="") as _f:
        if có_tiêu_đề:
            return list(csv.DictReader(_f))
        return list(csv.reader(_f))


def ghi_csv(
    đường_dẫn: Any,
    dữ_liệu: list[Any],
    tiêu_đề: list[str] | None = None,
    mã_hóa: str = "utf-8",
) -> None:
    """
    Ghi danh sách dict hoặc list ra file CSV.

    Args:
        đường_dẫn: Đường dẫn file đích.
        dữ_liệu: Danh sách dict hoặc list các hàng.
        tiêu_đề: Danh sách tên cột. Nếu ``None`` và ``dữ_liệu`` là ``list[dict]``,
                 lấy key của phần tử đầu tiên.
        mã_hóa: Bảng mã ký tự (mặc định ``"utf-8"``).
    """
    import csv
    with open(đường_dẫn, "w", encoding=mã_hóa, newline="") as _f:
        if dữ_liệu and isinstance(dữ_liệu[0], dict):
            cột = tiêu_đề or list(dữ_liệu[0].keys())
            w = csv.DictWriter(_f, fieldnames=cột)
            w.writeheader()
            w.writerows(dữ_liệu)
        else:
            w2 = csv.writer(_f)
            if tiêu_đề:
                w2.writerow(tiêu_đề)
            w2.writerows(dữ_liệu)


def gửi_yêu_cầu_http(
    url: str,
    phương_thức: str = "GET",
    dữ_liệu: Any | None = None,
    tiêu_đề: dict[str, str] | None = None,
    thời_gian_chờ: int = 10,
) -> dict[str, Any]:
    """
    Gửi yêu cầu HTTP đơn giản dùng ``urllib`` (stdlib, không cần ``requests``).

    Args:
        url: Địa chỉ URL đích.
        phương_thức: Phương thức HTTP (``"GET"``, ``"POST"``, v.v.).
        dữ_liệu: Dữ liệu gửi kèm (dict hoặc bytes). Dict sẽ được encode thành JSON.
        tiêu_đề: Dict các header HTTP bổ sung.
        thời_gian_chờ: Thời gian chờ tối đa tính bằng giây (mặc định ``10``).

    Returns:
        Dict ``{"status": int, "body": str, "headers": dict}``.
    """
    import json as _json
    import urllib.error
    import urllib.parse
    import urllib.request

    _scheme = urllib.parse.urlsplit(str(url)).scheme.lower()
    if _scheme not in ("http", "https"):
        raise ValueError(f"Chỉ hỗ trợ giao thức http/https (nhận '{_scheme}').")

    _body: bytes | None = None
    _headers: dict[str, str] = dict(tiêu_đề) if tiêu_đề is not None else {}
    if dữ_liệu is not None:
        if isinstance(dữ_liệu, (dict, list)):
            _body = _json.dumps(dữ_liệu, ensure_ascii=False).encode("utf-8")
            _headers.setdefault("Content-Type", "application/json; charset=utf-8")
        elif isinstance(dữ_liệu, bytes):
            _body = dữ_liệu
        else:
            _body = str(dữ_liệu).encode("utf-8")

    req = urllib.request.Request(
        url, data=_body, headers=_headers, method=phương_thức.upper()
    )
    try:
        with urllib.request.urlopen(req, timeout=thời_gian_chờ) as resp:
            return {
                "status": resp.status,
                "body": resp.read().decode("utf-8", errors="replace"),
                "headers": dict(resp.headers),
            }
    except urllib.error.HTTPError as e:
        return {
            "status": e.code,
            "body": e.read().decode("utf-8", errors="replace"),
            "headers": dict(e.headers),
        }


def ghi_nhật_ký(
    thông_điệp: str,
    mức_độ: str = "INFO",
    tên_nhật_ký: str = "kyn",
) -> None:
    """
    Ghi log bằng module ``logging`` stdlib.

    Args:
        thông_điệp: Nội dung thông điệp cần ghi.
        mức_độ: Mức độ log: ``"DEBUG"``, ``"INFO"``, ``"WARNING"``, ``"ERROR"``, ``"CRITICAL"``.
        tên_nhật_ký: Tên logger (mặc định ``"kyn"``).
    """
    import logging
    _logger = logging.getLogger(tên_nhật_ký)
    if not _logger.handlers:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        )
    getattr(_logger, mức_độ.lower(), _logger.info)(thông_điệp)


def chuyển_ngày_an_toàn(
    chuỗi_ngày: str,
    định_dạng: str = "%d/%m/%Y",
) -> Any | None:
    """
    Chuyển chuỗi thành ``datetime`` an toàn, trả về ``None`` khi không hợp lệ.

    Args:
        chuỗi_ngày: Chuỗi ngày cần chuyển đổi.
        định_dạng: Định dạng strptime (mặc định ``"%d/%m/%Y"``).

    Returns:
        Đối tượng ``datetime.datetime`` hoặc ``None``.
    """
    import datetime
    try:
        return datetime.datetime.strptime(chuỗi_ngày, định_dạng)
    except (ValueError, TypeError):
        return None


def định_dạng_ngày(ngày: Any, định_dạng: str = "%d/%m/%Y") -> str:
    """
    Định dạng đối tượng ``datetime`` thành chuỗi theo kiểu Việt Nam.

    Args:
        ngày: Đối tượng ``datetime.datetime`` hoặc ``datetime.date``.
        định_dạng: Định dạng strftime (mặc định ``"%d/%m/%Y"``).

    Returns:
        Chuỗi ngày theo định dạng chỉ định.

    Raises:
        TypeError: Khi ``ngày`` không phải datetime/date.
    """
    return ngày.strftime(định_dạng)


def so_sánh_ngày(ngày1: Any, ngày2: Any) -> int:
    """
    So sánh hai đối tượng ``datetime``, trả về ``-1``, ``0`` hoặc ``1``.

    Args:
        ngày1: Datetime thứ nhất.
        ngày2: Datetime thứ hai.

    Returns:
        ``-1`` nếu ``ngày1 < ngày2``, ``0`` nếu bằng nhau, ``1`` nếu ``ngày1 > ngày2``.
    """
    if ngày1 < ngày2:
        return -1
    if ngày1 > ngày2:
        return 1
    return 0


def băm_chuỗi(chuỗi: str, thuật_toán: str = "sha256") -> str:
    """
    Tính hash của chuỗi bằng ``hashlib``.

    Args:
        chuỗi: Chuỗi cần băm.
        thuật_toán: Tên thuật toán hash (``"sha256"``, ``"md5"``, ``"sha1"``, v.v.).

    Returns:
        Chuỗi hex của giá trị hash.
    """
    import hashlib
    h = hashlib.new(thuật_toán)
    h.update(chuỗi.encode("utf-8"))
    return h.hexdigest()


def mã_hóa_base64(dữ_liệu: Any) -> str:
    """
    Mã hóa dữ liệu sang Base64.

    Args:
        dữ_liệu: Bytes hoặc chuỗi cần mã hóa (chuỗi sẽ được encode UTF-8).

    Returns:
        Chuỗi Base64 (ASCII).
    """
    import base64
    if isinstance(dữ_liệu, str):
        dữ_liệu = dữ_liệu.encode("utf-8")
    return base64.b64encode(dữ_liệu).decode("ascii")


def giải_mã_base64(chuỗi_mã_hóa: str) -> bytes:
    """
    Giải mã chuỗi Base64 trở về bytes gốc.

    Args:
        chuỗi_mã_hóa: Chuỗi Base64 cần giải mã.

    Returns:
        Dữ liệu bytes gốc.
    """
    import base64
    return base64.b64decode(chuỗi_mã_hóa)


def tạo_uuid() -> str:
    """
    Tạo UUID phiên bản 4 (ngẫu nhiên) dạng chuỗi.

    Returns:
        Chuỗi UUID dạng ``"xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx"``.
    """
    import uuid
    return str(uuid.uuid4())


def định_dạng_số(
    số: Any,
    số_chữ_số: int = 2,
    dấu_phân_cách: str = ",",
) -> str:
    """
    Định dạng số theo kiểu Việt Nam (dấu phẩy ngăn cách phần nghìn, chấm thập phân).

    Args:
        số: Giá trị số cần định dạng.
        số_chữ_số: Số chữ số sau dấu thập phân (mặc định ``2``).
        dấu_phân_cách: Ký tự ngăn cách phần nghìn (mặc định ``","``).

    Returns:
        Chuỗi đã định dạng, ví dụ ``"1,234,567.89"``.
    """
    try:
        f = float(số)
    except (TypeError, ValueError):
        return str(số)
    formatted = f"{f:,.{số_chữ_số}f}"
    if dấu_phân_cách != ",":
        formatted = formatted.replace(",", dấu_phân_cách)
    return formatted


def cắt_chuỗi_an_toàn(
    chuỗi: str,
    tối_đa: int,
    hậu_tố: str = "...",
) -> str:
    """
    Cắt chuỗi về độ dài tối đa, thêm hậu tố nếu bị cắt.

    Args:
        chuỗi: Chuỗi đầu vào.
        tối_đa: Độ dài tối đa (tính cả hậu tố).
        hậu_tố: Chuỗi thêm vào cuối khi cắt (mặc định ``"..."``).

    Returns:
        Chuỗi đã cắt hoặc nguyên vẹn nếu không vượt ``tối_đa``.
    """
    if not isinstance(chuỗi, str):
        chuỗi = str(chuỗi)
    if len(chuỗi) <= tối_đa:
        return chuỗi
    return chuỗi[: max(0, tối_đa - len(hậu_tố))] + hậu_tố


def loại_bỏ_trùng(dãy: Iterable[Any], giữ_thứ_tự: bool = True) -> list[Any]:
    """
    Loại bỏ phần tử trùng lặp khỏi dãy.

    Args:
        dãy: Dãy hoặc iterable đầu vào.
        giữ_thứ_tự: Nếu ``True`` giữ thứ tự xuất hiện đầu tiên (mặc định ``True``).
                    Nếu ``False`` có thể nhanh hơn nhưng thứ tự không đảm bảo.

    Returns:
        Danh sách không có phần tử trùng.
    """
    if giữ_thứ_tự:
        seen: set[Any] = set()
        kết_quả: list[Any] = []
        for phần_tử in dãy:
            try:
                _key = phần_tử
                if _key not in seen:
                    seen.add(_key)
                    kết_quả.append(phần_tử)
            except TypeError:
                # Phần tử không hashable: so sánh theo giá trị
                if phần_tử not in kết_quả:
                    kết_quả.append(phần_tử)
        return kết_quả
    return list(set(dãy))


def phẳng_hóa(dãy_lồng: Iterable[Any], độ_sâu: int = 1) -> list[Any]:
    """
    Làm phẳng danh sách lồng nhau đến độ sâu chỉ định.

    Args:
        dãy_lồng: Danh sách lồng nhau cần làm phẳng.
        độ_sâu: Số cấp độ lồng cần làm phẳng (mặc định ``1``).
                Dùng ``-1`` để làm phẳng hoàn toàn (không giới hạn độ sâu).

    Returns:
        Danh sách đã làm phẳng.

    Examples:
        >>> phẳng_hóa([[1, 2], [3, [4, 5]]])
        [1, 2, 3, [4, 5]]
        >>> phẳng_hóa([[1, [2, [3]]], [4]], độ_sâu=-1)
        [1, 2, 3, 4]
    """
    def _flat(seq: Iterable[Any], depth: int) -> list[Any]:
        result: list[Any] = []
        for item in seq:
            if (depth != 0) and isinstance(item, (list, tuple)):
                result.extend(_flat(item, depth - 1))
            else:
                result.append(item)
        return result

    return _flat(dãy_lồng, độ_sâu)


def tạo_ma_trận(hàng: int, cột: int, giá_trị: Any = 0) -> list[list[Any]]:
    """
    Tạo ma trận 2 chiều độc lập [hàng x cột], tránh bẫy nhân bản nông của Python `[[0]*cột]*hàng`.
    """
    import copy
    return [[copy.deepcopy(giá_trị) for _ in range(cột)] for _ in range(hàng)]


def sao_chép_sâu(đối_tượng: Any) -> Any:
    """Sao chép sâu hoàn toàn độc lập (deep copy)."""
    import copy
    return copy.deepcopy(đối_tượng)


def đọc_dòng_tệp(đường_dẫn: Any, mã_hóa: str = "utf-8") -> list[str]:
    """Đọc tệp văn bản trả về danh sách các dòng đã cắt bỏ ký tự xuống dòng."""
    with open(đường_dẫn, "r", encoding=mã_hóa) as f:
        return [line.rstrip("\r\n") for line in f]


def tồn_tại_tệp(đường_dẫn: Any) -> bool:
    """Kiểm tra tệp có tồn tại an toàn hay không."""
    import pathlib
    return pathlib.Path(đường_dẫn).is_file()


def tồn_tại_thư_mục(đường_dẫn: Any) -> bool:
    """Kiểm tra thư mục có tồn tại an toàn hay không."""
    import pathlib
    return pathlib.Path(đường_dẫn).is_dir()


PYTHON_FIX_HELPERS: dict[str, Any] = {
    "mở_tệp": mở_tệp,
    "đọc_tệp": đọc_tệp,
    "đọc_dòng_tệp": đọc_dòng_tệp,
    "ghi_tệp": ghi_tệp,
    "ghi_thêm_tệp": ghi_thêm_tệp,
    "tồn_tại_tệp": tồn_tại_tệp,
    "tồn_tại_thư_mục": tồn_tại_thư_mục,
    "chặn_giá_trị": chặn_giá_trị,
    "bình_phương": bình_phương,
    "căn_bậc_hai": căn_bậc_hai,
    "chuyển_số_an_toàn": chuyển_số_an_toàn,
    "gộp_từ_điển": gộp_từ_điển,
    "đếm_phần_tử": đếm_phần_tử,
    "làm_tròn": làm_tròn,
    "gần_bằng": gần_bằng,
    "chia_an_toàn": chia_an_toàn,
    "lấy_an_toàn": lấy_an_toàn,
    "sắp_xếp_an_toàn": sắp_xếp_an_toàn,
    "in_an_toàn": in_an_toàn,
    "số_thực_chính_xác": số_thực_chính_xác,
    "cộng_chính_xác": cộng_chính_xác,
    "trung_bình_chính_xác": trung_bình_chính_xác,
    "nhập_số_nguyên": nhập_số_nguyên,
    "nhập_số_thực": nhập_số_thực,
    "nhập_đúng_sai": nhập_đúng_sai,
    "nối_chuỗi": nối_chuỗi,
    "xóa_an_toàn": xóa_an_toàn,
    "tìm_kiếm_an_toàn": tìm_kiếm_an_toàn,
    "lọc_an_toàn": lọc_an_toàn,
    "ánh_xạ_an_toàn": ánh_xạ_an_toàn,
    "đọc_json": đọc_json,
    "ghi_json": ghi_json,
    "đọc_csv": đọc_csv,
    "ghi_csv": ghi_csv,
    "gửi_yêu_cầu_http": gửi_yêu_cầu_http,
    "ghi_nhật_ký": ghi_nhật_ký,
    "chuyển_ngày_an_toàn": chuyển_ngày_an_toàn,
    "định_dạng_ngày": định_dạng_ngày,
    "so_sánh_ngày": so_sánh_ngày,
    "băm_chuỗi": băm_chuỗi,
    "mã_hóa_base64": mã_hóa_base64,
    "giải_mã_base64": giải_mã_base64,
    "tạo_uuid": tạo_uuid,
    "định_dạng_số": định_dạng_số,
    "cắt_chuỗi_an_toàn": cắt_chuỗi_an_toàn,
    "loại_bỏ_trùng": loại_bỏ_trùng,
    "phẳng_hóa": phẳng_hóa,
    "tạo_ma_trận": tạo_ma_trận,
    "sao_chép_sâu": sao_chép_sâu,
}


def get_fixer_fingerprint() -> str:
    """Dấu vân tay cấu hình bộ sửa lỗi, dùng cho khóa bộ nhớ đệm."""
    import hashlib

    payload = f"fixer:{FIXER_VERSION}:{sorted(PYTHON_FIX_HELPERS)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
