"""
Lá chắn Cây Cú pháp Trừu tượng (`KynASTSanitizer`) bảo vệ ngữ nghĩa thời gian chạy (`kyn/shield.py`).

4 Lá chắn AST được triển khai đầy đủ:
1. Lá chắn Tham số mặc định khả biến (Mutable Default Arguments) — Tự động biến đổi AST:
   - Áp dụng cho cả `args`/`defaults` và `kwonlyargs`/`kw_defaults` trên `FunctionDef` và `AsyncFunctionDef`.
   - Sử dụng đối tượng sentinel duy nhất (`_kyn_UNSET_<hàm>_<tham_số>_< hậu_tố> = object()`) thay vì `None`,
     đảm bảo khi người dùng truyền `f(None)` tường minh thì nhận đúng `None`, còn khi bỏ trống `f()`
     thì khởi tạo đối tượng khả biến mới mỗi lần gọi.
   - Sinh hậu tố định danh duy nhất không đụng độ với bất kỳ tên nào trong AST người dùng (A3).
2. Lá chắn Đóng gói trễ trong hàm ẩn danh (Late-Binding Closures in `lambda`) — Tự động biến đổi AST:
   - Khi `lambda` nằm trong vòng lặp `for` hoặc `async for`, tự động gắn biến chạy của vòng lặp
     làm tham số mặc định trên `lambda` để bắt giá trị tại đúng thời điểm vòng lặp chạy.
3. Lá chắn Cảnh báo Nối chuỗi ngầm định (Implicit String Concatenation) — Cảnh báo tĩnh:
   - Phát hiện hai token chuỗi đứng cạnh nhau mà không có toán tử `+` hoặc dấu `,`.
   - Nhảy qua toàn bộ các biểu thức nội suy `{...}` bên trong f-string để không cảnh báo giả (A3).
4. Lá chắn Cảnh báo Dấu phẩy thừa cuối dòng (Trailing Comma Single-Element Tuple) — Cảnh báo tĩnh:
   - Phát hiện phép gán `x = biểu_thức,` vô tình tạo `tuple` 1 phần tử do dư dấu phẩy cuối dòng.
"""

import ast
import hashlib
import io
import tokenize
from dataclasses import dataclass, field

from ._version import BRIDGE_VERSION

FSTRING_START_TYPE = getattr(tokenize, "FSTRING_START", None)
FSTRING_END_TYPE = getattr(tokenize, "FSTRING_END", None)

MUTABLE_CALL_NAMES: set[str] = {
    "list",
    "dict",
    "set",
    "bytearray",
    "Counter",
    "defaultdict",
    "deque",
    "OrderedDict",
    "ChainMap",
    "BộĐếm",
    "TừĐiểnMặcĐịnh",
    "HàngĐợiHaiĐầu",
}


@dataclass
class ASTSanitizeResult:
    """Kết quả sau khi đi qua lá chắn `KynASTSanitizer`."""

    tree: ast.AST
    warnings: list[str] = field(default_factory=list)


def _is_mutable_default_node(node: ast.expr | None) -> bool:
    """Kiểm tra biểu thức mặc định có phải là cấu trúc dữ liệu khả biến hay không."""
    if node is None:
        return False
    if isinstance(
        node,
        (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp),
    ):
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in MUTABLE_CALL_NAMES:
            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr in MUTABLE_CALL_NAMES:
            return True
    return False


def _collect_all_ast_identifiers(tree: ast.AST) -> set[str]:
    """Thu thập toàn bộ tên định danh xuất hiện trong cây AST để chống va chạm tên sinh tự động."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


def _extract_target_names(target: ast.AST) -> set[str]:
    """Trích xuất tập tên biến từ đích vòng lặp `for` / `async for`."""
    extracted: set[str] = set()
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            extracted.add(sub.id)
    return extracted


class _LambdaClosureBinder(ast.NodeTransformer):
    """Gắn biến vòng lặp vào tham số mặc định của `lambda` để tránh lỗi late-binding closure."""

    def __init__(self, loop_vars: set[str]) -> None:
        self.loop_vars = loop_vars

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        self.generic_visit(node)
        existing_args = (
            {a.arg for a in node.args.posonlyargs}
            | {a.arg for a in node.args.args}
            | {a.arg for a in node.args.kwonlyargs}
        )
        if node.args.vararg:
            existing_args.add(node.args.vararg.arg)
        if node.args.kwarg:
            existing_args.add(node.args.kwarg.arg)

        used_names = {
            sub.id
            for sub in ast.walk(node.body)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
        }
        to_bind = sorted((used_names & self.loop_vars) - existing_args)
        if not to_bind:
            return node

        for var_name in to_bind:
            if node.args.vararg is not None or node.args.kwonlyargs:
                node.args.kwonlyargs.append(ast.arg(arg=var_name))
                node.args.kw_defaults.append(ast.Name(id=var_name, ctx=ast.Load()))
            else:
                node.args.args.append(ast.arg(arg=var_name))
                node.args.defaults.append(ast.Name(id=var_name, ctx=ast.Load()))
        return node


class KynASTSanitizer(ast.NodeTransformer):
    """Bộ biến đổi và kiểm tra tĩnh AST cho mã nguồn Kyn."""

    SHIELD_VERSION = BRIDGE_VERSION  # single source of truth

    def __init__(self) -> None:
        super().__init__()
        self.warnings: list[str] = []
        self._existing_names: set[str] = set()
        self._pending_module_sentinels: list[ast.Assign] = []
        self._counter: int = 0

    def _allocate_unique_name(self, base_prefix: str) -> str:
        """Sinh một tên định danh hoàn toàn mới không trùng với bất kỳ tên nào trong AST."""
        candidate = base_prefix
        while candidate in self._existing_names:
            self._counter += 1
            candidate = f"{base_prefix}_{self._counter}"
        self._existing_names.add(candidate)
        return candidate

    def _transform_function_mutable_defaults(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[list[ast.Assign], list[ast.If]]:
        """
        Kiểm tra và thay thế các tham số mặc định khả biến trên `args` và `kwonlyargs`
        của `FunctionDef` / `AsyncFunctionDef`.
        """
        sentinel_assigns: list[ast.Assign] = []
        init_checks: list[ast.If] = []

        # 1. Positional / normal args (defaults canh phải trong node.args.args)
        pos_args = node.args.posonlyargs + node.args.args
        num_defaults = len(node.args.defaults)
        if num_defaults > 0:
            start_idx = len(pos_args) - num_defaults
            for i in range(num_defaults):
                def_expr = node.args.defaults[i]
                if _is_mutable_default_node(def_expr):
                    arg_obj = pos_args[start_idx + i]
                    sentinel_name = self._allocate_unique_name(
                        f"_kyn_UNSET_{node.name}_{arg_obj.arg}"
                    )
                    sentinel_assign = ast.Assign(
                        targets=[ast.Name(id=sentinel_name, ctx=ast.Store())],
                        value=ast.Call(
                            func=ast.Name(id="object", ctx=ast.Load()),
                            args=[],
                            keywords=[],
                        ),
                    )
                    ast.copy_location(sentinel_assign, node)
                    sentinel_assigns.append(sentinel_assign)

                    node.args.defaults[i] = ast.Name(id=sentinel_name, ctx=ast.Load())
                    if_stmt = ast.If(
                        test=ast.Compare(
                            left=ast.Name(id=arg_obj.arg, ctx=ast.Load()),
                            ops=[ast.Is()],
                            comparators=[ast.Name(id=sentinel_name, ctx=ast.Load())],
                        ),
                        body=[
                            ast.Assign(
                                targets=[ast.Name(id=arg_obj.arg, ctx=ast.Store())],
                                value=def_expr,
                            )
                        ],
                        orelse=[],
                    )
                    ast.copy_location(if_stmt, node)
                    init_checks.append(if_stmt)

        # 2. Keyword-only args (kwonlyargs và kw_defaults cùng chiều dài)
        for j, kw_arg in enumerate(node.args.kwonlyargs):
            if j >= len(node.args.kw_defaults):
                break
            kw_def = node.args.kw_defaults[j]
            if kw_def is not None and _is_mutable_default_node(kw_def):
                sentinel_name = self._allocate_unique_name(
                    f"_kyn_UNSET_{node.name}_{kw_arg.arg}"
                )
                sentinel_assign = ast.Assign(
                    targets=[ast.Name(id=sentinel_name, ctx=ast.Store())],
                    value=ast.Call(
                        func=ast.Name(id="object", ctx=ast.Load()),
                        args=[],
                        keywords=[],
                    ),
                )
                ast.copy_location(sentinel_assign, node)
                sentinel_assigns.append(sentinel_assign)

                node.args.kw_defaults[j] = ast.Name(id=sentinel_name, ctx=ast.Load())
                if_stmt = ast.If(
                    test=ast.Compare(
                        left=ast.Name(id=kw_arg.arg, ctx=ast.Load()),
                        ops=[ast.Is()],
                        comparators=[ast.Name(id=sentinel_name, ctx=ast.Load())],
                    ),
                    body=[
                        ast.Assign(
                            targets=[ast.Name(id=kw_arg.arg, ctx=ast.Store())],
                            value=kw_def,
                        )
                    ],
                    orelse=[],
                )
                ast.copy_location(if_stmt, node)
                init_checks.append(if_stmt)

        return sentinel_assigns, init_checks

    def _visit_func_common(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | list[ast.stmt]:
        self.generic_visit(node)
        sentinel_assigns, init_checks = self._transform_function_mutable_defaults(node)
        if not init_checks:
            return node

        # Giữ nguyên docstring ở đầu hàm nếu có
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = [node.body[0]] + init_checks + node.body[1:]
        else:
            node.body = init_checks + node.body

        return [*sentinel_assigns, node]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef | list[ast.stmt]:
        return self._visit_func_common(node)

    def visit_AsyncFunctionDef(
        self, node: ast.AsyncFunctionDef
    ) -> ast.AsyncFunctionDef | list[ast.stmt]:
        return self._visit_func_common(node)

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        loop_vars = _extract_target_names(node.target)
        if loop_vars:
            binder = _LambdaClosureBinder(loop_vars)
            node.body = [binder.visit(stmt) for stmt in node.body]
        return node

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
        self.generic_visit(node)
        loop_vars = _extract_target_names(node.target)
        if loop_vars:
            binder = _LambdaClosureBinder(loop_vars)
            node.body = [binder.visit(stmt) for stmt in node.body]
        return node

    @staticmethod
    def _warn_implicit_string_concat(source_code: str) -> list[str]:
        """
        Phát hiện nối chuỗi ngầm định (`"a" "b"`).
        Bỏ qua các token nằm bên trong biểu thức nội suy `{...}` của f-string (PEP 701 Python 3.12+).
        """
        warnings_list: list[str] = []
        try:
            tokens = list(tokenize.tokenize(io.BytesIO(source_code.encode("utf-8")).readline))
        except (tokenize.TokenError, IndentationError, TabError):
            return warnings_list

        prev_string_tok: tokenize.TokenInfo | None = None
        fstring_brace_stack: list[int] = []
        current_brace_depth = 0

        for tok in tokens:
            if tok.type in (tokenize.NL, tokenize.COMMENT, tokenize.ENCODING):
                continue

            if FSTRING_START_TYPE is not None and tok.type == FSTRING_START_TYPE:
                if fstring_brace_stack and current_brace_depth > fstring_brace_stack[-1]:
                    pass
                elif prev_string_tok is not None and not fstring_brace_stack:
                    warnings_list.append(
                        f"Dòng {tok.start[0]}: Cảnh báo nối chuỗi ngầm định giữa "
                        f"{prev_string_tok.string} và f-string (hãy thêm dấu '+' hoặc dấu ',' nếu trong danh sách)."
                    )
                fstring_brace_stack.append(current_brace_depth)
                prev_string_tok = None
                continue

            if FSTRING_END_TYPE is not None and tok.type == FSTRING_END_TYPE:
                if fstring_brace_stack:
                    fstring_brace_stack.pop()
                if not fstring_brace_stack:
                    prev_string_tok = tok
                continue

            if tok.type == tokenize.OP:
                if tok.string == "{":
                    current_brace_depth += 1
                elif tok.string == "}":
                    current_brace_depth = max(0, current_brace_depth - 1)
                if not fstring_brace_stack or current_brace_depth > fstring_brace_stack[-1]:
                    prev_string_tok = None
                continue

            if fstring_brace_stack and current_brace_depth > fstring_brace_stack[-1]:
                prev_string_tok = None
                continue

            if tok.type == tokenize.STRING:
                if prev_string_tok is not None:
                    warnings_list.append(
                        f"Dòng {tok.start[0]}: Cảnh báo nối chuỗi ngầm định giữa "
                        f"{prev_string_tok.string} và {tok.string} (hãy thêm dấu '+' hoặc dấu ',' nếu trong danh sách)."
                    )
                prev_string_tok = tok
            elif FSTRING_START_TYPE is None or tok.type != getattr(tokenize, "FSTRING_MIDDLE", -1):
                prev_string_tok = None

        return warnings_list

    @staticmethod
    def _warn_trailing_comma_single_tuple(tree: ast.AST, source_code: str) -> list[str]:
        """Phát hiện phép gán `x = val,` có dấu phẩy thừa cuối dòng tạo tuple 1 phần tử."""
        warnings_list: list[str] = []
        lines = source_code.splitlines()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Tuple)
                and len(node.value.elts) == 1
            ):
                lineno = getattr(node, "lineno", 0)
                if 1 <= lineno <= len(lines):
                    code_part = lines[lineno - 1].split("#", 1)[0].rstrip()
                    if code_part.endswith(",") and not code_part.endswith("(,"):
                        var_name = node.targets[0].id
                        warnings_list.append(
                            f"Dòng {lineno}: Cảnh báo dấu phẩy thừa cuối dòng sau phép gán "
                            f"'{var_name} = ...,' sẽ tạo tuple 1 phần tử thay vì giá trị đơn."
                        )
        return warnings_list

    def sanitize_with_warnings(
        self, tree: ast.AST, source_code: str | None = None
    ) -> ASTSanitizeResult:
        """Biến đổi cây AST qua 4 lá chắn và trả về `ASTSanitizeResult(tree, warnings)`."""
        self.warnings = []
        self._existing_names = _collect_all_ast_identifiers(tree)
        self._counter = 0

        if source_code:
            self.warnings.extend(self._warn_implicit_string_concat(source_code))
            self.warnings.extend(self._warn_trailing_comma_single_tuple(tree, source_code))

        transformed = self.visit(tree)
        ast.fix_missing_locations(transformed)
        return ASTSanitizeResult(tree=transformed, warnings=list(self.warnings))

    def sanitize(self, tree: ast.AST, source_code: str | None = None) -> ast.AST:
        """Biến đổi cây AST và lưu danh sách cảnh báo vào `self.warnings`."""
        res = self.sanitize_with_warnings(tree, source_code=source_code)
        return res.tree


def get_shield_fingerprint() -> str:
    """Tính dấu vân tay SHA-256 của cấu hình `KynASTSanitizer` phục vụ bộ nhớ đệm."""
    payload = f"shield:{KynASTSanitizer.SHIELD_VERSION}:{sorted(MUTABLE_CALL_NAMES)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
