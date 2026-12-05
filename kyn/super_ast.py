"""
Bộ biến đổi AST Siêu cấp Kyn v1.0.0 (`kyn/super_ast.py`).

Thực hiện 4 kiểm tra & biến đổi cấp trình biên dịch:
1. **Go-style `defer` / `trì_hoãn` chuẩn Go**:
   - Đánh giá hàm và đối số NGAY TẠI THỜI ĐIỂM ĐĂNG KÝ (`_kyn_bind_defer(fn, *args, **kwargs)`),
     nên `x = 1; defer log.append(x); x = 2` ghi đúng `1` (không bị dính `2`).
   - Dọn dẹp ngăn xếp LIFO qua `_kyn_run_defers(stack)`: mọi tác vụ defer cũ hơn đều chạy
     kể cả khi tác vụ defer mới hơn ném ngoại lệ.
2. **Compile-time `const` / `hằng` Immutability Guard toàn diện**:
   - Chặn mọi dạng gán lại / ghi đè / xóa hằng số trong cùng phạm vi:
     `Assign`, `AugAssign`, `AnnAssign`, `Delete`, `NamedExpr` (`:=`),
     `For`/`AsyncFor` target, `With`/`AsyncWith` `as` target, `ExceptHandler` `as` name,
     `Match`/`case` pattern (`MatchAs`, `MatchStar`, `MatchMapping.rest`) và thân `case`,
     `Import`/`ImportFrom` alias, `def`/`class` trùng tên, và `global`/`nonlocal` trong hàm con.
3. **Kiểm tra phạm vi PEP 810 cho `lazy import` / `lazy from`**:
   - Chỉ cho phép `lazy import` / `lazy from` ở cấp module (giống PEP 810); báo `SyntaxError`
     nếu đặt bên trong thân hàm hoặc lớp.
4. **True Tail-Call Optimization (`@tco` / `@tối_ưu_đuôi`)**:
   - Tự động viết lại `return <self>(...)` ở vị trí đuôi thành `return _kyn_tail_call(<self>, ...)`.
"""

import ast


class _DeferRewriter(ast.NodeTransformer):
    """
    Thay thế `_kyn_defer(lambda: expr)` trong phạm vi hàm hiện tại:
    - Nếu `expr` là lời gọi `fn(*args, **kwargs)` -> `<stack>.append(_kyn_bind_defer(fn, *args, **kwargs))`
      để đánh giá hàm & đối số NGAY lúc đăng ký (đúng ngữ nghĩa Go `defer`).
    - Ngược lại -> `<stack>.append(lambda: expr)`.
    """

    def __init__(self, stack_name: str) -> None:
        self.stack_name = stack_name
        self.found = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "_kyn_defer" and len(node.args) == 1:
            self.found = True
            arg0 = node.args[0]
            pushed_expr: ast.expr = arg0
            # Nếu là lambda không tham số bọc lời gọi `fn(*args, **kwargs)`, đánh giá đối số ngay lúc đăng ký!
            if (
                isinstance(arg0, ast.Lambda)
                and not arg0.args.args
                and not arg0.args.posonlyargs
                and not arg0.args.kwonlyargs
                and arg0.args.vararg is None
                and arg0.args.kwarg is None
                and isinstance(arg0.body, ast.Call)
            ):
                inner_call = arg0.body
                pushed_expr = ast.Call(
                    func=ast.Name(id="_kyn_bind_defer", ctx=ast.Load()),
                    args=[inner_call.func] + list(inner_call.args),
                    keywords=list(inner_call.keywords),
                )
            new_call = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=self.stack_name, ctx=ast.Load()),
                    attr="append",
                    ctx=ast.Load(),
                ),
                args=[pushed_expr],
                keywords=[],
            )
            return ast.copy_location(new_call, node)
        return node


class _TcoReturnRewriter(ast.NodeTransformer):
    """Viết lại các lệnh `return <self_name>(...)` ở vị trí đuôi thành `return _kyn_tail_call(<self_name>, ...)`."""

    def __init__(self, func_name: str) -> None:
        self.func_name = func_name

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        return node

    def _rewrite_tail_expr(self, expr: ast.expr) -> ast.expr:
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == self.func_name
        ):
            new_call = ast.Call(
                func=ast.Name(id="_kyn_tail_call", ctx=ast.Load()),
                args=[expr.func] + list(expr.args),
                keywords=list(expr.keywords),
            )
            return ast.copy_location(new_call, expr)
        if isinstance(expr, ast.IfExp):
            expr.body = self._rewrite_tail_expr(expr.body)
            expr.orelse = self._rewrite_tail_expr(expr.orelse)
            return expr
        return expr

    def visit_Return(self, node: ast.Return) -> ast.AST:
        if node.value is not None:
            node.value = self._rewrite_tail_expr(node.value)
        return node


def _has_tco_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id in ("tco", "tối_ưu_đuôi"):
            return True
        if isinstance(dec, ast.Attribute) and dec.attr in ("tco", "tối_ưu_đuôi"):
            return True
    return False


def _is_const_call(value: ast.expr | None) -> bool:
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id == "_kyn_const"
        and len(value.args) == 2
    )


def _is_lazy_import_call(value: ast.expr | None) -> bool:
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("_kyn_lazy_import", "_kyn_lazy_from")
    )


def _extract_store_names(target: ast.AST) -> list[str]:
    names: list[str] = []
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name) and isinstance(getattr(sub, "ctx", None), (ast.Store, ast.Del)):
            names.append(sub.id)
    return names


def _extract_pattern_bound_names(pattern: ast.AST) -> list[str]:
    """Trích xuất mọi tên biến được gắn bởi pattern trong `match`/`case` (Python 3.10+)."""
    names: list[str] = []
    for sub in ast.walk(pattern):
        if isinstance(sub, ast.MatchAs) and sub.name or isinstance(sub, ast.MatchStar) and sub.name:
            names.append(sub.name)
        elif isinstance(sub, ast.MatchMapping) and sub.rest:
            names.append(sub.rest)
    return names


def _scan_expr_for_walrus_const(expr: ast.AST | None, scope_consts: set[str]) -> tuple | None:
    """Quét biểu thức (không vượt qua hàm/lớp con) để tìm `NamedExpr` (`:=`) gán đè hằng số."""
    if expr is None:
        return None
    stack: list[ast.AST] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.NamedExpr) and isinstance(cur.target, ast.Name):
            if cur.target.id in scope_consts:
                return (cur.target.id, cur)
        stack.extend(ast.iter_child_nodes(cur))
    return None


class SuperASTTransformer(ast.NodeTransformer):
    """Áp dụng Defer (chuẩn Go), Const Guard toàn diện, PEP 810 Scope Check và TCO AST transformation."""

    def __init__(self, filename: str = "<string>") -> None:
        super().__init__()
        self.filename = filename
        self._defer_counter = 0
        self._const_scopes: list[set[str]] = [set()]
        self._in_non_module_scope = 0

    def _raise_const_error(self, name: str, node: ast.AST) -> None:
        lineno = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0) + 1
        raise SyntaxError(
            f"Không thể gán lại hoặc xóa hằng số '{name}' đã khai báo bằng const/hằng.",
            (self.filename, lineno, col, None),
        )

    def _raise_lazy_scope_error(self, node: ast.AST) -> None:
        lineno = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0) + 1
        raise SyntaxError(
            "PEP 810: `lazy import` / `lazy from` chỉ được phép sử dụng ở cấp module (không dùng trong hàm/lớp).",
            (self.filename, lineno, col, None),
        )

    def _check_names_against_consts(self, names: list[str], node: ast.AST, scope_consts: set[str]) -> None:
        for name in names:
            if name in scope_consts:
                self._raise_const_error(name, node)

    def _check_const_mutation_in_block(self, stmts: list[ast.stmt], allow_lazy: bool = False) -> None:
        """Kiểm tra toàn diện mọi dạng gán lại/xóa hằng số và phạm vi lazy import trong khối lệnh."""
        scope_consts = self._const_scopes[-1]
        for stmt in stmts:
            # Kiểm tra walrus `:=` trên mọi biểu thức cấp câu lệnh
            if isinstance(stmt, (ast.Expr, ast.Return, ast.Assert, ast.If, ast.While)):
                hit = _scan_expr_for_walrus_const(stmt, scope_consts)
                if hit is not None:
                    self._raise_const_error(hit[0], hit[1])

            if isinstance(stmt, ast.Assign):
                if not allow_lazy and _is_lazy_import_call(stmt.value):
                    self._raise_lazy_scope_error(stmt)
                if _is_const_call(stmt.value) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    cname = stmt.targets[0].id
                    if cname in scope_consts:
                        self._raise_const_error(cname, stmt)
                    scope_consts.add(cname)
                    stmt.value = stmt.value.args[1]  # type: ignore[union-attr]
                else:
                    hit = _scan_expr_for_walrus_const(stmt.value, scope_consts)
                    if hit is not None:
                        self._raise_const_error(hit[0], hit[1])
                    for tgt in stmt.targets:
                        self._check_names_against_consts(_extract_store_names(tgt), stmt, scope_consts)
            elif isinstance(stmt, ast.AugAssign):
                self._check_names_against_consts(_extract_store_names(stmt.target), stmt, scope_consts)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    self._check_names_against_consts(_extract_store_names(stmt.target), stmt, scope_consts)
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    self._check_names_against_consts(_extract_store_names(tgt), stmt, scope_consts)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                self._check_names_against_consts(_extract_store_names(stmt.target), stmt, scope_consts)
                self._check_const_mutation_in_block(stmt.body, allow_lazy=allow_lazy)
                if stmt.orelse:
                    self._check_const_mutation_in_block(stmt.orelse, allow_lazy=allow_lazy)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        self._check_names_against_consts(_extract_store_names(item.optional_vars), stmt, scope_consts)
                self._check_const_mutation_in_block(stmt.body, allow_lazy=allow_lazy)
            elif isinstance(stmt, (ast.If, ast.While)):
                self._check_const_mutation_in_block(stmt.body, allow_lazy=allow_lazy)
                if stmt.orelse:
                    self._check_const_mutation_in_block(stmt.orelse, allow_lazy=allow_lazy)
            elif isinstance(stmt, ast.Try):
                self._check_const_mutation_in_block(stmt.body, allow_lazy=allow_lazy)
                for h in stmt.handlers:
                    if h.name and h.name in scope_consts:
                        self._raise_const_error(h.name, h)
                    self._check_const_mutation_in_block(h.body, allow_lazy=allow_lazy)
                self._check_const_mutation_in_block(stmt.orelse, allow_lazy=allow_lazy)
                self._check_const_mutation_in_block(stmt.finalbody, allow_lazy=allow_lazy)
            elif isinstance(stmt, ast.Match):
                hit = _scan_expr_for_walrus_const(stmt.subject, scope_consts)
                if hit is not None:
                    self._raise_const_error(hit[0], hit[1])
                for case in stmt.cases:
                    self._check_names_against_consts(
                        _extract_pattern_bound_names(case.pattern), case.pattern, scope_consts
                    )
                    self._check_const_mutation_in_block(case.body, allow_lazy=allow_lazy)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    if bound in scope_consts:
                        self._raise_const_error(bound, stmt)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if stmt.name in scope_consts:
                    self._raise_const_error(stmt.name, stmt)

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self._check_const_mutation_in_block(node.body, allow_lazy=True)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self._in_non_module_scope += 1
        self._const_scopes.append(set())
        try:
            self._check_const_mutation_in_block(node.body, allow_lazy=False)
            self.generic_visit(node)
        finally:
            self._const_scopes.pop()
            self._in_non_module_scope -= 1
        return node

    def _transform_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        # 1. Thu thập `global` / `nonlocal` để chặn hàm con gán đè hằng số của phạm vi bao ngoài
        outer_consts: set[str] = set()
        for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
            if isinstance(sub, ast.Global):
                outer_consts |= set(sub.names) & self._const_scopes[0]
            elif isinstance(sub, ast.Nonlocal):
                for s in self._const_scopes[1:]:
                    outer_consts |= set(sub.names) & s

        self._in_non_module_scope += 1
        self._const_scopes.append(set(outer_consts))
        try:
            self._check_const_mutation_in_block(node.body, allow_lazy=False)
            self.generic_visit(node)
        finally:
            self._const_scopes.pop()
            self._in_non_module_scope -= 1

        # 2. Tối ưu đệ quy đuôi (@tco / @tối_ưu_đuôi) cho hàm đồng bộ
        if isinstance(node, ast.FunctionDef) and _has_tco_decorator(node):
            tco_rewriter = _TcoReturnRewriter(node.name)
            node.body = [tco_rewriter.visit(s) for s in node.body]

        # 3. Chuyển đổi Go-style `defer` / `trì_hoãn` thành try...finally gọi `_kyn_run_defers`
        self._defer_counter += 1
        stack_name = f"_kyn_defers_{self._defer_counter}"
        rewriter = _DeferRewriter(stack_name)
        new_body = [rewriter.visit(s) for s in node.body]

        if rewriter.found:
            doc_stmts: list[ast.stmt] = []
            exec_stmts = new_body
            if (
                new_body
                and isinstance(new_body[0], ast.Expr)
                and isinstance(new_body[0].value, ast.Constant)
                and isinstance(new_body[0].value.value, str)
            ):
                doc_stmts = [new_body[0]]
                exec_stmts = new_body[1:] or [ast.Pass()]

            init_stack = ast.Assign(
                targets=[ast.Name(id=stack_name, ctx=ast.Store())],
                value=ast.List(elts=[], ctx=ast.Load()),
            )
            drain_call = ast.Expr(
                value=ast.Call(
                    func=ast.Name(id="_kyn_run_defers", ctx=ast.Load()),
                    args=[ast.Name(id=stack_name, ctx=ast.Load())],
                    keywords=[],
                )
            )
            try_block = ast.Try(
                body=exec_stmts,
                handlers=[],
                orelse=[],
                finalbody=[drain_call],
            )
            node.body = doc_stmts + [init_stack, try_block]

        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._transform_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._transform_function(node)


def apply_super_ast_transforms(tree: ast.AST, filename: str = "<string>") -> ast.AST:
    """Chạy toàn bộ biến đổi AST siêu cấp v1.0.0 (Defer Go-style, Const Guard, PEP 810 Scope, TCO)."""
    transformer = SuperASTTransformer(filename=filename)
    transformed = transformer.visit(tree)
    ast.fix_missing_locations(transformed)
    return transformed
