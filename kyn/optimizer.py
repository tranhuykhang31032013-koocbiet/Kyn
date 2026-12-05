"""
Bộ tối ưu hóa cây cú pháp trừu tượng (AST Optimizer) cho Kyn (`kyn/optimizer.py`) — Kyn 1.0.0.

Cung cấp các kỹ thuật tối ưu hóa mã nguồn cấp AST:
1. Gấp hằng số số học (Constant Folding): tính trước các phép toán hằng số ở thời điểm biên dịch.
2. Gấp hằng số so sánh (Comparison Folding): `10 > 5` -> `True`, `"a" == "a"` -> `True`...
3. Rút gọn phép toán logic (`BoolOp`): `x and False` -> `False`, `True or y` -> `True`,
   `True and x` -> `x`, `False or y` -> `y` (chỉ khi các toán hạng bị loại bỏ là thuần túy,
   không có tác dụng phụ).
4. Loại bỏ nhánh chết (Dead Code Elimination): `nếu Sai: ...`, `khi Sai: ...` (while False).
5. Gấp phép toán đơn: `not True`, `-(-5)`, `~0`...

Nguyên tắc an toàn: mọi phép biến đổi đều bảo toàn ngữ nghĩa Python, kể cả giá trị trả về
của `and`/`or` (trả về toán hạng chứ không ép về bool) và khối `else` của vòng lặp `while`.
"""

import ast
import math
import operator
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# Bảng toán tử so sánh được phép gấp hằng số
# ─────────────────────────────────────────────────────────────────────────────

_COMPARE_OPERATORS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}

# Các kiểu hằng số an toàn để tính toán tại thời điểm biên dịch.
_SAFE_CONSTANT_TYPES = (int, float, complex, str, bytes, bool, type(None))


def _là_hằng_thuần(node: ast.AST) -> bool:
    """
    Kiểm tra biểu thức có thực sự thuần túy (không tác dụng phụ, không thể ném ngoại lệ) hay không.

    Chỉ hằng số nguyên thủy và container (list/tuple/set/dict) chứa toàn hằng số mới
    chắc chắn không ném NameError/AttributeError/IndexError/ZeroDivisionError.
    """
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_là_hằng_thuần(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and _là_hằng_thuần(k) for k in node.keys) and all(
            _là_hằng_thuần(v) for v in node.values
        )
    return False


def _hằng_an_toàn(node: ast.AST) -> Any | None:
    """Trả về giá trị nếu node là hằng số vô hướng an toàn, ngược lại None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, _SAFE_CONSTANT_TYPES):
        return node.value
    return None


class KynASTOptimizer(ast.NodeTransformer):
    """Bộ biến đổi AST thực hiện tối ưu hóa hằng số và loại bỏ mã chết."""

    def __init__(self) -> None:
        super().__init__()
        self.optimizations_count = 0

    # ─────────────────────────────────────────────────────────────────────
    # 1. Phép toán số học nhị phân
    # ─────────────────────────────────────────────────────────────────────

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Gấp các phép toán nhị phân giữa hai hằng số tĩnh."""
        self.generic_visit(node)
        if isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant):
            lv = node.left.value
            rv = node.right.value
            try:
                val = None
                if isinstance(node.op, ast.Add):
                    val = lv + rv
                elif isinstance(node.op, ast.Sub):
                    val = lv - rv
                elif isinstance(node.op, ast.Mult):
                    # Tránh nhân chuỗi quá lớn gây tốn bộ nhớ thời điểm compile
                    if isinstance(lv, (str, bytes, list, tuple)) and isinstance(rv, int) and (len(lv) * rv > 10000):
                        return node
                    if isinstance(rv, (str, bytes, list, tuple)) and isinstance(lv, int) and (len(rv) * lv > 10000):
                        return node
                    val = lv * rv
                elif isinstance(node.op, ast.Div):
                    if rv != 0:
                        val = lv / rv
                elif isinstance(node.op, ast.FloorDiv):
                    if rv != 0:
                        val = lv // rv
                elif isinstance(node.op, ast.Mod):
                    if rv != 0:
                        val = lv % rv
                elif isinstance(node.op, ast.Pow):
                    if isinstance(rv, (int, float)) and abs(rv) <= 100:
                        # Tránh lũy thừa khổng lồ làm tràn bộ nhớ lúc biên dịch.
                        if isinstance(lv, int) and isinstance(rv, int) and abs(lv) > 1:
                            ước_chữ_số = abs(rv) * math.log10(abs(lv)) if lv != 0 else 0
                            if ước_chữ_số > 100:
                                return node
                        val = lv ** rv
                elif isinstance(node.op, ast.BitAnd):
                    val = lv & rv
                elif isinstance(node.op, ast.BitOr):
                    val = lv | rv
                elif isinstance(node.op, ast.BitXor):
                    val = lv ^ rv
                elif isinstance(node.op, ast.LShift):
                    if isinstance(rv, int) and 0 <= rv <= 64:
                        val = lv << rv
                elif isinstance(node.op, ast.RShift):
                    if isinstance(rv, int) and 0 <= rv <= 64:
                        val = lv >> rv

                if val is not None:
                    self.optimizations_count += 1
                    return ast.copy_location(ast.Constant(value=val), node)
            except (ArithmeticError, TypeError, ValueError):
                # Biểu thức hằng không gấp được (chia 0, tràn, kiểu lạ):
                # giữ nguyên node để lỗi thật xảy ra ở thời gian chạy.
                pass
        return node

    # ─────────────────────────────────────────────────────────────────────
    # 2. Phép toán một ngôi
    # ─────────────────────────────────────────────────────────────────────

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        """Gấp phép toán đơn hằng số (+, -, ~, not)."""
        self.generic_visit(node)
        if isinstance(node.operand, ast.Constant):
            v = node.operand.value
            try:
                val = None
                if isinstance(node.op, ast.UAdd):
                    val = +v
                elif isinstance(node.op, ast.USub):
                    val = -v
                elif isinstance(node.op, ast.Not):
                    val = not v
                elif isinstance(node.op, ast.Invert):
                    val = ~v

                if val is not None:
                    self.optimizations_count += 1
                    return ast.copy_location(ast.Constant(value=val), node)
            except (ArithmeticError, TypeError, ValueError):
                # Biểu thức hằng không gấp được (chia 0, tràn, kiểu lạ):
                # giữ nguyên node để lỗi thật xảy ra ở thời gian chạy.
                pass
        return node

    # ─────────────────────────────────────────────────────────────────────
    # 3. Gấp hằng số so sánh
    # ─────────────────────────────────────────────────────────────────────

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        """Gấp chuỗi so sánh giữa các hằng số tĩnh: `10 > 5` -> `True`."""
        self.generic_visit(node)
        operands: list[ast.AST] = [node.left] + list(node.comparators)
        if not all(isinstance(op, ast.Constant) for op in operands):
            return node
        if not all(
            isinstance(op.value, _SAFE_CONSTANT_TYPES) for op in operands  # type: ignore[attr-defined]
        ):
            return node
        # Không gấp phép so sánh container lớn (tránh chi phí biên dịch vô ích).
        if any(
            isinstance(op.value, (list, dict, set, tuple))  # type: ignore[attr-defined]
            for op in operands
        ):
            return node

        kết_quả = True
        for left_node, op, right_node in zip(operands, node.ops, operands[1:]):
            fn = _COMPARE_OPERATORS.get(type(op))
            if fn is None:
                return node
            try:
                if not fn(left_node.value, right_node.value):  # type: ignore[attr-defined]
                    kết_quả = False
                    break
            except (ArithmeticError, TypeError, ValueError):
                return node

        self.optimizations_count += 1
        return ast.copy_location(ast.Constant(value=kết_quả), node)

    # ─────────────────────────────────────────────────────────────────────
    # 4. Rút gọn phép toán logic `and` / `or`
    # ─────────────────────────────────────────────────────────────────────

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        """
        Rút gọn `BoolOp` có hằng số, bảo toàn ngữ nghĩa trả về toán hạng của Python.

        Ví dụ:
            `True and x`   -> `x`
            `False or y`   -> `y`
            `x and False`  -> `False`   (khi `x` thuần túy)
            `True or y`    -> `True`
            `x or True`    -> `True`    (khi `x` thuần túy)
        """
        self.generic_visit(node)
        if not isinstance(node, ast.BoolOp):
            return node
        if not node.values:
            return node

        is_and = isinstance(node.op, ast.And)
        values: list[ast.AST] = list(node.values)
        changed = False

        # Bước 1: bỏ các hằng số trung tính ở đầu (True với `and`, False với `or`).
        while len(values) > 1:
            first = values[0]
            if isinstance(first, ast.Constant):
                truthy = bool(first.value)
                neutral = truthy if is_and else (not truthy)
                if neutral:
                    values.pop(0)
                    changed = True
                    continue
            break

        # Bước 2: tìm hằng số quyết định (False với `and`, True với `or`).
        # Trong Python, `a and False` trả về `a` nếu `a` falsy (vd: `0 and False` == `0`),
        # và `a or True` trả về `a` nếu `a` truthy (vd: `5 or True` == `5`).
        # Vì vậy CHỈ được rút gọn khi hằng số quyết định đứng đầu (`idx == 0`) hoặc
        # mọi vế trước đều là hằng số đã biết giá trị chân lý (đã bị lọc bởi Bước 1).
        for idx, value in enumerate(values):
            if not isinstance(value, ast.Constant):
                continue
            truthy = bool(value.value)
            decisive = (not truthy) if is_and else truthy
            if not decisive:
                continue
            if idx == 0:
                self.optimizations_count += 1
                return ast.copy_location(ast.Constant(value=value.value), node)
            # Cắt bỏ các toán hạng dư thừa SAU hằng số quyết định (chúng không bao giờ chạy).
            if idx < len(values) - 1:
                values = values[: idx + 1]
                changed = True
            break

        if changed:
            self.optimizations_count += 1

        if len(values) == 1:
            return ast.copy_location(values[0], node)

        if changed:
            new_node = ast.BoolOp(op=node.op, values=values)
            return ast.copy_location(new_node, node)
        return node

    # ─────────────────────────────────────────────────────────────────────
    # 5. Loại bỏ nhánh chết
    # ─────────────────────────────────────────────────────────────────────

    def visit_If(self, node: ast.If) -> Any:
        """Loại bỏ nhánh `if` có điều kiện hằng số rõ ràng."""
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant):
            test_val = bool(node.test.value)
            self.optimizations_count += 1
            if test_val:
                # Điều kiện luôn Đúng: chỉ giữ lại body
                return node.body if node.body else [ast.Pass()]
            else:
                # Điều kiện luôn Sai: chỉ giữ lại orelse
                return node.orelse if node.orelse else [ast.Pass()]
        return node

    def visit_While(self, node: ast.While) -> Any:
        """
        Loại bỏ vòng lặp chết `while False: ...` nhưng vẫn giữ khối `else`.

        Trong Python, `while False: ... else: <khối else>` vẫn thực thi khối else
        (vòng lặp kết thúc bình thường), nên phải bảo toàn chính xác ngữ nghĩa này.
        """
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and not bool(node.test.value):
            self.optimizations_count += 1
            if node.orelse:
                return node.orelse
            return ast.copy_location(ast.Pass(), node)
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        """Gấp biểu thức điều kiện 3 ngôi có điều kiện hằng số: `a if True else b` -> `a`."""
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant):
            self.optimizations_count += 1
            chosen = node.body if bool(node.test.value) else node.orelse
            return ast.copy_location(chosen, node)
        return node


def optimize_ast(tree: ast.AST) -> tuple[ast.AST, int]:
    """Tối ưu hóa AST cho đến khi không còn biểu thức hằng số nào có thể gấp thêm."""
    optimizer = KynASTOptimizer()
    total_opts = 0
    # Giới hạn số vòng lặp để bảo đảm luôn kết thúc trên mọi cây AST bất thường.
    for _ in range(100):
        optimizer.optimizations_count = 0
        tree = optimizer.visit(tree)
        ast.fix_missing_locations(tree)
        if optimizer.optimizations_count == 0:
            break
        total_opts += optimizer.optimizations_count
    return tree, total_opts
