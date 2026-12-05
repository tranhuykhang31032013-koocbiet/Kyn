# -*- coding: utf-8 -*-
"""Sandbox thực thi an toàn cho mã nguồn Kyn.

Cung cấp kiểm tra AST tĩnh (Fail-Closed), chặn ``str.format``/``format_map``
attribute traversal, chống C-level DoS (lũy thừa/nhân chuỗi/cấp phát lớn/ReDoS),
giới hạn builtins/import theo allowlist và giới hạn thời gian bằng ``sys.settrace``.
"""

from __future__ import annotations

import ast
import builtins
import contextvars
import json as _stdlib_json
import re as _stdlib_re
import string as _stdlib_string
import subprocess
import sys
import time
from types import FrameType, ModuleType, SimpleNamespace
from typing import Any

from .transpiler import DEFAULT_TRANSPILER

__all__ = [
    "SandboxViolationError",
    "validate_sandbox_ast",
    "create_sandbox_builtins",
    "execute_sandboxed",
]

_MAX_POW_EXPONENT: int = 10_000
_MAX_SHIFT_BITS: int = 10_000
_MAX_SEQ_ALLOC: int = 200_000
_MAX_RANGE_LEN: int = 1_000_000
_MAX_REGEX_INPUT_LEN: int = 100_000
_MAX_INT_DIGITS: int = 4_300

_FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "ctypes",
        "importlib",
        "pathlib",
        "pickle",
        "marshal",
        "tempfile",
        "multiprocessing",
        "threading",
        "signal",
        "pty",
        "fcntl",
        "resource",
        "builtins",
        "gc",
        "inspect",
        "code",
        "io",
    }
)

_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "toán",
        "json",
        "random",
        "ngẫu_nhiên",
        "itertools",
        "functools",
        "collections",
        "datetime",
        "re",
        "string",
        "statistics",
        "decimal",
        "fractions",
    }
)

_MODULE_ALIASES: dict[str, str] = {
    "toán": "math",
    "ngẫu_nhiên": "random",
}

_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "open",
        "mở_tệp",
        "đọc_tệp",
        "ghi_tệp",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "nhập",
        "exit",
        "quit",
        "type",
        "object",
        "memoryview",
        "Formatter",
    }
)

_FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "tb_frame",
        "tb_next",
        "f_back",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_code",
        "func_globals",
        "func_code",
        "mro",
        "subclasses",
        "format",
        "format_map",
        "Formatter",
        "vformat",
        "get_field",
        "get_value",
        "sys",
        "os",
        "enum",
        "builtins",
        "importlib",
        "subprocess",
    }
)


class SandboxViolationError(PermissionError):
    """Ngoại lệ khi mã nguồn vi phạm chính sách bảo mật của sandbox."""


class _SafeFormatter(_stdlib_string.Formatter):
    """Formatter an toàn cấm hoàn toàn attribute traversal và subscript dunder."""

    def get_field(self, field_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, str]:
        if "." in field_name or "[" in field_name or "]" in field_name:
            raise SandboxViolationError(
                f"Không được phép truy cập thuộc tính/chỉ mục qua format '{field_name}' trong sandbox."
            )
        if field_name.startswith("_") or field_name in _FORBIDDEN_ATTRS:
            raise SandboxViolationError(
                f"Không được phép truy cập tên '{field_name}' qua format trong sandbox."
            )
        return super().get_field(field_name, args, kwargs)


_SAFE_FORMATTER = _SafeFormatter()


def _safe_format_str(template: str, *args: Any, **kwargs: Any) -> str:
    if not isinstance(template, str):
        raise TypeError("safe_format yêu cầu chuỗi định dạng.")
    out = _SAFE_FORMATTER.vformat(template, args, kwargs)
    if len(out) > _MAX_SEQ_ALLOC:
        raise MemoryError(f"Chuỗi kết quả format vượt quá giới hạn {_MAX_SEQ_ALLOC} ký tự.")
    return out


def _safe_format_value(value: Any, format_spec: str = "") -> str:
    if len(format_spec) > 64:
        raise ValueError("format_spec quá dài trong sandbox.")
    return builtins.format(value, format_spec)


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    if isinstance(exp, int) and not isinstance(exp, bool):
        if abs(exp) > _MAX_POW_EXPONENT and mod is None:
            raise ValueError(f"Số mũ {exp} vượt quá giới hạn an toàn sandbox ({_MAX_POW_EXPONENT}).")
        if isinstance(base, int) and not isinstance(base, bool) and abs(base) > 1 and mod is None:
            est_bits = abs(exp) * base.bit_length()
            if est_bits > _MAX_INT_DIGITS * 4:
                raise MemoryError("Phép lũy thừa vượt quá giới hạn bộ nhớ số nguyên trong sandbox.")
    if mod is not None:
        return builtins.pow(base, exp, mod)
    return builtins.pow(base, exp)



def _safe_mult(left: Any, right: Any) -> Any:
    if isinstance(left, (str, bytes, bytearray, list, tuple)) and isinstance(right, int) and not isinstance(right, bool):
        if right > 0 and len(left) * right > _MAX_SEQ_ALLOC:
            raise MemoryError(f"Cấp phát chuỗi/danh sách kích thước {len(left) * right} vượt quá giới hạn sandbox ({_MAX_SEQ_ALLOC}).")
    elif isinstance(right, (str, bytes, bytearray, list, tuple)) and isinstance(left, int) and not isinstance(left, bool):
        if left > 0 and len(right) * left > _MAX_SEQ_ALLOC:
            raise MemoryError(f"Cấp phát chuỗi/danh sách kích thước {len(right) * left} vượt quá giới hạn sandbox ({_MAX_SEQ_ALLOC}).")
    return left * right

def _safe_range(*args: Any) -> range:
    r = builtins.range(*args)
    if len(r) > _MAX_RANGE_LEN:
        raise MemoryError(f"range() độ dài {len(r)} vượt quá giới hạn sandbox ({_MAX_RANGE_LEN}).")
    return r


def _check_seq_size(seq: Any, label: str = "collection") -> Any:
    if hasattr(seq, "__len__"):
        if len(seq) > _MAX_SEQ_ALLOC:
            raise MemoryError(f"{label} kích thước {len(seq)} vượt quá giới hạn sandbox ({_MAX_SEQ_ALLOC}).")
    return seq


def _bounded_iter(iterable: Any, limit: int = _MAX_SEQ_ALLOC, label: str = "iterable") -> list[Any]:
    out: list[Any] = []
    for item in iterable:
        out.append(item)
        if len(out) > limit:
            raise MemoryError(f"{label} vượt quá giới hạn {limit} phần tử trong sandbox.")
    return out


def _safe_sum(iterable: Any, start: Any = 0) -> Any:
    total = start
    count = 0
    for item in iterable:
        count += 1
        if count > _MAX_RANGE_LEN:
            raise MemoryError(f"sum() vượt quá giới hạn {_MAX_RANGE_LEN} phần tử trong sandbox.")
        total = total + item
    return total


def _safe_list(iterable: Any = ()) -> list[Any]:
    if isinstance(iterable, (list, tuple, range, str, bytes, bytearray, set, frozenset, dict)):
        _check_seq_size(iterable, "list")
        return builtins.list(iterable)
    return _bounded_iter(iterable, _MAX_SEQ_ALLOC, "list")


def _safe_tuple(iterable: Any = ()) -> tuple[Any, ...]:
    if isinstance(iterable, (list, tuple, range, str, bytes, bytearray, set, frozenset, dict)):
        _check_seq_size(iterable, "tuple")
        return builtins.tuple(iterable)
    return builtins.tuple(_bounded_iter(iterable, _MAX_SEQ_ALLOC, "tuple"))


def _safe_set(iterable: Any = ()) -> set[Any]:
    if isinstance(iterable, (list, tuple, range, str, bytes, bytearray, set, frozenset, dict)):
        _check_seq_size(iterable, "set")
        return builtins.set(iterable)
    return builtins.set(_bounded_iter(iterable, _MAX_SEQ_ALLOC, "set"))


def _safe_frozenset(iterable: Any = ()) -> frozenset[Any]:
    if isinstance(iterable, (list, tuple, range, str, bytes, bytearray, set, frozenset, dict)):
        _check_seq_size(iterable, "frozenset")
        return builtins.frozenset(iterable)
    return builtins.frozenset(_bounded_iter(iterable, _MAX_SEQ_ALLOC, "frozenset"))


def _safe_bytes(source: Any = b"", *args: Any, **kwargs: Any) -> bytes:
    if isinstance(source, int) and source > _MAX_SEQ_ALLOC:
        raise MemoryError(f"bytes({source}) vượt quá giới hạn sandbox ({_MAX_SEQ_ALLOC}).")
    if hasattr(source, "__len__") and len(source) > _MAX_SEQ_ALLOC:
        raise MemoryError(f"bytes() vượt quá giới hạn sandbox ({_MAX_SEQ_ALLOC}).")
    return builtins.bytes(source, *args, **kwargs)


def _safe_bytearray(source: Any = b"", *args: Any, **kwargs: Any) -> bytearray:
    if isinstance(source, int) and source > _MAX_SEQ_ALLOC:
        raise MemoryError(f"bytearray({source}) vượt quá giới hạn sandbox ({_MAX_SEQ_ALLOC}).")
    if hasattr(source, "__len__") and len(source) > _MAX_SEQ_ALLOC:
        raise MemoryError(f"bytearray() vượt quá giới hạn sandbox ({_MAX_SEQ_ALLOC}).")
    return builtins.bytearray(source, *args, **kwargs)


_SANDBOX_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "_SANDBOX_DEADLINE", default=None
)
_SANDBOX_TIMEOUT_SEC: contextvars.ContextVar[float] = contextvars.ContextVar(
    "_SANDBOX_TIMEOUT_SEC", default=5.0
)


def _validate_safe_regex(pattern: Any) -> None:
    if isinstance(pattern, bytes):
        pat_str = pattern.decode("latin1")
    elif isinstance(pattern, str):
        pat_str = pattern
    else:
        return
    if len(pat_str) > 2048:
        raise ValueError("Biểu thức regex quá dài trong sandbox (> 2048 ký tự).")
    stack: list[bool] = []
    in_char_class = False
    escaped = False
    for i, ch in enumerate(pat_str):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if in_char_class:
            if ch == "]":
                in_char_class = False
            continue
        if ch == "[":
            in_char_class = True
            continue
        if ch == "(":
            stack.append(False)
            continue
        if ch == ")":
            has_q = stack.pop() if stack else False
            nxt = pat_str[i + 1] if i + 1 < len(pat_str) else ""
            followed_by_q = nxt in ("+", "*", "{")
            if has_q and followed_by_q:
                raise SandboxViolationError(
                    "Biểu thức regex chứa quantifier lồng nhau có nguy cơ ReDoS."
                )
            if followed_by_q and stack:
                for idx in range(len(stack)):
                    stack[idx] = True
            continue
        if ch in ("+", "*", "{") and stack:
            for idx in range(len(stack)):
                stack[idx] = True


def _is_risky_regex(pattern: Any, text: Any) -> bool:
    if not isinstance(pattern, str) or not isinstance(text, str):
        return False
    if len(text) <= 16:
        return False
    return bool(_stdlib_re.search(r"[+*]|\{\d+,|\||\\[1-9]", pattern))


_REGEX_SUBPROCESS_CODE = (
    "import json, re, sys\n"
    "req = json.loads(sys.stdin.read())\n"
    "pat = re.compile(req['pattern'], req['flags'])\n"
    "op = req['op']\n"
    "s = req['string']\n"
    "if op in ('match', 'search', 'fullmatch'):\n"
    "    m = getattr(pat, op)(s)\n"
    "    out = {'matched': True, 'groups': [m.group(0), *m.groups()], 'span': list(m.span())} if m else {'matched': False}\n"
    "elif op == 'findall':\n"
    "    out = pat.findall(s)\n"
    "elif op == 'sub':\n"
    "    out = pat.sub(req['repl'], s, count=req.get('count', 0))\n"
    "elif op == 'split':\n"
    "    out = pat.split(s, maxsplit=req.get('maxsplit', 0))\n"
    "else:\n"
    "    raise ValueError(op)\n"
    "sys.stdout.write(json.dumps(out))\n"
)


class _SubprocessMatch:
    def __init__(self, groups: list[Any], span: tuple[int, int]) -> None:
        self._groups = groups
        self._span = span

    def group(self, idx: int = 0) -> Any:
        return self._groups[idx]

    def groups(self) -> tuple[Any, ...]:
        return tuple(self._groups[1:])

    def start(self) -> int:
        return self._span[0]

    def end(self) -> int:
        return self._span[1]

    def span(self) -> tuple[int, int]:
        return self._span


def _wrap_regex_module(mod: ModuleType) -> SimpleNamespace:
    def _guard_text(s: Any) -> str:
        if isinstance(s, (str, bytes)) and len(s) > _MAX_REGEX_INPUT_LEN:
            raise ValueError(f"Chuỗi đầu vào regex vượt quá giới hạn {_MAX_REGEX_INPUT_LEN} ký tự.")
        return s

    def _run_guarded(op: str, pattern: Any, flags: int, compiled: Any, s: Any, **extra: Any) -> Any:
        _guard_text(s)
        deadline = _SANDBOX_DEADLINE.get()
        if deadline is not None:
            rem = deadline - time.monotonic()
            timeout_sec = _SANDBOX_TIMEOUT_SEC.get()
            if rem <= 0:
                raise TimeoutError(f"Thực thi sandbox vượt quá giới hạn thời gian {timeout_sec}s.")
            if _is_risky_regex(pattern, s):
                is_str_repl = isinstance(extra.get("repl", ""), str)
                probe_op = op if is_str_repl else "findall"
                probe_extra = extra if is_str_repl else {}
                payload = {"op": probe_op, "pattern": pattern, "flags": int(flags), "string": s, **probe_extra}
                try:
                    proc = subprocess.run(
                        [sys.executable, "-c", _REGEX_SUBPROCESS_CODE],
                        input=_stdlib_json.dumps(payload),
                        text=True,
                        capture_output=True,
                        timeout=max(0.01, rem),
                        check=True,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError(
                        f"Thực thi regex sandbox vượt quá giới hạn thời gian {timeout_sec}s."
                    ) from exc
                if is_str_repl:
                    data = _stdlib_json.loads(proc.stdout)
                    if op in ("match", "search", "fullmatch"):
                        if not data.get("matched"):
                            return None
                        return _SubprocessMatch(data["groups"], (data["span"][0], data["span"][1]))
                    return data
        if op == "sub":
            return compiled.sub(extra["repl"], s, count=extra.get("count", 0))
        if op == "split":
            return compiled.split(s, maxsplit=extra.get("maxsplit", 0))
        return getattr(compiled, op)(s)

    def _safe_compile(pattern: Any, flags: int = 0) -> Any:
        _validate_safe_regex(pattern)
        compiled = _stdlib_re.compile(pattern, flags)

        class _SafePattern:
            def match(self, string: Any, *a: Any, **kw: Any) -> Any:
                if a or kw:
                    return compiled.match(_guard_text(string), *a, **kw)
                return _run_guarded("match", pattern, flags, compiled, string)

            def search(self, string: Any, *a: Any, **kw: Any) -> Any:
                if a or kw:
                    return compiled.search(_guard_text(string), *a, **kw)
                return _run_guarded("search", pattern, flags, compiled, string)

            def fullmatch(self, string: Any, *a: Any, **kw: Any) -> Any:
                if a or kw:
                    return compiled.fullmatch(_guard_text(string), *a, **kw)
                return _run_guarded("fullmatch", pattern, flags, compiled, string)

            def findall(self, string: Any, *a: Any, **kw: Any) -> Any:
                if a or kw:
                    return compiled.findall(_guard_text(string), *a, **kw)
                return _run_guarded("findall", pattern, flags, compiled, string)

            def sub(self, repl: Any, string: Any, count: int = 0) -> Any:
                return _run_guarded("sub", pattern, flags, compiled, string, repl=repl, count=count)

            def split(self, string: Any, maxsplit: int = 0) -> Any:
                return _run_guarded("split", pattern, flags, compiled, string, maxsplit=maxsplit)

        return _SafePattern()

    return SimpleNamespace(
        compile=_safe_compile,
        match=lambda p, s, flags=0: _safe_compile(p, flags).match(s),
        search=lambda p, s, flags=0: _safe_compile(p, flags).search(s),
        fullmatch=lambda p, s, flags=0: _safe_compile(p, flags).fullmatch(s),
        findall=lambda p, s, flags=0: _safe_compile(p, flags).findall(s),
        sub=lambda p, r, s, count=0, flags=0: _safe_compile(p, flags).sub(r, s, count=count),
        split=lambda p, s, maxsplit=0, flags=0: _safe_compile(p, flags).split(s, maxsplit=maxsplit),
        escape=_stdlib_re.escape,
        IGNORECASE=_stdlib_re.IGNORECASE,
        MULTILINE=_stdlib_re.MULTILINE,
        DOTALL=_stdlib_re.DOTALL,
        VERBOSE=_stdlib_re.VERBOSE,
        ASCII=_stdlib_re.ASCII,
        I=_stdlib_re.I,
        M=_stdlib_re.M,
        S=_stdlib_re.S,
        X=_stdlib_re.X,
        A=_stdlib_re.A,
    )


def _extract_const_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _extract_const_int(node.operand)
        return -inner if inner is not None else None
    return None


def validate_sandbox_ast(tree: ast.AST) -> None:
    """Duyệt toàn bộ AST và ném ``SandboxViolationError`` nếu phát hiện hành vi bị cấm."""
    if not isinstance(tree, ast.AST):
        raise TypeError("tree phải là một đối tượng ast.AST hợp lệ.")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_MODULES or root_mod not in _ALLOWED_MODULES:
                    raise SandboxViolationError(
                        f"Không được phép import module '{alias.name}' trong sandbox."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise SandboxViolationError(
                    "Không được phép dùng relative import trong sandbox."
                )
            if not node.module:
                raise SandboxViolationError(
                    "Không được phép import module không xác định trong sandbox."
                )
            root_mod = node.module.split(".")[0]
            if root_mod in _FORBIDDEN_MODULES or root_mod not in _ALLOWED_MODULES:
                raise SandboxViolationError(
                    f"Không được phép import từ module '{node.module}' trong sandbox."
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                raise SandboxViolationError(
                    f"Không được phép gọi hàm '{node.func.id}' trong sandbox."
                )
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"format", "format_map"}:
                raise SandboxViolationError(
                    f"Không được phép gọi '.{node.func.attr}()' trong sandbox để chống attribute traversal."
                )
        elif isinstance(node, (ast.Yield, ast.YieldFrom, ast.GeneratorExp)):
            raise SandboxViolationError(
                "Không được phép dùng generator/yield trong sandbox."
            )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                raise SandboxViolationError(
                    f"Không được phép truy cập thuộc tính '{node.attr}' trong sandbox."
                )
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                exp = _extract_const_int(node.right)
                if exp is not None and abs(exp) > _MAX_POW_EXPONENT:
                    raise SandboxViolationError(
                        f"Số mũ {exp} vượt quá giới hạn an toàn sandbox ({_MAX_POW_EXPONENT})."
                    )
            elif isinstance(node.op, ast.LShift):
                shift = _extract_const_int(node.right)
                if shift is not None and (shift < 0 or shift > _MAX_SHIFT_BITS):
                    raise SandboxViolationError(
                        f"Dịch bit {shift} vượt quá giới hạn an toàn sandbox ({_MAX_SHIFT_BITS})."
                    )
            elif isinstance(node.op, ast.Mult):
                for side in (node.left, node.right):
                    val = _extract_const_int(side)
                    if val is not None and val > _MAX_SEQ_ALLOC:
                        other = node.right if side is node.left else node.left
                        if isinstance(other, (ast.List, ast.Tuple, ast.Constant)) and (
                            not isinstance(other, ast.Constant) or isinstance(other.value, (str, bytes))
                        ):
                            raise SandboxViolationError(
                                f"Nhân chuỗi/danh sách với {val} vượt quá giới hạn cấp phát sandbox ({_MAX_SEQ_ALLOC})."
                            )


class _SandboxAstGuard(ast.NodeTransformer):
    """Chuyển đổi các phép toán C-level nguy hiểm (``**``, ``*``) sang helper có kiểm tra biên."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="pow", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        if isinstance(node.op, ast.Mult):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="_kyn_safe_mult", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, (ast.Pow, ast.Mult)) and isinstance(node.target, ast.Name):
            fn_name = "pow" if isinstance(node.op, ast.Pow) else "_kyn_safe_mult"
            load_target = ast.copy_location(ast.Name(id=node.target.id, ctx=ast.Load()), node.target)
            call_node = ast.copy_location(
                ast.Call(
                    func=ast.Name(id=fn_name, ctx=ast.Load()),
                    args=[load_target, node.value],
                    keywords=[],
                ),
                node,
            )
            return ast.copy_location(ast.Assign(targets=[node.target], value=call_node), node)
        return node


def _safe_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] | list[str] = (),
    level: int = 0,
) -> Any:
    """Hàm ``__import__`` an toàn chỉ cho phép các module trong whitelist."""
    if level != 0:
        raise SandboxViolationError("Không được phép dùng relative import trong sandbox.")

    root_mod = name.split(".")[0]
    if root_mod in _FORBIDDEN_MODULES or root_mod not in _ALLOWED_MODULES:
        raise SandboxViolationError(
            f"Không được phép import module '{name}' trong sandbox."
        )

    mapped_root = _MODULE_ALIASES.get(root_mod, root_mod)
    if mapped_root == "string":
        return SimpleNamespace(
            ascii_letters=_stdlib_string.ascii_letters,
            ascii_lowercase=_stdlib_string.ascii_lowercase,
            ascii_uppercase=_stdlib_string.ascii_uppercase,
            digits=_stdlib_string.digits,
            hexdigits=_stdlib_string.hexdigits,
            octdigits=_stdlib_string.octdigits,
            punctuation=_stdlib_string.punctuation,
            whitespace=_stdlib_string.whitespace,
            printable=_stdlib_string.printable,
            capwords=_stdlib_string.capwords,
        )
    if mapped_root != root_mod:
        parts = name.split(".")
        parts[0] = mapped_root
        target_name = ".".join(parts)
    else:
        target_name = name

    mod = builtins.__import__(target_name, globals_dict, locals_dict, fromlist, level)
    if mapped_root == "re":
        return _wrap_regex_module(mod)

    safe_attrs = {}
    for attr_name in dir(mod):
        if attr_name.startswith("_") or attr_name in _FORBIDDEN_ATTRS or attr_name in _FORBIDDEN_MODULES:
            continue
        try:
            val = getattr(mod, attr_name)
        except Exception:
            continue
        if isinstance(val, ModuleType):
            continue
        safe_attrs[attr_name] = val
    return SimpleNamespace(**safe_attrs)


def create_sandbox_builtins() -> dict[str, Any]:
    """Tạo từ điển ``__builtins__`` an toàn cho môi trường thực thi sandbox."""
    return {
        # Xuất ra màn hình
        "print": print,
        "in_ra": print,
        # Toán học & số học (có kiểm tra biên C-level)
        "abs": abs,
        "round": round,
        "pow": _safe_pow,
        "_kyn_safe_mult": _safe_mult,
        "divmod": divmod,
        "sum": _safe_sum,
        "min": min,
        "max": max,
        "bin": bin,
        "hex": hex,
        "oct": oct,
        # Kiểu dữ liệu & chuyển đổi (có giới hạn cấp phát)
        "bool": bool,
        "int": int,
        "float": float,
        "str": str,
        "bytes": _safe_bytes,
        "bytearray": _safe_bytearray,
        "complex": complex,
        "list": _safe_list,
        "tuple": _safe_tuple,
        "dict": dict,
        "set": _safe_set,
        "frozenset": _safe_frozenset,
        "slice": slice,
        # Tiện ích duyệt & xử lý chuỗi/tập hợp
        "range": _safe_range,
        "len": len,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "sorted": sorted,
        "reversed": reversed,
        "all": all,
        "any": any,
        "iter": iter,
        "next": next,
        "chr": chr,
        "ord": ord,
        "repr": repr,
        "ascii": ascii,
        "format": _safe_format_value,
        "safe_format": _safe_format_str,
        "hash": hash,
        # Kiểm tra kiểu
        "isinstance": isinstance,
        "issubclass": issubclass,
        "callable": callable,
        # Ngoại lệ chuẩn
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "ZeroDivisionError": ZeroDivisionError,
        "RuntimeError": RuntimeError,
        "ArithmeticError": ArithmeticError,
        "LookupError": LookupError,
        "AttributeError": AttributeError,
        "NameError": NameError,
        "StopIteration": StopIteration,
        "AssertionError": AssertionError,
        "NotImplementedError": NotImplementedError,
        "OverflowError": OverflowError,
        "MemoryError": MemoryError,
        "TimeoutError": TimeoutError,
        "PermissionError": PermissionError,
        "SandboxViolationError": SandboxViolationError,
        # Import an toàn theo whitelist
        "__import__": _safe_import,
    }


def execute_sandboxed(
    source: str,
    filename: str = "<sandbox>",
    custom_globals: dict[str, Any] | None = None,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Dịch, kiểm tra AST và thực thi mã nguồn Kyn trong sandbox có giới hạn thời gian."""
    transpiled = DEFAULT_TRANSPILER.transpile(source)
    tree = ast.parse(transpiled, filename=filename)
    validate_sandbox_ast(tree)
    tree = ast.fix_missing_locations(_SandboxAstGuard().visit(tree))
    code_obj = compile(tree, filename=filename, mode="exec")

    exec_globals: dict[str, Any] = {
        "__builtins__": create_sandbox_builtins(),
        "__name__": "__sandbox__",
    }
    if custom_globals:
        for key, value in custom_globals.items():
            if key != "__builtins__":
                exec_globals[key] = value

    deadline = time.monotonic() + timeout_sec

    def _trace_timeout(frame: FrameType, event: str, arg: Any) -> Any:
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Thực thi sandbox vượt quá giới hạn thời gian {timeout_sec}s."
            )
        if event == "call":
            frame.f_trace_lines = True
            return _trace_timeout
        return _trace_timeout

    if timeout_sec <= 0:
        raise TimeoutError(
            f"Thực thi sandbox vượt quá giới hạn thời gian {timeout_sec}s."
        )

    previous_trace = sys.gettrace()
    previous_int_digits = sys.get_int_max_str_digits()
    tok_deadline = _SANDBOX_DEADLINE.set(deadline)
    tok_timeout = _SANDBOX_TIMEOUT_SEC.set(timeout_sec)
    sys.set_int_max_str_digits(_MAX_INT_DIGITS)
    sys.settrace(_trace_timeout)
    try:
        exec(code_obj, exec_globals)
    finally:
        sys.settrace(previous_trace)
        sys.set_int_max_str_digits(previous_int_digits)
        _SANDBOX_DEADLINE.reset(tok_deadline)
        _SANDBOX_TIMEOUT_SEC.reset(tok_timeout)

    return exec_globals
