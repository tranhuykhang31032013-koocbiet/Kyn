"""
Bộ tiền xử lý Cú pháp Siêu cấp Kyn v1.0.0 (`kyn/super_syntax.py`).

Chuyển đổi các cú pháp siêu cấp hiện đại sang mã nguồn tương thích Python chuẩn,
bảo vệ tuyệt đối chuỗi và chú thích:

1. **Pipeline operator `|>`** (đơn dòng & đa dòng trong ngoặc, hỗ trợ placeholder `_`).
2. **Optional Chaining có Short-Circuit đầy đủ (`?.`, `?[...]`, `?.(...)`)**:
   - `a?.f()`          -> `_kyn_opt_eval(a, lambda _o0: _o0.f())` (không crash `None()`).
   - `a?.b.c`          -> `_kyn_opt_eval(a, lambda _o0: _kyn_opt_attr(_o0, 'b').c)` (short-circuit khi `a is None`).
   - `a?.b?.c(1, 2)`   -> short-circuit từng bước, không tính đối số khi ngắn mạch.
   - `d?["k"]?[0]`     -> `_kyn_opt_eval(d, lambda _o0: _kyn_opt_eval(_kyn_opt_idx(_o0, "k"), ...))`.
   - `fn?.(1, 2)`      -> gọi hàm an toàn khi `fn` có thể là `None`.
3. **Nullish coalescing (`??`, `??=`)**: lười, bảo toàn `0`, `""`, `False`, `[]`.
4. **Range literals (`..`, `..=`)**: hỗ trợ đầy đủ số âm (`-3..3`, `3..-1`, `-5..=-1`) và biểu thức,
   bảo vệ hoàn toàn `...` và số thực `1.5`.
5. **PEP 810 Lazy Imports**: hỗ trợ cả `lazy import mod [as a]` và `lazy from mod import x [as y], z`.
6. **Câu lệnh hiện đại**: `defer`/`trì_hoãn`, `const`/`hằng`, `repeat`/`lặp_lại`, `unless`/`trừ_khi`, `until`/`cho_đến`.
"""

import re
import unicodedata

_FAST_MARKERS = (
    "|>",
    "?.",
    "?[",
    "??",
    "..",
    "lazy ",
    "nhập lười ",
    "nhap luoi ",
    "defer ",
    "trì_hoãn ",
    "tri_hoan ",
    "const ",
    "hằng ",
    "repeat ",
    "lặp_lại ",
    "lap_lai ",
    "unless ",
    "trừ_khi ",
    "tru_khi ",
    "until ",
    "cho_đến ",
    "cho_den ",
)

_IDENT_RE = re.compile(r"[A-Za-z_\u00C0-\u1EF9][A-Za-z0-9_\u00C0-\u1EF9]*")

_STMT_LAZY_IMPORT_RE = re.compile(
    r"^(\s*)(?:lazy\s+import|nhập\s+lười|nhap\s+luoi)\s+([A-Za-z_][A-Za-z0-9_.]*)"
    r"(?:\s+(?:as|như|nhu|thành|thanh)\s+([A-Za-z_\u00C0-\u1EF9][A-Za-z0-9_\u00C0-\u1EF9]*))?\s*(#.*)?$"
)
_STMT_LAZY_FROM_RE = re.compile(
    r"^(\s*)(?:lazy\s+from|từ\s+lười|tu\s+luoi)\s+([A-Za-z_][A-Za-z0-9_.]*)\s+"
    r"(?:import|nhập|nhap)\s+(.+?)\s*(#.*)?$"
)
_STMT_DEFER_RE = re.compile(r"^(\s*)(?:defer|trì_hoãn|tri_hoan)\s+(.+)$")
_STMT_CONST_RE = re.compile(
    r"^(\s*)(?:const|hằng)\s+([A-Za-z_\u00C0-\u1EF9][A-Za-z0-9_\u00C0-\u1EF9]*)\s*=\s*(.+)$"
)
_STMT_REPEAT_RE = re.compile(r"^(\s*)(?:repeat|lặp_lại|lap_lai)\s+(.+):\s*(#.*)?$")
_STMT_UNLESS_RE = re.compile(r"^(\s*)(?:unless|trừ_khi|tru_khi)\s+(.+):\s*(#.*)?$")
_STMT_UNTIL_RE = re.compile(r"^(\s*)(?:until|cho_đến|cho_den)\s+(.+):\s*(#.*)?$")


def _has_super_syntax(source: str) -> bool:
    for marker in _FAST_MARKERS:
        if marker in source:
            return True
    return False


def _mask_strings_and_comments(text: str) -> tuple[str, list[str]]:
    """Che toàn bộ chuỗi và chú thích bằng placeholder an toàn trước khi biến đổi cú pháp."""
    literals: list[str] = []
    out: list[str] = []
    n = len(text)
    i = 0

    while i < n:
        ch = text[i]
        if ch == "#":
            j = i
            while j < n and text[j] != "\n":
                j += 1
            idx = len(literals)
            literals.append(text[i:j])
            out.append(f"__KYN_CMT_{idx}__")
            i = j
            continue

        if ch in ("'", '"') or (
            ch in "rRuUbBfF"
            and (
                (i + 1 < n and text[i + 1] in ("'", '"'))
                or (i + 2 < n and text[i + 1] in "rRuUbBfF" and text[i + 2] in ("'", '"'))
            )
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            start = i
            while i < n and text[i] in "rRuUbBfF":
                i += 1
            quote = text[i]
            if i + 2 < n and text[i : i + 3] == quote * 3:
                delim = quote * 3
                i += 3
                while i < n:
                    if text[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if text[i : i + 3] == delim:
                        i += 3
                        break
                    i += 1
            else:
                i += 1
                while i < n:
                    if text[i] == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if text[i] == quote or text[i] == "\n":
                        if text[i] == quote:
                            i += 1
                        break
                    i += 1
            idx = len(literals)
            literals.append(text[start:i])
            out.append(f"__KYN_STR_{idx}__")
            continue

        out.append(ch)
        i += 1

    return "".join(out), literals


def _unmask_literals(text: str, literals: list[str]) -> str:
    if not literals:
        return text
    return re.sub(
        r"__KYN_(?:STR|CMT)_(\d+)__",
        lambda m: literals[int(m.group(1))],
        text,
    )


def _split_top_level(expr: str, sep: str) -> list[str]:
    """Tách biểu thức theo `sep` ở cấp ngoặc 0."""
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(expr)
    sep_len = len(sep)
    while i < n:
        ch = expr[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and expr[i : i + sep_len] == sep:
            parts.append(expr[start:i])
            i += sep_len
            start = i
            continue
        i += 1
    parts.append(expr[start:])
    return parts


def _find_matching_bracket(s: str, open_idx: int) -> int:
    pairs = {"(": ")", "[": "]", "{": "}"}
    open_ch = s[open_idx]
    close_ch = pairs[open_ch]
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == open_ch:
            depth += 1
        elif s[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _extract_left_operand(s: str, op_pos: int) -> tuple[int, str]:
    """Quét ngược từ vị trí `op_pos` để lấy trọn vẹn biểu thức toán hạng bên trái."""
    end = op_pos
    while end > 0 and s[end - 1] in " \t":
        end -= 1
    pos = end - 1
    if pos < 0:
        return op_pos, ""

    while pos >= 0:
        ch = s[pos]
        if ch in ")]}":
            close_ch = ch
            open_ch = {")": "(", "]": "[", "}": "{"}[close_ch]
            depth = 1
            pos -= 1
            while pos >= 0 and depth > 0:
                if s[pos] == close_ch:
                    depth += 1
                elif s[pos] == open_ch:
                    depth -= 1
                pos -= 1
            continue
        if ch.isalnum() or ch == "_" or ch == "." or unicodedata.category(ch).startswith("M"):
            pos -= 1
            continue
        break

    start = pos + 1
    return start, s[start:end].strip()


def _parse_postfix_chain(text: str, pos: int) -> tuple[list[tuple[str, str]], int]:
    """
    Quét toàn bộ chuỗi toán tử hậu tố bắt đầu tại `pos`:
    - `?.(` -> ('opt_call', args_str)
    - `?.ident` -> ('opt_attr', ident)
    - `?[inner]` -> ('opt_idx', inner)
    - `.ident` -> ('attr', ident)
    - `[inner]` -> ('idx', inner)
    - `(args)` -> ('call', args_str)
    """
    steps: list[tuple[str, str]] = []
    n = len(text)
    i = pos

    while i < n:
        if text[i : i + 3] == "?.(":
            close = _find_matching_bracket(text, i + 2)
            if close == -1:
                break
            inner = _transform_expression_operators(text[i + 3 : close])
            steps.append(("opt_call", inner))
            i = close + 1
            continue
        if text[i : i + 2] == "?.":
            m = _IDENT_RE.match(text, i + 2)
            if not m:
                break
            steps.append(("opt_attr", m.group(0)))
            i = m.end()
            continue
        if text[i : i + 2] == "?[":
            close = _find_matching_bracket(text, i + 1)
            if close == -1:
                break
            inner = _transform_expression_operators(text[i + 2 : close].strip())
            steps.append(("opt_idx", inner))
            i = close + 1
            continue
        if text[i] == "." and text[i : i + 2] != "..":
            m = _IDENT_RE.match(text, i + 1)
            if not m:
                break
            steps.append(("attr", m.group(0)))
            i = m.end()
            continue
        if text[i] == "[":
            close = _find_matching_bracket(text, i)
            if close == -1:
                break
            inner = _transform_expression_operators(text[i + 1 : close])
            steps.append(("idx", inner))
            i = close + 1
            continue
        if text[i] == "(":
            close = _find_matching_bracket(text, i)
            if close == -1:
                break
            inner = _transform_expression_operators(text[i + 1 : close])
            steps.append(("call", inner))
            i = close + 1
            continue
        break

    return steps, i


def _build_short_circuit_chain(root: str, steps: list[tuple[str, str]], depth: int = 0) -> str:
    """
    Biên dịch chuỗi hậu tố chứa `?.`/`?[` thành biểu thức `_kyn_opt_eval` có short-circuit thật:
    - `a?.f()`          -> `_kyn_opt_eval(a, lambda _o0: _o0.f())`
    - `a?.b.c`          -> `_kyn_opt_eval(a, lambda _o0: _kyn_opt_attr(_o0, 'b').c)`
    - `a?.b?.c(1)`      -> `_kyn_opt_eval(a, lambda _o0: _kyn_opt_eval(_kyn_opt_attr(_o0, 'b'), lambda _o1: _o1.c(1)))`
    """
    # Tìm bước optional đầu tiên trong `steps`
    first_opt = -1
    for idx, (kind, _) in enumerate(steps):
        if kind in ("opt_attr", "opt_idx", "opt_call"):
            first_opt = idx
            break

    if first_opt == -1:
        expr = root
        for kind, val in steps:
            if kind == "attr":
                expr = f"{expr}.{val}"
            elif kind == "idx":
                expr = f"{expr}[{val}]"
            elif kind == "call":
                expr = f"{expr}({val})"
        return expr

    # Áp dụng các bước thường đứng trước bước optional đầu tiên
    base = _build_short_circuit_chain(root, steps[:first_opt], depth)
    var = f"_kyn_o{depth}"
    opt_kind, opt_val = steps[first_opt]
    rest = steps[first_opt + 1 :]

    if opt_kind == "opt_call":
        step_expr = f"{var}({opt_val})"
        tail_expr = _build_short_circuit_chain(step_expr, rest, depth + 1)
    elif opt_kind == "opt_idx":
        step_expr = f"_kyn_opt_idx({var}, {opt_val})"
        tail_expr = _build_short_circuit_chain(step_expr, rest, depth + 1)
    else:
        # opt_attr: nếu ngay sau là lời gọi `(args)` thì dùng `{var}.{attr}(args)` trực tiếp
        # để khi đối tượng khác None sẽ gọi đúng phương thức (và vẫn short-circuit khi base là None).
        if rest and rest[0][0] == "call":
            call_args = rest[0][1]
            step_expr = f"{var}.{opt_val}({call_args})"
            tail_expr = _build_short_circuit_chain(step_expr, rest[1:], depth + 1)
        else:
            step_expr = f"_kyn_opt_attr({var}, {opt_val!r})"
            tail_expr = _build_short_circuit_chain(step_expr, rest, depth + 1)

    return f"_kyn_opt_eval({base}, lambda {var}: {tail_expr})"


def _transform_optional_chaining(text: str) -> str:
    """Chuyển đổi toàn bộ chuỗi optional chaining (`?.`, `?[...]`, `?.(...)`) với short-circuit thực thụ."""
    guard = 0
    while ("?." in text or "?[" in text) and guard < 64:
        guard += 1
        idx_dot = text.find("?.")
        idx_brk = text.find("?[")
        if idx_dot == -1:
            pos = idx_brk
        elif idx_brk == -1:
            pos = idx_dot
        else:
            pos = min(idx_dot, idx_brk)

        lhs_start, lhs = _extract_left_operand(text, pos)
        if not lhs:
            break

        steps, end_pos = _parse_postfix_chain(text, pos)
        if not steps:
            break

        replacement = _build_short_circuit_chain(lhs, steps, depth=0)
        text = text[:lhs_start] + replacement + text[end_pos:]
    return text


_RANGE_RE = re.compile(
    r"(?<!\.)(?P<prefix>^|[\s(\[{,=:+\-*/%<>!])"
    r"(?P<lo>-?(?:[A-Za-z0-9_\u00C0-\u1EF9]+(?:\([^()]*\))?|\([^()]+\)))\s*\.\.(?P<eq>=?)\s*"
    r"(?P<hi>-?(?:[A-Za-z0-9_\u00C0-\u1EF9]+(?:\([^()]*\))?|\([^()]+\)))(?!\.)"
)


def _transform_ranges(text: str) -> str:
    """Chuyển đổi `a..=b` -> `range(a, (b) + 1)` và `a..b` -> `range(a, b)`, hỗ trợ số âm (`-3..3`, `3..-1`)."""
    def _repl(m: re.Match) -> str:
        prefix = m.group("prefix")
        lo = m.group("lo")
        eq = m.group("eq")
        hi = m.group("hi")
        if eq == "=":
            return f"{prefix}range({lo}, ({hi}) + 1)"
        return f"{prefix}range({lo}, {hi})"

    return _RANGE_RE.sub(_repl, text)


def _apply_pipe_step(lhs: str, rhs: str) -> str:
    """Ghép một bước `lhs |> rhs` hỗ trợ hàm đơn, gọi hàm thiếu đối số đầu và placeholder `_`."""
    rhs = rhs.strip()
    if not rhs:
        return lhs

    if rhs.endswith(")"):
        depth = 0
        open_idx = -1
        for i in range(len(rhs) - 1, -1, -1):
            if rhs[i] == ")":
                depth += 1
            elif rhs[i] == "(":
                depth -= 1
                if depth == 0:
                    open_idx = i
                    break
        if open_idx > 0:
            callee = rhs[:open_idx].strip()
            inner = rhs[open_idx + 1 : -1].strip()
            if callee and not callee.endswith(("lambda",)):
                if not inner:
                    return f"{callee}({lhs})"
                args = _split_top_level(inner, ",")
                replaced = False
                new_args: list[str] = []
                for arg in args:
                    stripped = arg.strip()
                    if stripped == "_":
                        new_args.append(lhs)
                        replaced = True
                    elif re.search(r"(?<![A-Za-z0-9_])_(?![A-Za-z0-9_])", stripped):
                        new_args.append(
                            re.sub(r"(?<![A-Za-z0-9_])_(?![A-Za-z0-9_])", f"({lhs})", stripped)
                        )
                        replaced = True
                    else:
                        new_args.append(stripped)
                if replaced:
                    return f"{callee}({', '.join(new_args)})"
                return f"{callee}({lhs}, {inner})"

    return f"({rhs})({lhs})" if " " in rhs else f"{rhs}({lhs})"


def _transform_pipeline_expr(expr: str) -> str:
    """Biến đổi chuỗi toán tử pipeline `a |> b |> c` trên một biểu thức."""
    if "|>" not in expr:
        return expr
    out: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        if expr[i] in "([{":
            close = _find_matching_bracket(expr, i)
            if close != -1:
                inner = expr[i + 1 : close]
                if "|>" in inner:
                    inner = ", ".join(
                        _transform_pipeline_expr(seg) if "|>" in seg else seg
                        for seg in _split_top_level(inner, ",")
                    )
                out.append(expr[i] + inner + expr[close])
                i = close + 1
                continue
        out.append(expr[i])
        i += 1
    expr = "".join(out)

    if "|>" not in expr:
        return expr

    stages = _split_top_level(expr, "|>")
    if len(stages) == 1:
        return expr

    acc = stages[0].strip()
    for stage in stages[1:]:
        acc = _apply_pipe_step(acc, stage)
    return acc


def _transform_nullish_expr(expr: str) -> str:
    """Biến đổi toán tử hợp nhất null `a ?? b ?? c` thành `_kyn_nullish(a, lambda: (...))`."""
    if "??" not in expr:
        return expr
    out: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        if expr[i] in "([{":
            close = _find_matching_bracket(expr, i)
            if close != -1:
                inner = expr[i + 1 : close]
                if "??" in inner:
                    inner = ", ".join(
                        _transform_nullish_expr(seg) if "??" in seg else seg
                        for seg in _split_top_level(inner, ",")
                    )
                out.append(expr[i] + inner + expr[close])
                i = close + 1
                continue
        out.append(expr[i])
        i += 1
    expr = "".join(out)

    parts = _split_top_level(expr, "??")
    if len(parts) == 1:
        return expr

    acc = parts[-1].strip()
    for left in reversed(parts[:-1]):
        acc = f"_kyn_nullish({left.strip()}, lambda: ({acc}))"
    return acc


def _transform_expression_operators(expr: str) -> str:
    """Áp dụng theo thứ tự ưu tiên: `?.`/`?[` -> `..`/`..=` -> `|>` -> `??`."""
    if "?." in expr or "?[" in expr:
        expr = _transform_optional_chaining(expr)
    if ".." in expr:
        expr = _transform_ranges(expr)
    if "|>" in expr:
        expr = _transform_pipeline_expr(expr)
    if "??" in expr:
        expr = _transform_nullish_expr(expr)
    return expr


def _find_top_level_assign_eq(line: str) -> int:
    """Tìm vị trí dấu `=` của phép gán ở cấp ngoặc 0."""
    depth = 0
    n = len(line)
    for i, ch in enumerate(line):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == "=":
            prev_c = line[i - 1] if i > 0 else ""
            next_c = line[i + 1] if i + 1 < n else ""
            if prev_c not in ("=", "!", "<", ">", ":", "+", "-", "*", "/", "%", "&", "|", "^", "?") and next_c != "=":
                return i
    return -1


def _transform_single_line(line: str) -> str:
    """Biến đổi một dòng mã đã được che chuỗi/comment."""
    stripped = line.strip()
    if not stripped or stripped.startswith("__KYN_CMT_"):
        return line

    cmt_suffix = ""
    cmt_match = re.search(r"(\s*__KYN_CMT_\d+__)\s*$", line)
    work = line
    if cmt_match:
        cmt_suffix = cmt_match.group(1)
        work = line[: cmt_match.start()]

    # 1. Statement-level sugar
    m = _STMT_LAZY_FROM_RE.match(work)
    if m:
        indent, mod_name, names_str, _ = m.groups()
        stmts: list[str] = []
        for item in names_str.split(","):
            item = item.strip()
            if not item:
                continue
            as_m = re.match(
                r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(?:as|như|nhu|thành|thanh)\s+([A-Za-z_\u00C0-\u1EF9][A-Za-z0-9_\u00C0-\u1EF9]*))?$",
                item,
            )
            if as_m:
                attr, alias = as_m.groups()
                target = alias or attr
                stmts.append(f"{target} = _kyn_lazy_from({mod_name!r}, {attr!r})")
        if stmts:
            return f"{indent}{'; '.join(stmts)}{cmt_suffix}"

    m = _STMT_LAZY_IMPORT_RE.match(work)
    if m:
        indent, mod_name, alias, _ = m.groups()
        target = alias or mod_name.split(".")[0]
        return f"{indent}{target} = _kyn_lazy_import({mod_name!r}){cmt_suffix}"

    m = _STMT_DEFER_RE.match(work)
    if m:
        indent, expr = m.groups()
        expr = _transform_expression_operators(expr.strip())
        return f"{indent}_kyn_defer(lambda: ({expr})){cmt_suffix}"

    m = _STMT_CONST_RE.match(work)
    if m:
        indent, name, expr = m.groups()
        expr = _transform_expression_operators(expr.strip())
        return f"{indent}{name} = _kyn_const({name!r}, {expr}){cmt_suffix}"

    m = _STMT_REPEAT_RE.match(work)
    if m:
        indent, expr, _ = m.groups()
        expr = _transform_expression_operators(expr.strip())
        return f"{indent}for _kyn_rep in range({expr}):{cmt_suffix}"

    m = _STMT_UNLESS_RE.match(work)
    if m:
        indent, expr, _ = m.groups()
        expr = _transform_expression_operators(expr.strip())
        return f"{indent}if not ({expr}):{cmt_suffix}"

    m = _STMT_UNTIL_RE.match(work)
    if m:
        indent, expr, _ = m.groups()
        expr = _transform_expression_operators(expr.strip())
        return f"{indent}while not ({expr}):{cmt_suffix}"

    # 2. Nullish coalescing assignment: `x ??= expr`
    if "??=" in work:
        assign_match = re.match(r"^(\s*)([^\s=]+)\s*\?\?=\s*(.+)$", work)
        if assign_match:
            indent, lhs, rhs = assign_match.groups()
            rhs = _transform_expression_operators(rhs.strip())
            return f"{indent}{lhs} = {lhs} if {lhs} is not None else ({rhs}){cmt_suffix}"

    # 3. Các dòng có phép gán `lhs = rhs` hoặc `return rhs` chứa `|>` / `??`
    if "|>" in work or "??" in work:
        kw_match = re.match(
            r"^(\s*(?:return|trả\s+về|tra\s+ve|yield|assert|if|nếu|elif|còn\s+nếu|while|khi)\s+)(.+?)(\s*:?\s*)$",
            work,
        )
        if kw_match:
            prefix, body, tail = kw_match.groups()
            return f"{prefix}{_transform_expression_operators(body)}{tail}{cmt_suffix}"

        eq_pos = _find_top_level_assign_eq(work)
        if eq_pos != -1:
            lhs = work[:eq_pos]
            rhs = work[eq_pos + 1 :]
            return f"{lhs}= {_transform_expression_operators(rhs.strip())}{cmt_suffix}"

    return _transform_expression_operators(work) + cmt_suffix


def _collapse_multiline_super_ops(masked: str) -> str:
    """Gộp các biểu thức `|>` hoặc `??` trải nhiều dòng bên trong cặp ngoặc `(...)`/`[...]`."""
    out: list[str] = []
    i = 0
    n = len(masked)
    while i < n:
        ch = masked[i]
        if ch in "([":
            close = _find_matching_bracket(masked, i)
            if close != -1:
                block = masked[i : close + 1]
                if "\n" in block and ("|>" in block or "??" in block):
                    collapsed = re.sub(r"\s*__KYN_CMT_\d+__\s*", " ", block)
                    collapsed = re.sub(r"\r?\n\s*", " ", collapsed)
                    out.append(collapsed)
                    i = close + 1
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def preprocess_super_syntax(source_code: str) -> str:
    """
    Tiền xử lý cú pháp siêu cấp Kyn v1.0.0.
    Trả về nguyên bản trong O(1) nếu mã nguồn không dùng cú pháp mở rộng.
    """
    if not source_code or not _has_super_syntax(source_code):
        # Mã NFD: marker tiếng Việt trong _FAST_MARKERS là NFC nên cần
        # kiểm tra lại dạng NFC (chỉ khi có ký tự non-ASCII).
        if not source_code or source_code.isascii() or not _has_super_syntax(
            unicodedata.normalize("NFC", source_code)
        ):
            return source_code

    masked, literals = _mask_strings_and_comments(source_code)
    # Chuẩn hóa NFC phần mã (không phải chuỗi/comment đã mask) để regex
    # tiếng Việt khớp cả khi nguồn gõ NFD; literal được khôi phục nguyên văn.
    masked = unicodedata.normalize("NFC", masked)
    if "|>" in masked or "??" in masked:
        masked = _collapse_multiline_super_ops(masked)
    lines = masked.splitlines(keepends=True)
    result_lines: list[str] = []

    for raw_line in lines:
        eol = ""
        if raw_line.endswith("\r\n"):
            body, eol = raw_line[:-2], "\r\n"
        elif raw_line.endswith("\n"):
            body, eol = raw_line[:-1], "\n"
        else:
            body = raw_line

        transformed = _transform_single_line(body)
        result_lines.append(transformed + eol)

    joined = "".join(result_lines)
    return _unmask_literals(joined, literals)
