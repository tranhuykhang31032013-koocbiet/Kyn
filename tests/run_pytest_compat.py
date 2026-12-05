#!/usr/bin/env python3
"""
Trình chạy kiểm thử tương thích pytest chỉ sử dụng thư viện chuẩn (`tests/run_pytest_compat.py`) — Kyn.

Khả năng:
- Không cần cài `pytest`: tự đăng ký module `pytest` giả lập (`pytest.mark.skipif`,
  `pytest.mark.parametrize`, `pytest.raises`, `pytest.fail`, `pytest.skip`,
  `pytest.approx`, `pytest.MonkeyPatch`, `pytest.importorskip`, `pytest.param`...)
  vào `sys.modules["pytest"]`.
- Fixture `tmp_path`, `capsys`, `monkeypatch` (chdir/setattr/setenv/delenv/syspath_prepend,
  setitem, tự khôi phục trạng thái trong `finally`), fixture tùy chỉnh
  (`@pytest.fixture` scope function/module/session, `autouse`, fixture phụ thuộc
  fixture khác, yield+teardown).
- Mark module-level `pytestmark`, decorator `parametrize` (kể cả chồng nhiều lần).
- Chạy 100% test function theo thứ tự tên tệp, báo cáo PASS/FAIL/SKIP/ERROR và mã thoát chuẩn.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import pathlib
import re
import sys
import tempfile
import traceback
import types
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import Any

try:  # Python >= 3.11
    from typing import Self
except ImportError:  # Python 3.10: dùng TypeVar thay thế (annotation deferred nên an toàn)
    from typing import TypeVar

    Self = TypeVar("Self")  # type: ignore[misc, assignment]

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
TESTS_DIR = pathlib.Path(__file__).resolve().parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

# Bảo đảm đầu ra UTF-8 trên Windows/console cp1252.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Module pytest giả lập (chỉ stdlib)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _CompatMark:
    """Mark (của pytest giả lập): vừa là decorator, vừa là giá trị cho pytestmark.

    `@pytest.mark.skipif(...)` trên hàm: hành xử như decorator; module-level
    `pytestmark = pytest.mark.skipif(...)`: hành xử như một mark có sẵn
    name/args/kwargs (như pytest thật)."""

    name: str
    args: tuple[Any, ...]
    kwargs: dict

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        existing = getattr(fn, "pytestmark", [])
        if not isinstance(existing, list):
            existing = [existing]
        existing.append(self)
        fn.pytestmark = existing
        return fn


class _Skipped(Exception):
    """Ngoại lệ nội bộ mô phỏng `pytest.skip`."""


class _RaisesContext:
    """Context manager mô phỏng `pytest.raises(...)`."""

    def __init__(self, ngoại_lệ: Any, match: str | None = None) -> None:
        self.ngoại_lệ = ngoại_lệ
        self.match = match
        self.value: BaseException | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            tên = getattr(self.ngoại_lệ, "__name__", str(self.ngoại_lệ))
            raise AssertionError(f"DID NOT RAISE {tên}")
        if not issubclass(exc_type, self.ngoại_lệ):
            return False
        self.value = exc
        if self.match is not None and re.search(self.match, str(exc)) is None:
            raise AssertionError(
                f"Ngoại lệ {exc_type.__name__} không khớp mẫu {self.match!r}: {exc}"
            )
        return True


class _Approx:
    """Mô phỏng `pytest.approx` với mặc định `rel=1e-6, abs=1e-12`."""

    def __init__(self, expected: Any, rel: float = 1e-6, abs: float = 1e-12) -> None:
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _ga_so(self, actual: Any, expected: Any) -> bool:
        try:
            return abs(actual - expected) <= max(self.rel * abs(expected), self.abs)
        except TypeError:
            return False

    def __eq__(self, actual: Any) -> bool:
        expected = self.expected
        if isinstance(expected, (list, tuple)):
            if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
                return False
            return all(self._ga_so(a, e) for a, e in zip(actual, expected))
        return self._ga_so(actual, expected)

    def __ne__(self, actual: Any) -> bool:
        return not self.__eq__(actual)

    def __repr__(self) -> str:
        return f"approx({self.expected!r}, rel={self.rel!r}, abs={self.abs!r})"


class _MarkGenerator:
    """Mô phỏng `pytest.mark` với các mark: skipif, parametrize và mark tự do."""

    def __getattr__(self, name: str) -> Callable[..., Any]:
        def _make(*args: Any, **kwargs: Any) -> Any:
            return _CompatMark(name=name, args=args, kwargs=kwargs)

        return _make


class _FixtureRegistry:
    """Đăng ký fixture được khai báo trong module test (module-level dict)."""

    def __init__(self) -> None:
        self.fixtures: dict[str, tuple[Callable, str, bool]] = {}

    def register(self, fn: Callable, *, scope: str = "function", autouse: bool = False, name: str | None = None) -> Callable:
        fname = name or fn.__name__
        self.fixtures[fname] = (fn, scope, autouse)
        return fn


_FIXTURE_REGISTRY = _FixtureRegistry()


def _tạo_module_pytest_giả_lập() -> types.ModuleType:
    """Tạo module `pytest` giả lập tối thiểu nhưng đủ dùng cho toàn bộ test Kyn."""
    module = types.ModuleType("pytest")
    module.__version__ = "0.0.0-kyn-stdlib"
    module.__doc__ = "Module pytest giả lập chỉ dùng thư viện chuẩn của Kyn."

    mark = _MarkGenerator()
    module.mark = mark

    def skipif(condition: Any, *, reason: str = "skipped by condition") -> Any:
        return _CompatMark(name="skipif", args=(condition,), kwargs={"reason": reason})

    module.skipif = skipif
    module.raises = lambda ngoại_lệ, match=None: _RaisesContext(ngoại_lệ, match)

    def fail(msg: str = "") -> None:
        raise AssertionError(msg)

    def skip(reason: str = "", allow_module_level: bool = False) -> None:
        raise _Skipped(reason)

    def fixture(*args: Any, **kwargs: Any) -> Any:
        # Hỗ trợ @pytest.fixture, @pytest.fixture(), @pytest.fixture(scope=..., autouse=...).
        scope = kwargs.get("scope", "function")
        autouse = bool(kwargs.get("autouse", False))
        name = kwargs.get("name")
        if len(args) == 1 and callable(args[0]):
            try:
                args[0]._kyn_fixture = (scope, autouse, name)
            except AttributeError:
                pass
            _FIXTURE_REGISTRY.fixtures[name or args[0].__name__] = (args[0], scope, autouse)
            return args[0]

        def _decorator(fn: Callable) -> Callable:
            try:
                fn._kyn_fixture = (scope, autouse, name)
            except AttributeError:
                pass
            _FIXTURE_REGISTRY.fixtures[name or fn.__name__] = (fn, scope, autouse)
            return fn

        return _decorator

    module.fail = fail
    module.skip = skip
    module.fixture = fixture
    module.warns = lambda *a, **k: _RaisesContext(Warning, k.get("match"))
    module.approx = lambda value, rel=None, abs=None: _Approx(
        value,
        rel=1e-6 if rel is None else rel,
        abs=1e-12 if abs is None else abs,
    )
    module.param = lambda *values, **kwargs: tuple(values)

    def importorskip(name: str, minversion: Any = None, reason: str | None = None) -> Any:
        try:
            return importlib.import_module(name)
        except ImportError:
            raise _Skipped(reason or f"import of {name} skipped (not available)") from None

    module.importorskip = importorskip
    module.MonkeyPatch = _MonkeyPatch
    module.CaptureFixture = _CaptureFixture
    module.CaptureResult = _CaptureResult
    return module


def _cài_pytest_giả_lập() -> None:
    """Đăng ký module pytest giả lập nếu môi trường chưa có pytest thật."""
    sys.modules.setdefault("pytest", _tạo_module_pytest_giả_lập())


# ─────────────────────────────────────────────────────────────────────────────
# Fixture: capsys
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _CaptureResult:
    out: str
    err: str


class _CaptureFixture:
    """Mô phỏng fixture `capsys` của pytest."""

    def __init__(self) -> None:
        self._out = None
        self._err = None

    def _bắt_đầu(self) -> None:
        import io

        self._out_bi = io.StringIO()
        self._err_bi = io.StringIO()
        self._out_gốc = sys.stdout
        self._err_gốc = sys.stderr
        sys.stdout = self._out_bi
        sys.stderr = self._err_bi

    def _kết_thúc(self) -> None:
        sys.stdout = self._out_gốc
        sys.stderr = self._err_gốc

    @property
    def out(self) -> str:
        return self._out_bi.getvalue() if self._out_bi else ""

    @property
    def err(self) -> str:
        return self._err_bi.getvalue() if self._err_bi else ""

    def readouterr(self) -> _CaptureResult:
        """Trả về (out, err) và xoá bộ đệm, đúng hành vi pytest."""
        import io

        if self._out_bi is None or self._err_bi is None:
            return _CaptureResult("", "")
        kết_quả = _CaptureResult(self._out_bi.getvalue(), self._err_bi.getvalue())
        # Ghi đè bằng bộ đệm mới nhưng vẫn giữ sys.stdout/stderr trỏ đúng.
        self._out_bi = io.StringIO()
        self._err_bi = io.StringIO()
        sys.stdout = self._out_bi
        sys.stderr = self._err_bi
        return kết_quả


# ─────────────────────────────────────────────────────────────────────────────
# Fixture: monkeypatch
# ─────────────────────────────────────────────────────────────────────────────

_KHÔNG_CÓ = object()


class _MonkeyPatch:
    """Mô phỏng fixture `monkeypatch` của pytest với khôi phục trong `undo()`."""

    def __init__(self) -> None:
        self._undo_stack: list[Callable[[], None]] = []
        self._đã_undo = False

    # ── Tiện ích phân giải chuỗi "module.thuộc_tính" ─────────────────────
    @staticmethod
    def _phân_giải_chuỗi(dotted: str) -> tuple[Any, str]:
        """
        Phân giải `"a.b.c"` thành `(đối_tượng_chứa, "c")`.

        Ưu tiên import module dài nhất có thể; nếu không, dùng getattr trên module gốc.
        """
        parts = dotted.split(".")
        if len(parts) < 2:
            raise ValueError(
                f"Cần đường dẫn dạng 'module.thuộc_tính', nhận được {dotted!r}."
            )
        # Thử import tiền tố dài nhất.
        for i in range(len(parts) - 1, 0, -1):
            module_name = ".".join(parts[:i])
            try:
                obj: Any = importlib.import_module(module_name)
            except Exception:
                continue
            for attr in parts[i:-1]:
                obj = getattr(obj, attr)
            return obj, parts[-1]
        # Fallback: import module đầu tiên rồi getattr dần.
        obj = importlib.import_module(parts[0])
        for attr in parts[1:-1]:
            obj = getattr(obj, attr)
        return obj, parts[-1]

    def _ghi_nhớ_thuộc_tính(self, obj: Any, name: str, raising: bool = True) -> Any:
        cũ = getattr(obj, name, _KHÔNG_CÓ)
        if cũ is _KHÔNG_CÓ and raising:
            raise AttributeError(f"{obj!r} không có thuộc tính {name!r}")
        if cũ is _KHÔNG_CÓ:
            self._undo_stack.append(lambda: delattr(obj, name))
        else:
            self._undo_stack.append(lambda: setattr(obj, name, cũ))
        return cũ

    # ── API ──────────────────────────────────────────────────────────────
    def chdir(self, path: Any) -> None:
        cũ = os.getcwd()
        os.chdir(path)
        self._undo_stack.append(lambda: os.chdir(cũ))

    def setattr(self, target: Any, name: Any = _KHÔNG_CÓ, value: Any = _KHÔNG_CÓ, raising: bool = True) -> None:
        # Dạng monkeypatch.setattr("module.attr", value)
        if isinstance(target, str) and value is _KHÔNG_CÓ:
            obj, attr = self._phân_giải_chuỗi(target)
            self._ghi_nhớ_thuộc_tính(obj, attr, raising=raising)
            setattr(obj, attr, name)
            return
        if name is _KHÔNG_CÓ:
            raise TypeError("monkeypatch.setattr cần (đối_tượng, tên, giá_trị) hoặc ('chuỗi.attr', giá_trị).")
        self._ghi_nhớ_thuộc_tính(target, name, raising=raising)
        setattr(target, name, value)

    def delattr(self, target: Any, name: str | None = None, raising: bool = True) -> None:
        if isinstance(target, str) and name is None:
            obj, attr = self._phân_giải_chuỗi(target)
        else:
            obj, attr = target, str(name)
        cũ = getattr(obj, attr, _KHÔNG_CÓ)
        if cũ is _KHÔNG_CÓ:
            if raising:
                raise AttributeError(f"{obj!r} không có thuộc tính {attr!r}")
            return
        delattr(obj, attr)
        self._undo_stack.append(lambda: setattr(obj, attr, cũ))

    def setitem(self, mapping: Any, key: Any, value: Any) -> None:
        try:
            cũ = mapping[key]
        except (KeyError, IndexError):
            self._undo_stack.append(lambda: mapping.pop(key, None) if hasattr(mapping, "pop") else mapping.__delitem__(key))
        else:
            self._undo_stack.append(lambda: mapping.__setitem__(key, cũ))
        mapping[key] = value

    def setenv(self, name: str, value: Any, prepend: str | None = None) -> None:
        cũ = os.environ.get(name, _KHÔNG_CÓ)
        if cũ is _KHÔNG_CÓ:
            self._undo_stack.append(lambda: os.environ.pop(name, None))
        else:
            self._undo_stack.append(lambda: os.environ.__setitem__(name, cũ))
        giá_trị = str(value)
        if prepend and name in os.environ and os.environ[name]:
            giá_trị = f"{giá_trị}{prepend}{os.environ[name]}"
        os.environ[name] = giá_trị

    def delenv(self, name: str, raising: bool = True) -> None:
        cũ = os.environ.get(name, _KHÔNG_CÓ)
        if cũ is _KHÔNG_CÓ:
            if raising:
                raise KeyError(name)
            return
        self._undo_stack.append(lambda: os.environ.__setitem__(name, cũ))
        os.environ.pop(name, None)

    def syspath_prepend(self, path: Any) -> None:
        p = str(path)
        sys.path.insert(0, p)
        self._undo_stack.append(lambda: sys.path.remove(p) if p in sys.path else None)

    def undo(self) -> None:
        if self._đã_undo:
            return
        self._đã_undo = True
        while self._undo_stack:
            fn = self._undo_stack.pop()
            try:
                fn()
            except Exception:
                pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.undo()


# ─────────────────────────────────────────────────────────────────────────────
# Tương thích skipif
# ─────────────────────────────────────────────────────────────────────────────

if os.environ.get("KYN_FORCE_STDLIB_PYTEST") == "1":  # phục vụ kiểm thử chính runner
    _cài_pytest_giả_lập()
    _pytest_module = sys.modules["pytest"]
else:
    try:  # Ưu tiên pytest thật nếu môi trường đã cài đặt pytest
        import pytest as _pytest_module  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover - môi trường chỉ có thư viện chuẩn
        _cài_pytest_giả_lập()
        _pytest_module = sys.modules["pytest"]  # type: ignore[assignment]

_PYTEST_MARK_SKIPIF = (
    _pytest_module.mark.skipif
    if _pytest_module is not None and hasattr(_pytest_module, "mark")
    else None
)

# Mọi lớp ngoại lệ skip được coi là nó (giả lập `_Skipped` + pytest thật `Skipped`)
_skip_extra = getattr(getattr(_pytest_module, "skip", None), "Exception", None)
_SKIP_EXCEPTIONS: tuple[type[BaseException], ...] = (_Skipped,) + (
    (_skip_extra,) if _skip_extra is not None else ()
)


def skipif(condition: bool, *, reason: str = "skipped by condition") -> Callable:
    """Decorator tương thích `@pytest.mark.skipif(condition, reason=...)`."""

    if _PYTEST_MARK_SKIPIF is not None:
        # Khi có pytest thật (hoặc giả lập), trả về Mark để bộ thu thập test chấp nhận.
        return _PYTEST_MARK_SKIPIF(condition, reason=reason)

    def _decorator(fn: Callable) -> Callable:
        existing = getattr(fn, "pytestmark", [])
        if not isinstance(existing, list):
            existing = [existing]
        existing.append(_CompatMark(name="skipif", args=(condition,), kwargs={"reason": reason}))
        fn.pytestmark = existing
        return fn

    return _decorator


def _mark_parts(mark: Any) -> tuple[str, tuple[Any, ...], dict[str, Any]]:
    """Chuẩn hóa một mark (của pytest thật hoặc giả lập) về (name, args, kwargs)."""
    inner = getattr(mark, "mark", mark)  # pytest thật: MarkDecorator.mark là Mark
    name = getattr(inner, "name", "")
    args = getattr(inner, "args", ())
    kwargs = getattr(inner, "kwargs", {})
    return str(name), tuple(args) if isinstance(args, tuple) else tuple(args or ()), dict(kwargs or {})


def _normalize_marks(raw: Any) -> list[Any]:
    if raw is None:
        return []
    return raw if isinstance(raw, list) else [raw]


def _evaluate_skipif(fn: Callable, mod_marks: list[Any] | None = None) -> tuple[bool, str]:
    """Kiểm tra mark skipif (trên hàm và cả module-level `pytestmark`)."""
    marks = _normalize_marks(mod_marks) + _normalize_marks(getattr(fn, "pytestmark", []))
    for mark in marks:
        name, args, kwargs = _mark_parts(mark)
        if name == "skipif" and args and bool(args[0]):
            return True, str(kwargs.get("reason", "skipped by condition"))
    return False, ""


def _expand_cases(fn: Callable, mod_marks: list[Any] | None = None) -> list[dict[str, Any]]:
    """Tích Descartes của mọi decorator `parametrize` (cả module-level)."""
    marks = [m for m in (_normalize_marks(mod_marks) + _normalize_marks(getattr(fn, "pytestmark", []))) if _mark_parts(m)[0] == "parametrize"]
    cases: list[dict[str, Any]] = [{}]
    for mark in marks:
        _, args, _ = _mark_parts(mark)
        if len(args) < 2:
            continue
        raw_names = args[0]
        names = (
            [n.strip() for n in str(raw_names).split(",")]
            if isinstance(raw_names, str)
            else [str(n).strip() for n in raw_names]
        )
        new_cases: list[dict[str, Any]] = []
        for base in cases:
            for value in args[1]:
                row = dict(base)
                if len(names) == 1:
                    row[names[0]] = value
                else:
                    values = value if isinstance(value, (tuple, list)) else (value,)
                    for n, x in zip(names, values):
                        row[n] = x
                new_cases.append(row)
        cases = new_cases
    return cases


# ─────────────────────────────────────────────────────────────────────────────
# Fixture tùy chỉnh (scope/autouse/yield) cho runner
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _FixtureEntry:
    func: Callable
    scope: str = "function"
    autouse: bool = False


@dataclass
class _ScopeState:
    values: dict[str, Any] = field(default_factory=dict)
    teardowns: list[Callable[[], None]] = field(default_factory=list)


def _collect_fixtures(mod: types.ModuleType) -> dict[str, _FixtureEntry]:
    """Thu thập fixture được khai báo bằng `@pytest.fixture` trong module."""
    entries: dict[str, _FixtureEntry] = {}
    for name, obj in inspect.getmembers(mod):
        if not (inspect.isfunction(obj) or callable(obj)):
            continue
        opt = getattr(obj, "_kyn_fixture", None)
        if opt is not None:
            scope, autouse, fname = opt
            entries[fname or name] = _FixtureEntry(obj, scope, autouse)
            continue
        marker = getattr(obj, "_fixture_function_marker", None)  # pytest >= 7/9
        if marker is not None:
            func = getattr(obj, "_fixture_function", obj)  # gọi hàm gốc (bỏ guard trực-call)
            fname = marker.name or name
            entries[fname] = _FixtureEntry(func, marker.scope or "function", bool(marker.autouse))
            continue
        real_opt = getattr(obj, "_pytestfixturefunction", None)  # pytest cũ
        if real_opt is not None:
            try:
                scope = real_opt.scope or "function"
                autouse = bool(real_opt.autouse)
                fname = real_opt.name or name
            except AttributeError:
                continue
            entries[fname] = _FixtureEntry(inspect.unwrap(obj), scope, autouse)
    return entries


class _FixtureManager:
    """Quản lý fixture theo scope trong một lượt chạy (session/module/function)."""

    def __init__(self, fixtures: dict[str, _FixtureEntry]) -> None:
        self.fixtures = fixtures
        self.session = _ScopeState()
        self.module = _ScopeState()
        self._function = _ScopeState()

    def _state_for(self, scope: str) -> _ScopeState:
        if scope == "session":
            return self.session
        if scope == "module":
            return self.module
        return self._function

    def _resolve(self, name: str, builtins: dict[str, Any], seen: tuple[str, ...] = ()) -> Any:
        """Thiết lập (và cache theo scope) fixture `name`, đệ quy theo fixture khác."""
        entry = self.fixtures.get(name)
        if entry is None:
            if name in builtins:
                return builtins[name]
            raise AssertionError(f"Fixture không được tìm thấy: '{name}'")
        if name in seen:
            raise AssertionError(f"Vòng lặp phụ thuộc fixture: {' -> '.join((*seen, name))}")
        state = self._state_for(entry.scope)
        fkey = id(entry.func)  # khóa theo danh tính hàm (session dùng chung giữa module)
        if fkey in state.values:
            return state.values[fkey]
        deps: dict[str, Any] = {}
        for param in inspect.signature(entry.func).parameters:
            if param in builtins:
                deps[param] = builtins[param]
            elif param in self.fixtures:
                deps[param] = self._resolve(param, builtins, (*seen, name))
            else:
                raise AssertionError(f"Fixture '{param}' (của '{name}') không được tìm thấy")
        if inspect.isgeneratorfunction(entry.func):
            gen = entry.func(**deps)
            try:
                value = next(gen)
            except StopIteration:
                raise AssertionError(f"Fixture '{name}' không yield giá trị") from None

            def teardown(g: Generator = gen) -> None:
                try:
                    next(g)
                except StopIteration:
                    return
                raise AssertionError(f"Fixture '{name}' yield nhiều hơn một lần")

            state.teardowns.append(teardown)
        else:
            value = entry.func(**deps)
        state.values[fkey] = value
        return value

    def setup_for_test(self, params: list[str], builtins: dict[str, Any]) -> dict[str, Any]:
        """Thiết lập autouse fixtures rồi các fixture yêu cầu; trả mapping tên→giá trị."""
        self._function = _ScopeState()
        builtins = dict(builtins)
        for name, entry in self.fixtures.items():
            if entry.autouse and name not in builtins:
                builtins[name] = self._resolve(name, builtins)
        values: dict[str, Any] = {}
        for name in params:
            if name in builtins:
                values[name] = builtins[name]
            elif name in self.fixtures:
                values[name] = self._resolve(name, builtins)
            else:
                raise AssertionError(f"Parametrized không đủ & fixture không có: '{name}'")
        return values

    def teardown_function(self) -> None:
        for teardown in reversed(self._function.teardowns):
            teardown()
        self._function = _ScopeState()

    def teardown_module(self) -> None:
        for teardown in reversed(self.module.teardowns):
            teardown()
        self.module = _ScopeState()

    def teardown_session(self) -> None:
        for teardown in reversed(self.session.teardowns):
            teardown()
        self.session = _ScopeState()


def _resolve_test_files(paths: Sequence[str] | None = None) -> list[pathlib.Path]:
    """Xác định danh sách tệp kiểm thử từ tham số dòng lệnh hoặc toàn bộ thư mục tests."""
    if paths:
        kết_quả: list[pathlib.Path] = []
        for raw in paths:
            p = pathlib.Path(raw)
            if p.is_file():
                kết_quả.append(p)
            elif p.is_dir():
                kết_quả.extend(sorted(p.glob("test_*.py")))
        return kết_quả
    return sorted(TESTS_DIR.glob("test_*.py"))


def run_all_tests(paths: Sequence[str] | None = None) -> int:
    """Chạy các tệp kiểm thử được chỉ định hoặc toàn bộ `tests/test_*.py`."""
    os.environ.setdefault("KYN_HEADLESS", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    test_files = _resolve_test_files(paths)

    collected = 0
    passed = 0
    failed = 0
    skipped = 0
    errors = 0
    session_state = _ScopeState()

    print("=" * 78)
    print("  CHẠY BỘ KIỂM THỬ TỰ ĐỘNG Kyn (PYTEST-COMPATIBLE STDLIB RUNNER)")
    print(f"  Interpreter: Python {sys.version.split()[0]} ({sys.executable})")
    print(f"  pytest module: {getattr(_pytest_module, '__version__', 'unknown')}")
    print("=" * 78)

    for tf in test_files:
        spec = importlib.util.spec_from_file_location(tf.stem, tf)
        if spec is None or spec.loader is None:
            errors += 1
            print(f"[ERROR] Không thể nạp module kiểm thử: {tf.name}")
            continue
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except _SKIP_EXCEPTIONS as skip_exc:
            skipped += 1
            print(f"\n[{tf.name}] [SKIP MODULE] {skip_exc}")
            continue
        except Exception as exc:
            errors += 1
            print(f"[ERROR] Lỗi khi nạp {tf.name}: {exc}")
            traceback.print_exc()
            continue

        test_funcs = [
            (name, obj)
            for name, obj in inspect.getmembers(mod, inspect.isfunction)
            if name.startswith("test_")
        ]
        print(f"\n[{tf.name}] (collected: {len(test_funcs)})")
        mod_marks = _normalize_marks(getattr(mod, "pytestmark", []))
        fixtures = _collect_fixtures(mod)
        fixture_manager = _FixtureManager(fixtures)
        fixture_manager.session = session_state

        for name, fn in test_funcs:
            collected += 1
            should_skip, skip_reason = _evaluate_skipif(fn, mod_marks)
            if should_skip:
                skipped += 1
                print(f"  [SKIP] {name} ({skip_reason})")
                continue

            sig = inspect.signature(fn)
            cases = _expand_cases(fn, mod_marks)
            for case_idx, case in enumerate(cases):
                case_id = f"{name}[{case_idx}]" if len(cases) > 1 else name
                with tempfile.TemporaryDirectory(prefix="kyn_test_") as tmp_dir:
                    tmp_path = pathlib.Path(tmp_dir)
                    capsys = _CaptureFixture()
                    monkeypatch = _MonkeyPatch()
                    capsys._bắt_đầu()
                    os.environ["PYTEST_CURRENT_TEST"] = f"{tf.name}::{case_id}"
                    trạng_thái = "PASS"
                    thông_điệp_lỗi = ""
                    vết_lỗi = ""
                    try:
                        builtins = {"tmp_path": tmp_path, "tmpdir": tmp_path, "capsys": capsys, "capfd": capsys, "monkeypatch": monkeypatch}
                        params = [p for p in sig.parameters if p not in case]
                        kwargs = dict(case)
                        kwargs.update(fixture_manager.setup_for_test(params, builtins))
                        fn(**kwargs)
                    except _SKIP_EXCEPTIONS as skip_exc:
                        trạng_thái = "SKIP"
                        thông_điệp_lỗi = str(skip_exc)
                    except Exception as exc:
                        trạng_thái = "FAIL"
                        thông_điệp_lỗi = str(exc)
                        vết_lỗi = traceback.format_exc()
                    finally:
                        fixture_manager.teardown_function()
                        monkeypatch.undo()
                        capsys._kết_thúc()
                        os.environ.pop("PYTEST_CURRENT_TEST", None)

                # In kết quả SAU khi đã khôi phục stdout/stderr để không bị capsys nuốt mất.
                if trạng_thái == "PASS":
                    passed += 1
                    print(f"  [PASS] {case_id}")
                elif trạng_thái == "SKIP":
                    skipped += 1
                    print(f"  [SKIP] {case_id} ({thông_điệp_lỗi})")
                else:
                    failed += 1
                    print(f"  [FAIL] {case_id}: {thông_điệp_lỗi}")
                    if vết_lỗi:
                        print(vết_lỗi)
        fixture_manager.teardown_module()

    for teardown in reversed(session_state.teardowns):
        teardown()

    print()
    print("=" * 78)
    print(
        f"  TỔNG KẾT: collected={collected} | passed={passed} | failed={failed} | "
        f"skipped={skipped} | errors={errors}"
    )
    print("=" * 78)
    return 0 if (failed == 0 and errors == 0) else 1


if __name__ == "__main__":
    sys.exit(run_all_tests(sys.argv[1:]))
