"""
Động cơ Thời gian chạy Siêu cấp Kyn v1.0.0 (`kyn/super_runtime.py`).

Cung cấp các tính năng vượt trội Python chuẩn (chỉ dùng stdlib, tương thích Python 3.10–3.15):
1. Toán tử an toàn null (`?.`, `?[...]`, `?.(...)`, `??`) có short-circuit đầy đủ.
2. Tính năng lấy cảm hứng & tương thích chặt chẽ các PEP Python 3.15 (10/2026):
   - `frozendict` / `TừĐiểnBấtBiến` (PEP 814): lưu trữ bất biến thực sự qua `MappingProxyType`.
   - `sentinel` / `LínhCanh` (PEP 661): mỗi lần gọi tạo đối tượng duy nhất, mặc định truthy.
   - `lazy import` / `lazy from` (PEP 810): proxy nạp lười an toàn đa luồng (`RLock`).
3. Go-style `defer` / `trì_hoãn`: đánh giá đối số ngay lúc đăng ký + thực thi LIFO không bỏ sót khi có lỗi.
4. Xử lý lỗi đại số kiểu Rust: `Result` (`Ok`/`Err`), `Option` (`Some`/`Nothing`), `@bắt_kết_quả`.
5. Tối ưu đệ quy đuôi thực thụ (`@tco` / `@tối_ưu_đuôi`).
6. Kiểm tra kiểu lúc chạy (`@ép_kiểu`/`@enforce_types`) & Hợp đồng (`@hợp_đồng`/`@contract`).
7. Trạng thái phản ứng (Reactive Signals): `TínHiệu`, `TínhToán`, `HiệuỨng`, `gộp_cập_nhật`.
8. Luồng dữ liệu lười & song song (`LuồngDữLiệu`/`Stream`).
"""

import functools
import importlib
import inspect
import threading
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import (
    Any,
    Generic,
    Optional,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

try:
    from typing import Self
except ImportError:
    try:
        from typing_extensions import Self
    except ImportError:
        from typing import Any as Self

T = TypeVar("T")
U = TypeVar("U")
E = TypeVar("E")


# =============================================================================
# 1. Toán tử an toàn Null (`?.`, `?[...]`, `?.(...)`, `??`), Const & Defer
# =============================================================================

def _kyn_opt_eval(obj: Any, cont: Callable[[Any], Any]) -> Any:
    """Short-circuit toàn bộ chuỗi optional chaining nếu `obj is None`."""
    if obj is None:
        return None
    return cont(obj)


def _kyn_opt_attr(obj: Any, attr: str) -> Any:
    """Truy cập thuộc tính an toàn (`obj?.attr`): trả về None nếu obj là None hoặc thiếu thuộc tính."""
    if obj is None:
        return None
    return getattr(obj, attr, None)


def _kyn_opt_idx(obj: Any, key: Any) -> Any:
    """Truy cập chỉ mục/khóa an toàn (`obj?[key]`): trả về None nếu obj là None hoặc thiếu khóa/vượt chỉ mục."""
    if obj is None:
        return None
    try:
        return obj[key]
    except (KeyError, IndexError, TypeError):
        return None


def _kyn_nullish(val: Any, fallback_thunk: Callable[[], Any]) -> Any:
    """Toán tử hợp nhất null lười (`a ?? b`): chỉ tính `b` khi `a is None` (giữ nguyên 0, '', False, [])."""
    return val if val is not None else fallback_thunk()


class LỗiHằngSố(TypeError):
    """Ngoại lệ khi cố gán lại hoặc sửa đổi hằng số khai báo bằng `const`/`hằng`."""


ConstError = LỗiHằngSố


def _kyn_const(name: str, value: Any) -> Any:
    """Đánh dấu khởi tạo hằng số `const`/`hằng` (kết hợp kiểm tra tĩnh bởi AST ConstGuard)."""
    return value


def _kyn_bind_defer(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Callable[[], Any]:
    """Đóng gói lời gọi `defer` kiểu Go: đánh giá `fn`, `args`, `kwargs` ngay tại thời điểm đăng ký."""
    return functools.partial(fn, *args, **kwargs)


def _kyn_run_defers(stack: list[Callable[[], Any]]) -> None:
    """
    Thực thi toàn bộ ngăn xếp `defer` theo thứ tự LIFO.
    Bảo đảm mọi tác vụ defer cũ hơn đều ĐƯỢC CHẠY ngay cả khi tác vụ mới hơn ném ngoại lệ.
    """
    first_exc: BaseException | None = None
    while stack:
        fn = stack.pop()
        try:
            fn()
        except BaseException as exc:  # noqa: E002  (defer phai chay ngay ca khi bi interrupt)
            if first_exc is None:
                first_exc = exc
    if first_exc is not None:
        raise first_exc


def _kyn_defer(fn: Callable[[], Any]) -> None:
    """Gọi dự phòng nếu `defer`/`trì_hoãn` được dùng ở cấp module ngoài hàm."""
    fn()


# =============================================================================
# 2. Python 3.15 PEP-Compliant Types: frozendict (PEP 814), sentinel (PEP 661), lazy import (PEP 810)
# =============================================================================

class frozendict(Mapping):
    """
    Từ điển bất biến có thể băm (PEP 814 — Python 3.15).
    Lưu trữ nội bộ bằng `types.MappingProxyType` để không thể sửa kể cả qua `_data`,
    bảo đảm giá trị hash luôn nhất quán tuyệt đối.
    """

    __slots__ = ("_data", "_hash")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raw: dict[Any, Any] = dict(*args, **kwargs)
        object.__setattr__(self, "_data", types.MappingProxyType(raw))
        object.__setattr__(self, "_hash", None)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("frozendict là bất biến, không thể gán thuộc tính.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("frozendict là bất biến, không thể xóa thuộc tính.")

    def __getitem__(self, key: Any) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        return f"frozendict({dict(self._data)!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, frozendict):
            return dict(self._data) == dict(other._data)
        if isinstance(other, Mapping):
            return dict(self._data) == dict(other)
        return NotImplemented

    def __hash__(self) -> int:
        h = self._hash
        if h is None:
            h = hash(frozenset(self._data.items()))
            object.__setattr__(self, "_hash", h)
        return h

    def __or__(self, other: Any) -> "frozendict":
        if isinstance(other, Mapping):
            merged = dict(self._data)
            merged.update(other)
            return frozendict(merged)
        return NotImplemented

    def __ror__(self, other: Any) -> "frozendict":
        if isinstance(other, Mapping):
            merged = dict(other)
            merged.update(self._data)
            return frozendict(merged)
        return NotImplemented

    def copy(self) -> "frozendict":
        return self

    def sao_chép(self) -> "frozendict":
        return self

    def thành_dict(self) -> dict[Any, Any]:
        return dict(self._data)


TừĐiểnBấtBiến = frozendict


class sentinel:
    """
    Đối tượng lính canh tuân thủ đặc tả PEP 661 (Python 3.15):
    - Mỗi lần gọi `sentinel("NAME")` tạo một thể hiện duy nhất (`sentinel("X") is not sentinel("X")`).
    - Giá trị chân lý mặc định là `True` (truthy) theo PEP 661; có thể truyền `bool_value=False` nếu muốn.
    """

    __slots__ = ("_bool_value", "_name", "_repr")

    def __init__(
        self,
        name: str,
        repr_str: str | None = None,
        *,
        bool_value: bool = True,
    ) -> None:
        self._name = str(name)
        self._repr = repr_str if repr_str is not None else f"<{self._name}>"
        self._bool_value = bool(bool_value)

    def __repr__(self) -> str:
        return self._repr

    def __bool__(self) -> bool:
        return self._bool_value


LínhCanh = sentinel


class LazyModuleProxy:
    """
    Proxy nạp module lười lấy cảm hứng từ PEP 810 (an toàn đa luồng với RLock).
    Module chỉ thực sự được `importlib.import_module` khi truy cập thuộc tính đầu tiên.
    """

    def __init__(self, module_name: str) -> None:
        object.__setattr__(self, "_kyn_mod_name", module_name)
        object.__setattr__(self, "_kyn_mod_obj", None)
        object.__setattr__(self, "_kyn_lock", threading.RLock())

    def _load(self) -> types.ModuleType:
        mod = object.__getattribute__(self, "_kyn_mod_obj")
        if mod is None:
            lock = object.__getattribute__(self, "_kyn_lock")
            with lock:
                mod = object.__getattribute__(self, "_kyn_mod_obj")
                if mod is None:
                    mod_name = object.__getattribute__(self, "_kyn_mod_name")
                    mod = importlib.import_module(mod_name)
                    object.__setattr__(self, "_kyn_mod_obj", mod)
        return mod

    @property
    def đã_nạp(self) -> bool:
        return object.__getattribute__(self, "_kyn_mod_obj") is not None

    is_loaded = đã_nạp

    def __getattr__(self, item: str) -> Any:
        return getattr(self._load(), item)

    def __dir__(self) -> list[str]:
        return dir(self._load())

    def __repr__(self) -> str:
        mod_name = object.__getattribute__(self, "_kyn_mod_name")
        loaded = object.__getattribute__(self, "_kyn_mod_obj") is not None
        status = "đã nạp" if loaded else "chưa nạp"
        return f"<LazyModule '{mod_name}' ({status})>"


class LazyAttrProxy:
    """Proxy nạp lười một thuộc tính/hàm/lớp cho cú pháp `lazy from mod import attr`."""

    def __init__(self, module_name: str, attr_name: str) -> None:
        object.__setattr__(self, "_kyn_mod_name", module_name)
        object.__setattr__(self, "_kyn_attr_name", attr_name)
        object.__setattr__(self, "_kyn_target", None)
        object.__setattr__(self, "_kyn_loaded", False)
        object.__setattr__(self, "_kyn_lock", threading.RLock())

    def _resolve(self) -> Any:
        if not object.__getattribute__(self, "_kyn_loaded"):
            lock = object.__getattribute__(self, "_kyn_lock")
            with lock:
                if not object.__getattribute__(self, "_kyn_loaded"):
                    mod_name = object.__getattribute__(self, "_kyn_mod_name")
                    attr_name = object.__getattribute__(self, "_kyn_attr_name")
                    mod = importlib.import_module(mod_name)
                    target = getattr(mod, attr_name)
                    object.__setattr__(self, "_kyn_target", target)
                    object.__setattr__(self, "_kyn_loaded", True)
        return object.__getattribute__(self, "_kyn_target")

    @property
    def đã_nạp(self) -> bool:
        return object.__getattribute__(self, "_kyn_loaded")

    is_loaded = đã_nạp

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._resolve()(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._resolve(), item)

    def __repr__(self) -> str:
        mod_name = object.__getattribute__(self, "_kyn_mod_name")
        attr_name = object.__getattribute__(self, "_kyn_attr_name")
        loaded = object.__getattribute__(self, "_kyn_loaded")
        status = "đã nạp" if loaded else "chưa nạp"
        return f"<LazyAttr '{mod_name}.{attr_name}' ({status})>"


def _kyn_lazy_import(module_name: str) -> LazyModuleProxy:
    """Tạo đối tượng module nạp lười (PEP 810)."""
    return LazyModuleProxy(module_name)


def _kyn_lazy_from(module_name: str, attr_name: str) -> LazyAttrProxy:
    """Tạo đối tượng thuộc tính nạp lười cho `lazy from mod import attr`."""
    return LazyAttrProxy(module_name, attr_name)


# =============================================================================
# 3. Xử lý lỗi đại số kiểu Rust: Result (Ok/Err) & Option (Some/Nothing)
# =============================================================================

class Result(Generic[T, E]):
    """Kiểu kết quả đại số kiểu Rust (`Ok` / `Err`), hỗ trợ `match/case` và xâu chuỗi hàm."""

    def is_ok(self) -> bool:
        return isinstance(self, Ok)

    def is_err(self) -> bool:
        return isinstance(self, Err)

    thành_công = is_ok
    thất_bại = is_err


class Ok(Result[T, Any]):
    """Biến thể thành công của `Result`."""

    __match_args__ = ("value",)
    __slots__ = ("value",)

    def __init__(self, value: T) -> None:
        self.value = value

    def unwrap(self) -> T:
        return self.value

    def unwrap_or(self, default: Any) -> T:
        return self.value

    def unwrap_or_else(self, fn: Callable[[Any], Any]) -> T:
        return self.value

    def expect(self, msg: str) -> T:
        return self.value

    def map(self, fn: Callable[[T], U]) -> "Result[U, Any]":
        return Ok(fn(self.value))

    def map_err(self, fn: Callable[[Any], Any]) -> "Ok[T]":
        return self

    def and_then(self, fn: Callable[[T], Result[U, Any]]) -> Result[U, Any]:
        res = fn(self.value)
        if not isinstance(res, Result):
            raise TypeError("and_then() yêu cầu hàm trả về đối tượng Result (Ok hoặc Err).")
        return res

    def or_else(self, fn: Callable[[Any], Result[Any, Any]]) -> "Ok[T]":
        return self

    def match(self, ok: Callable[[T], U], err: Callable[[Any], U]) -> U:
        return ok(self.value)

    mở = unwrap
    mở_hoặc = unwrap_or
    ánh_xạ = map
    rồi = and_then
    khớp = match

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Ok) and self.value == other.value

    def __repr__(self) -> str:
        return f"Ok({self.value!r})"


class Err(Result[Any, E]):
    """Biến thể thất bại của `Result`."""

    __match_args__ = ("error",)
    __slots__ = ("error",)

    def __init__(self, error: E) -> None:
        self.error = error

    def unwrap(self) -> Any:
        if isinstance(self.error, BaseException):
            raise self.error
        raise RuntimeError(f"Gọi unwrap() trên Err({self.error!r})")

    def unwrap_or(self, default: U) -> U:
        return default

    def unwrap_or_else(self, fn: Callable[[E], U]) -> U:
        return fn(self.error)

    def expect(self, msg: str) -> Any:
        raise RuntimeError(f"{msg}: {self.error!r}")

    def map(self, fn: Callable[[Any], Any]) -> "Err[E]":
        return self

    def map_err(self, fn: Callable[[E], U]) -> "Err[U]":
        return Err(fn(self.error))

    def and_then(self, fn: Callable[[Any], Any]) -> "Err[E]":
        return self

    def or_else(self, fn: Callable[[E], Result[Any, Any]]) -> Result[Any, Any]:
        res = fn(self.error)
        if not isinstance(res, Result):
            raise TypeError("or_else() yêu cầu hàm trả về đối tượng Result (Ok hoặc Err).")
        return res

    def match(self, ok: Callable[[Any], U], err: Callable[[E], U]) -> U:
        return err(self.error)

    mở = unwrap
    mở_hoặc = unwrap_or
    ánh_xạ = map
    rồi = and_then
    khớp = match

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Err) and self.error == other.error

    def __repr__(self) -> str:
        return f"Err({self.error!r})"


ThànhCông = Ok
ThấtBại = Err
KếtQuả = Result


def catch_result(fn: Callable[..., T]) -> Callable[..., Result[T, Exception]]:
    """Decorator tự động bắt ngoại lệ và trả về `Ok(giá_trị)` hoặc `Err(ngoại_lệ)`."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Result[T, Exception]:
        try:
            return Ok(fn(*args, **kwargs))
        except Exception as exc:
            return Err(exc)

    return wrapper


bắt_kết_quả = catch_result


class Option(Generic[T]):
    """Kiểu tùy chọn kiểu Rust (`Some` / `Nothing`), loại bỏ lỗi `NoneType` ngoài ý muốn."""

    def is_some(self) -> bool:
        return isinstance(self, Some)

    def is_none(self) -> bool:
        return isinstance(self, _NothingType)

    có_giá_trị = is_some
    rỗng = is_none


class Some(Option[T]):
    """Biến thể có giá trị của `Option`."""

    __match_args__ = ("value",)
    __slots__ = ("value",)

    def __init__(self, value: T) -> None:
        self.value = value

    def unwrap(self) -> T:
        return self.value

    def unwrap_or(self, default: Any) -> T:
        return self.value

    def unwrap_or_else(self, fn: Callable[[], Any]) -> T:
        return self.value

    def map(self, fn: Callable[[T], U]) -> Option[U]:
        return Some(fn(self.value))

    def filter(self, pred: Callable[[T], bool]) -> Option[T]:
        return self if pred(self.value) else Nothing

    def and_then(self, fn: Callable[[T], Option[U]]) -> Option[U]:
        res = fn(self.value)
        if not isinstance(res, Option):
            raise TypeError("and_then() yêu cầu hàm trả về Option (Some hoặc Nothing).")
        return res

    def match(self, some: Callable[[T], U], none: Callable[[], U]) -> U:
        return some(self.value)

    mở = unwrap
    mở_hoặc = unwrap_or
    ánh_xạ = map
    lọc = filter
    rồi = and_then
    khớp = match

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Some) and self.value == other.value

    def __repr__(self) -> str:
        return f"Some({self.value!r})"


class _NothingType(Option[Any]):
    """Biến thể rỗng đơn nhất (`Nothing` / `Rỗng`) của `Option`."""

    _instance: Optional["_NothingType"] = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def unwrap(self) -> Any:
        raise ValueError("Gọi unwrap() trên Nothing (Rỗng).")

    def unwrap_or(self, default: U) -> U:
        return default

    def unwrap_or_else(self, fn: Callable[[], U]) -> U:
        return fn()

    def map(self, fn: Callable[[Any], Any]) -> "_NothingType":
        return self

    def filter(self, pred: Callable[[Any], bool]) -> "_NothingType":
        return self

    def and_then(self, fn: Callable[[Any], Any]) -> "_NothingType":
        return self

    def match(self, some: Callable[[Any], U], none: Callable[[], U]) -> U:
        return none()

    mở = unwrap
    mở_hoặc = unwrap_or
    ánh_xạ = map
    lọc = filter
    rồi = and_then
    khớp = match

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "Nothing"


Nothing = _NothingType()
CóGiáTrị = Some
Rỗng = Nothing
LựaChọn = Option


# =============================================================================
# 4. Tối ưu hóa đệ quy đuôi thực thụ (True Tail-Call Optimization)
# =============================================================================

class _TailCall:
    """Thunk đại diện cho một lời gọi đuôi chưa thực thi."""

    __slots__ = ("args", "fn", "kwargs")

    def __init__(self, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.fn = fn
        self.args = args
        self.kwargs = kwargs


def _kyn_tail_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> _TailCall:
    """Tạo thunk đệ quy đuôi để vòng lặp trampoline thực thi trong O(1) bộ nhớ stack."""
    return _TailCall(fn, args, kwargs)


tail_call = _kyn_tail_call
đệ_quy_đuôi = _kyn_tail_call


def tco(fn: Callable[..., T]) -> Callable[..., T]:
    """
    Decorator tối ưu đệ quy đuôi (Tail-Call Optimization).
    Khi kết hợp với AST TCO Transformer (hoặc gọi `tail_call(...)`), hàm đệ quy
    chạy sâu hàng trăm nghìn tầng trong O(1) stack, không bao giờ dính RecursionError.
    """

    @functools.wraps(fn)
    def trampoline(*args: Any, **kwargs: Any) -> T:
        result: Any = fn(*args, **kwargs)
        while isinstance(result, _TailCall):
            target = result.fn
            raw_fn = getattr(target, "__wrapped__", target)
            result = raw_fn(*result.args, **result.kwargs)
        return result

    return trampoline


tối_ưu_đuôi = tco


# =============================================================================
# 5. Kiểm tra kiểu thời gian chạy (@ép_kiểu / @enforce_types) & Hợp đồng (@hợp_đồng)
# =============================================================================

class LỗiHợpĐồng(AssertionError):
    """Ngoại lệ khi vi phạm tiền điều kiện hoặc hậu điều kiện của `@hợp_đồng`/`@contract`."""


ContractError = LỗiHợpĐồng


def _match_runtime_type(value: Any, expected: Any) -> bool:
    """Kiểm tra đệ quy `value` có thỏa mãn chú thích kiểu `expected`."""
    if expected is Any or expected is inspect.Parameter.empty:
        return True
    if expected is None or expected is type(None):
        return value is None

    origin = get_origin(expected)
    args = get_args(expected)

    if origin is Union or isinstance(expected, types.UnionType):
        return any(_match_runtime_type(value, a) for a in args)

    if origin is list:
        if not isinstance(value, list):
            return False
        if args:
            return all(_match_runtime_type(item, args[0]) for item in value)
        return True

    if origin is set or origin is frozenset:
        if not isinstance(value, origin):
            return False
        if args:
            return all(_match_runtime_type(item, args[0]) for item in value)
        return True

    if origin is tuple:
        if not isinstance(value, tuple):
            return False
        if not args:
            return True
        if len(args) == 2 and args[1] is Ellipsis:
            return all(_match_runtime_type(item, args[0]) for item in value)
        if len(value) != len(args):
            return False
        return all(_match_runtime_type(v, t) for v, t in zip(value, args))

    if origin is dict:
        if not isinstance(value, dict):
            return False
        if len(args) == 2:
            return all(
                _match_runtime_type(k, args[0]) and _match_runtime_type(v, args[1])
                for k, v in value.items()
            )
        return True

    if origin is not None and isinstance(origin, type):
        return isinstance(value, origin)

    if isinstance(expected, type):
        if expected is int and isinstance(value, bool):
            return False
        if expected is float and isinstance(value, int) and not isinstance(value, bool):
            return True
        return isinstance(value, expected)

    return True


def enforce_types(fn: Callable[..., T]) -> Callable[..., T]:
    """Decorator ép kiểm tra kiểu thời gian chạy dựa trên type annotations cho cả tham số và giá trị trả về."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = getattr(fn, "__annotations__", {}) or {}

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        for param_name, val in bound.arguments.items():
            if param_name in hints:
                exp = hints[param_name]
                if not _match_runtime_type(val, exp):
                    raise TypeError(
                        f"Hàm `{fn.__name__}`: tham số `{param_name}` yêu cầu kiểu `{exp}`, "
                        f"nhưng nhận `{type(val).__name__}` ({val!r})."
                    )
        result = fn(*args, **kwargs)
        if "return" in hints:
            ret_exp = hints["return"]
            if not _match_runtime_type(result, ret_exp):
                raise TypeError(
                    f"Hàm `{fn.__name__}`: giá trị trả về yêu cầu kiểu `{ret_exp}`, "
                    f"nhưng nhận `{type(result).__name__}` ({result!r})."
                )
        return result

    return wrapper


ép_kiểu = enforce_types


def contract(
    pre: Callable[..., bool] | None = None,
    post: Callable[[Any], bool] | None = None,
    *,
    tiền: Callable[..., bool] | None = None,
    hậu: Callable[[Any], bool] | None = None,
    mô_tả: str = "",
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator Design-by-Contract (`@contract` / `@hợp_đồng`)."""
    pre_fn = pre or tiền
    post_fn = post or hậu

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            if pre_fn is not None and not pre_fn(*args, **kwargs):
                detail = f" ({mô_tả})" if mô_tả else ""
                raise LỗiHợpĐồng(
                    f"Vi phạm tiền điều kiện (pre-condition) của `{fn.__name__}`{detail} "
                    f"với args={args!r}, kwargs={kwargs!r}."
                )
            result = fn(*args, **kwargs)
            if post_fn is not None and not post_fn(result):
                detail = f" ({mô_tả})" if mô_tả else ""
                raise LỗiHợpĐồng(
                    f"Vi phạm hậu điều kiện (post-condition) của `{fn.__name__}`{detail} "
                    f"với kết quả={result!r}."
                )
            return result

        return wrapper

    return decorator


hợp_đồng = contract


# =============================================================================
# 6. Reactive Signals (TínHiệu / TínhToán / HiệuỨng / gộp_cập_nhật)
# =============================================================================

_REACT_LOCAL = threading.local()


def _get_observer_stack() -> list[Any]:
    stack = getattr(_REACT_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _REACT_LOCAL.stack = stack
    return stack


def _get_batch_state() -> tuple[int, list[Any]]:
    depth = getattr(_REACT_LOCAL, "batch_depth", 0)
    pending = getattr(_REACT_LOCAL, "batch_pending", None)
    if pending is None:
        pending = []
        _REACT_LOCAL.batch_pending = pending
    return depth, pending


class Signal(Generic[T]):
    """Tín hiệu phản ứng (Reactive Signal) tự động theo dõi phụ thuộc và thông báo thay đổi."""

    def __init__(self, initial: T) -> None:
        self._value: T = initial
        self._subscribers: set[Any] = set()

    def get(self) -> T:
        stack = _get_observer_stack()
        if stack:
            current = stack[-1]
            self._subscribers.add(current)
            current._deps.add(self)
        return self._value

    def set(self, new_value: T) -> None:
        if new_value == self._value and type(new_value) is type(self._value):
            return
        self._value = new_value
        self._notify()

    def update(self, fn: Callable[[T], T]) -> T:
        new_val = fn(self._value)
        self.set(new_val)
        return new_val

    def _notify(self) -> None:
        depth, pending = _get_batch_state()
        subs = list(self._subscribers)
        for sub in subs:
            if depth > 0:
                if sub not in pending:
                    pending.append(sub)
            else:
                sub._invalidate()

    def __call__(self, *args: Any) -> Any:
        if not args:
            return self.get()
        self.set(args[0])
        return self._value

    @property
    def giá_trị(self) -> T:
        return self.get()

    @giá_trị.setter
    def giá_trị(self, val: T) -> None:
        self.set(val)

    value = giá_trị
    lấy = get
    đặt = set
    cập_nhật = update

    def __repr__(self) -> str:
        return f"Signal({self._value!r})"


class Computed(Generic[T]):
    """Giá trị tính toán dẫn xuất (Reactive Computed): tự theo dõi tín hiệu & chỉ tính lại khi bẩn."""

    def __init__(self, fn: Callable[[], T]) -> None:
        self._fn = fn
        self._value: Any = None
        self._dirty: bool = True
        self._deps: set[Any] = set()
        self._subscribers: set[Any] = set()

    def _cleanup_deps(self) -> None:
        for dep in self._deps:
            dep._subscribers.discard(self)
        self._deps.clear()

    def _invalidate(self) -> None:
        if not self._dirty:
            self._dirty = True
            for sub in list(self._subscribers):
                sub._invalidate()

    def get(self) -> T:
        stack = _get_observer_stack()
        if stack:
            current = stack[-1]
            self._subscribers.add(current)
            current._deps.add(self)
        if self._dirty:
            self._cleanup_deps()
            stack.append(self)
            try:
                self._value = self._fn()
                self._dirty = False
            finally:
                stack.pop()
        return self._value

    def __call__(self) -> T:
        return self.get()

    @property
    def giá_trị(self) -> T:
        return self.get()

    value = giá_trị
    lấy = get

    def __repr__(self) -> str:
        return f"Computed({self.get()!r})"


class Effect:
    """Hiệu ứng phản ứng (Reactive Effect): tự chạy lại mỗi khi tín hiệu phụ thuộc thay đổi."""

    def __init__(self, fn: Callable[[], Any]) -> None:
        self._fn = fn
        self._deps: set[Any] = set()
        self._active: bool = True
        self._run()

    def _cleanup_deps(self) -> None:
        for dep in self._deps:
            dep._subscribers.discard(self)
        self._deps.clear()

    def _run(self) -> None:
        if not self._active:
            return
        self._cleanup_deps()
        stack = _get_observer_stack()
        stack.append(self)
        try:
            self._fn()
        finally:
            stack.pop()

    def _invalidate(self) -> None:
        self._run()

    def dispose(self) -> None:
        self._active = False
        self._cleanup_deps()

    hủy = dispose


class _BatchContext:
    """Ngữ cảnh gộp nhiều cập nhật `Signal` thành một đợt thông báo duy nhất."""

    def __enter__(self) -> Self:
        depth, _ = _get_batch_state()
        _REACT_LOCAL.batch_depth = depth + 1
        return self

    def __exit__(self, *_: object) -> None:
        depth, pending = _get_batch_state()
        new_depth = max(0, depth - 1)
        _REACT_LOCAL.batch_depth = new_depth
        if new_depth == 0 and pending:
            to_run = list(pending)
            pending.clear()
            for sub in to_run:
                if isinstance(sub, Computed):
                    sub._invalidate()
            for sub in to_run:
                if isinstance(sub, Effect):
                    sub._invalidate()


def batch(fn: Callable[[], T] | None = None) -> Any:
    """Gộp nhiều thay đổi `Signal` thành 1 đợt cập nhật."""
    if fn is None:
        return _BatchContext()
    with _BatchContext():
        return fn()


TínHiệu = Signal
TínhToán = Computed
HiệuỨng = Effect
gộp_cập_nhật = batch


# =============================================================================
# 7. Luồng dữ liệu lười & song song (Stream / LuồngDữLiệu)
# =============================================================================

class Stream(Generic[T]):
    """Luồng xử lý dữ liệu chuỗi kiểu Rust Iterator / Polars."""

    def __init__(self, source: Iterable[T]) -> None:
        self._iter: Iterable[T] = source

    def __iter__(self) -> Iterator[T]:
        return iter(self._iter)

    def filter(self, pred: Callable[[T], bool]) -> "Stream[T]":
        return Stream(x for x in self._iter if pred(x))

    def map(self, fn: Callable[[T], U]) -> "Stream[U]":
        return Stream(fn(x) for x in self._iter)

    def flat_map(self, fn: Callable[[T], Iterable[U]]) -> "Stream[U]":
        return Stream(sub for x in self._iter for sub in fn(x))

    def take(self, n: int) -> "Stream[T]":
        def _gen() -> Iterator[T]:
            count = 0
            for item in self._iter:
                if count >= n:
                    break
                yield item
                count += 1

        return Stream(_gen())

    def skip(self, n: int) -> "Stream[T]":
        def _gen() -> Iterator[T]:
            for idx, item in enumerate(self._iter):
                if idx >= n:
                    yield item

        return Stream(_gen())

    def distinct(self, key: Callable[[T], Any] | None = None) -> "Stream[T]":
        def _gen() -> Iterator[T]:
            seen: set[Any] = set()
            for item in self._iter:
                k = key(item) if key is not None else item
                if k not in seen:
                    seen.add(k)
                    yield item

        return Stream(_gen())

    def chunk(self, size: int) -> "Stream[list[T]]":
        if size <= 0:
            raise ValueError("Kích thước khối phải > 0.")

        def _gen() -> Iterator[list[T]]:
            buf: list[T] = []
            for item in self._iter:
                buf.append(item)
                if len(buf) == size:
                    yield buf
                    buf = []
            if buf:
                yield buf

        return Stream(_gen())

    def window(self, size: int) -> "Stream[tuple[T, ...]]":
        if size <= 0:
            raise ValueError("Kích thước cửa sổ phải > 0.")

        def _gen() -> Iterator[tuple[T, ...]]:
            buf: list[T] = []
            for item in self._iter:
                buf.append(item)
                if len(buf) > size:
                    buf.pop(0)
                if len(buf) == size:
                    yield tuple(buf)

        return Stream(_gen())

    def sort_by(self, key: Callable[[T], Any] | None = None, reverse: bool = False) -> "Stream[T]":
        return Stream(sorted(self._iter, key=key, reverse=reverse))

    def parallel_map(self, fn: Callable[[T], U], workers: int | None = None) -> "Stream[U]":
        items = list(self._iter)
        if not items:
            return Stream([])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(fn, items))
        return Stream(results)

    def group_by(self, key: Callable[[T], Any]) -> dict[Any, list[T]]:
        groups: dict[Any, list[T]] = {}
        for item in self._iter:
            groups.setdefault(key(item), []).append(item)
        return groups

    def reduce(self, fn: Callable[[Any, T], Any], initial: Any = Nothing) -> Any:
        it = iter(self._iter)
        if initial is Nothing:
            try:
                acc = next(it)
            except StopIteration:
                raise ValueError("Không thể reduce() luồng rỗng khi thiếu giá trị khởi đầu.")
        else:
            acc = initial
        for item in it:
            acc = fn(acc, item)
        return acc

    def collect(self) -> list[T]:
        return list(self._iter)

    def count(self) -> int:
        return sum(1 for _ in self._iter)

    def sum(self) -> Any:
        return sum(self._iter)  # type: ignore[arg-type]

    def first(self, default: Any = None) -> Any:
        for item in self._iter:
            return item
        return default

    lọc = filter
    ánh_xạ = map
    phẳng_ánh_xạ = flat_map
    lấy = take
    bỏ_qua = skip
    duy_nhất = distinct
    chia_khối = chunk
    cửa_sổ = window
    sắp_xếp = sort_by
    song_song = parallel_map
    nhóm_theo = group_by
    gấp = reduce
    thu_thập = collect
    đếm = count
    tổng = sum
    đầu_tiên = first


LuồngDữLiệu = Stream


# =============================================================================
# Bảng export runtime v1.0.0
# =============================================================================

SUPER_RUNTIME_HELPERS: dict[str, Any] = {
    "_kyn_opt_eval": _kyn_opt_eval,
    "_kyn_opt_attr": _kyn_opt_attr,
    "_kyn_opt_idx": _kyn_opt_idx,
    "_kyn_nullish": _kyn_nullish,
    "_kyn_const": _kyn_const,
    "_kyn_defer": _kyn_defer,
    "_kyn_bind_defer": _kyn_bind_defer,
    "_kyn_run_defers": _kyn_run_defers,
    "_kyn_lazy_import": _kyn_lazy_import,
    "_kyn_lazy_from": _kyn_lazy_from,
    "_kyn_tail_call": _kyn_tail_call,
    "frozendict": frozendict,
    "TừĐiểnBấtBiến": TừĐiểnBấtBiến,
    "sentinel": sentinel,
    "LínhCanh": LínhCanh,
    "LazyModuleProxy": LazyModuleProxy,
    "LazyAttrProxy": LazyAttrProxy,
    "Result": Result,
    "KếtQuả": KếtQuả,
    "Ok": Ok,
    "ThànhCông": ThànhCông,
    "Err": Err,
    "ThấtBại": ThấtBại,
    "catch_result": catch_result,
    "bắt_kết_quả": bắt_kết_quả,
    "Option": Option,
    "LựaChọn": LựaChọn,
    "Some": Some,
    "CóGiáTrị": CóGiáTrị,
    "Nothing": Nothing,
    "Rỗng": Rỗng,
    "tco": tco,
    "tối_ưu_đuôi": tối_ưu_đuôi,
    "tail_call": tail_call,
    "đệ_quy_đuôi": đệ_quy_đuôi,
    "enforce_types": enforce_types,
    "ép_kiểu": ép_kiểu,
    "contract": contract,
    "hợp_đồng": hợp_đồng,
    "ContractError": ContractError,
    "LỗiHợpĐồng": LỗiHợpĐồng,
    "ConstError": ConstError,
    "LỗiHằngSố": LỗiHằngSố,
    "Signal": Signal,
    "TínHiệu": TínHiệu,
    "Computed": Computed,
    "TínhToán": TínhToán,
    "Effect": Effect,
    "HiệuỨng": HiệuỨng,
    "batch": batch,
    "gộp_cập_nhật": gộp_cập_nhật,
    "Stream": Stream,
    "LuồngDữLiệu": LuồngDữLiệu,
}
