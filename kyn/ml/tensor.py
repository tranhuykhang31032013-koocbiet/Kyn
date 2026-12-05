"""
Tensor đa chiều với Autograd cho Kyn ML.

Thiết kế
--------
- Lưu trữ phẳng (flat storage) + shape + strides; view (lát cắt, chuyển vị,
  broadcast) không sao chép dữ liệu.
- Autograd reverse-mode thực sự: mỗi phép toán ghi lại hàm lan truyền ngược,
  đồ thị được duyệt topo khi gọi ``backward``.
- Broadcasting theo quy tắc NumPy/PyTorch; gradient được cộng dồn qua các
  nhánh và giảm (reduce) về đúng shape của toán hạng.
- Không có "autograd giả": mọi gradient đều được kiểm chứng bằng sai phân
  hữu hạn trong ``kyn/ml/gradcheck.py`` và bộ kiểm thử.

Giới hạn có chủ đích
--------------------
- Backend CPU Python thuần; ``float32`` được mô phỏng bằng làm tròn IEEE754
  khi lưu, tính toán trung gian vẫn dùng double của Python.
- Chưa hỗ trợ sparse tensor, autograd bậc cao (grad of grad), hay GPU.
"""

from __future__ import annotations

import array as _array
import contextlib
import contextvars
import math
import operator
import struct
import sys as _sys
import types as _types
from typing import Any, Iterable, Iterator, Sequence

from .backend import get_backend

__all__ = [
    "Tensor",
    "DTYPES",
    "ShapeError",
    "tensor",
    "zeros",
    "ones",
    "full",
    "arange",
    "linspace",
    "eye",
    "rand",
    "randn",
    "randint",
    "is_grad_enabled",
    "set_grad_enabled",
    "no_grad",
    "enable_grad",
    "broadcast_shapes",
    "concatenate",
    "stack",
    "cat",
    "where",
    "gather_rows",
    "one_hot",
    "softmax",
    "log_softmax",
    "logsumexp",
]

DTYPES = ("float64", "float32", "int64", "bool")

_GRAD_ENABLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "kyn_ml_grad_enabled", default=True
)


class ShapeError(ValueError):
    """Lỗi shape/ broadcasting với thông báo tiếng Việt có ngữ cảnh."""


def is_grad_enabled() -> bool:
    return _GRAD_ENABLED.get()


def set_grad_enabled(enabled: bool) -> bool:
    previous = _GRAD_ENABLED.get()
    _GRAD_ENABLED.set(bool(enabled))
    return previous


@contextlib.contextmanager
def no_grad() -> Iterator[None]:
    token = _GRAD_ENABLED.set(False)
    try:
        yield
    finally:
        _GRAD_ENABLED.reset(token)


@contextlib.contextmanager
def enable_grad() -> Iterator[None]:
    token = _GRAD_ENABLED.set(True)
    try:
        yield
    finally:
        _GRAD_ENABLED.reset(token)


# ─────────────────────────────────────────────────────────────────────────────
# Tiện ích shape & dtype
# ─────────────────────────────────────────────────────────────────────────────


def _prod(values: Iterable[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _dimension(value: Any, *, allow_infer: bool = False) -> int:
    if isinstance(value, bool):
        raise ShapeError("Kích thước shape phải là số nguyên, không phải bool.")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ShapeError(f"Kích thước shape phải là số nguyên, nhận {value!r}.") from error
    if result < 0 and not (allow_infer and result == -1):
        raise ShapeError(f"Shape không được chứa số âm: {result}.")
    return int(result)


def _normalize_shape(shape: Sequence[int] | int) -> tuple[int, ...]:
    if isinstance(shape, int) and not isinstance(shape, bool):
        return (_dimension(shape),)
    return tuple(_dimension(v) for v in shape)


def _strides_for(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [0] * len(shape)
    stride = 1
    for index in range(len(shape) - 1, -1, -1):
        strides[index] = stride
        stride *= shape[index]
    return tuple(strides)


def broadcast_shapes(*shapes: Sequence[int]) -> tuple[int, ...]:
    """Tính shape kết quả của broadcasting, báo lỗi nếu không tương thích."""
    cleaned = [tuple(int(v) for v in shape) for shape in shapes]
    if not cleaned:
        return ()
    ndim = max(len(shape) for shape in cleaned)
    result: list[int] = []
    for offset in range(ndim - 1, -1, -1):
        size = 1
        for shape in cleaned:
            index = len(shape) - (ndim - offset)
            if index < 0:
                continue
            current = shape[index]
            if current < 0:
                raise ShapeError(f"Shape không hợp lệ: {shape}.")
            if current != 1:
                if size != 1 and current != size:
                    raise ShapeError(
                        "Không thể broadcasting các shape "
                        f"{', '.join(str(tuple(s)) for s in cleaned)} "
                        f"tại chiều {offset} ({size} so với {current})."
                    )
                size = current
        result.append(size)
    return tuple(reversed(result))


def _normalize_axis(axis: int, ndim: int) -> int:
    if ndim == 0:
        raise ShapeError("Tensor 0 chiều không có trục để chọn.")
    value = int(axis)
    if value < 0:
        value += ndim
    if value < 0 or value >= ndim:
        raise ShapeError(f"Trục {axis} nằm ngoài phạm vi cho tensor {ndim} chiều.")
    return value


def _normalize_dtype(dtype: str | None) -> str:
    if dtype is None:
        return "float64"
    key = str(dtype).strip().lower()
    aliases = {
        "float": "float64",
        "double": "float64",
        "f64": "float64",
        "f32": "float32",
        "single": "float32",
        "int": "int64",
        "i64": "int64",
        "long": "int64",
        "boolean": "bool",
    }
    key = aliases.get(key, key)
    if key not in DTYPES:
        raise TypeError(f"dtype '{dtype}' không được hỗ trợ. Các lựa chọn: {', '.join(DTYPES)}.")
    return key


def _to_float32(value: float) -> float:
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _coerce(value: Any, dtype: str) -> float:
    if isinstance(value, Tensor):
        if value.numel != 1:
            raise ValueError("Không thể chuyển Tensor nhiều phần tử thành số vô hướng.")
        value = value.item()
    if isinstance(value, bool):
        number = 1.0 if value else 0.0
    else:
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise TypeError(f"Giá trị {value!r} không phải số.") from error
    if dtype == "int64":
        if math.isnan(number) or math.isinf(number):
            raise ValueError("Không thể lưu NaN/Inf vào tensor int64.")
        return float(int(number))
    if dtype == "bool":
        return 1.0 if number != 0.0 else 0.0
    if dtype == "float32":
        return _to_float32(number)
    return number


def _storage(values: Sequence[float], dtype: str) -> Any:
    """Lưu float32/float64 trong buffer nhị phân thật; dtype khác dùng list."""
    if dtype == "float32":
        return _array.array("f", values)
    if dtype == "float64":
        return _array.array("d", values)
    return list(values)


def _infer_dtype(values: list[Any], requested: str | None) -> str:
    if requested is not None:
        return _normalize_dtype(requested)
    if not values:
        # Tensor rỗng mặc định là số thực; bool chỉ dành cho dữ liệu bool thật.
        return "float64"
    saw_float = False
    saw_bool = True
    for value in values:
        if isinstance(value, bool):
            continue
        saw_bool = False
        if isinstance(value, int):
            continue
        if isinstance(value, float):
            saw_float = True
            continue
        return "float64"
    if saw_bool:
        return "bool"
    return "float64" if saw_float else "int64"


def _infer_shape(value: Any) -> tuple[int, ...]:
    if isinstance(value, Tensor):
        return value.shape
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,)
        shapes = [_infer_shape(item) for item in value]
        first = shapes[0]
        if any(shape != first for shape in shapes[1:]):
            raise ShapeError(
                "Dữ liệu lồng nhau không đều (ragged): các phần tử cùng cấp phải "
                f"có cùng shape, nhận {shapes}."
            )
        return (len(value),) + first
    return ()


def _flatten_values(value: Any, out: list[Any]) -> None:
    if isinstance(value, Tensor):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            _flatten_values(item, out)
    else:
        out.append(value)


def _iter_offsets(
    shape: Sequence[int], strides: Sequence[int], offset: int = 0
) -> Iterator[int]:
    """Sinh offset phẳng theo thứ tự row-major cho một view."""
    if any(size == 0 for size in shape):
        return
    if not shape:
        yield offset
        return
    ndim = len(shape)
    index = [0] * ndim
    current = offset
    while True:
        yield current
        for dim in range(ndim - 1, -1, -1):
            index[dim] += 1
            current += strides[dim]
            if index[dim] < shape[dim]:
                break
            current -= strides[dim] * shape[dim]
            index[dim] = 0
        else:
            return


def _iter_indices(shape: Sequence[int]) -> Iterator[tuple[int, ...]]:
    if any(size == 0 for size in shape):
        return
    if not shape:
        yield ()
        return
    index = [0] * len(shape)
    while True:
        yield tuple(index)
        for dim in range(len(shape) - 1, -1, -1):
            index[dim] += 1
            if index[dim] < shape[dim]:
                break
            index[dim] = 0
        else:
            return


def _broadcast_strides(
    shape: Sequence[int], strides: Sequence[int], out_shape: Sequence[int]
) -> tuple[int, ...]:
    pad = len(out_shape) - len(shape)
    result = []
    for dim, size in enumerate(out_shape):
        source = dim - pad
        if source < 0:
            result.append(0)
        elif shape[source] == 1 and size != 1:
            result.append(0)
        else:
            result.append(strides[source])
    return tuple(result)


def _reduce_flat_to_shape(
    flat: Sequence[float], out_shape: Sequence[int], target_shape: Sequence[int]
) -> list[float]:
    """Cộng dồn gradient đã broadcast về shape gốc của toán hạng."""
    out_shape = tuple(out_shape)
    target_shape = tuple(target_shape)
    if out_shape == target_shape:
        return list(flat)
    pad = len(out_shape) - len(target_shape)
    if pad < 0:
        raise ShapeError("Gradient không thể nhỏ hơn shape đích.")
    aligned = (1,) * pad + target_shape
    target_strides = _strides_for(aligned)
    result = [0.0] * _prod(target_shape)
    for index, value in zip(_iter_indices(out_shape), flat):
        if value == 0.0:
            continue
        target_index = []
        for dim, size in enumerate(aligned):
            target_index.append(0 if size == 1 else index[dim])
        flat_index = sum(i * s for i, s in zip(target_index, target_strides))
        result[flat_index] += value
    return result


class Tensor:
    """Mảng số đa chiều bất biến về shape, hỗ trợ autograd."""

    __slots__ = (
        "_data",
        "_shape",
        "_strides",
        "_offset",
        "dtype",
        "requires_grad",
        "grad",
        "_prev",
        "_backward",
        "_op",
        "_ctx",
        "__weakref__",
    )

    def __init__(
        self,
        data: Sequence[Any] | Any,
        shape: Sequence[int] | None = None,
        dtype: str | None = None,
        requires_grad: bool = False,
        *,
        _flat: list[float] | None = None,
        _strides: Sequence[int] | None = None,
        _offset: int = 0,
        _trusted: bool = False,
        _prev: tuple["Tensor", ...] = (),
        _backward: Any = None,
        _op: str = "",
        _ctx: Any = None,
    ) -> None:
        if _flat is not None and shape is not None:
            self._shape = _normalize_shape(shape)
            self._strides = (
                tuple(_strides) if _strides is not None else _strides_for(self._shape)
            )
            self._offset = int(_offset)
            self.dtype = _normalize_dtype(dtype)
            # View/detach truyền _trusted=True để giữ nguyên storage chia sẻ.
            # Kết quả tính toán mới phải được ép lại dtype (đặc biệt float32/int64/bool).
            self._data = _flat if _trusted else _storage(
                [_coerce(value, self.dtype) for value in _flat], self.dtype
            )
        else:
            values: list[Any] = []
            inferred = _infer_shape(data)
            _flatten_values(data, values)
            if shape is None:
                final_shape = tuple(inferred)
            else:
                final_shape = _normalize_shape(shape)
                if _prod(final_shape) != len(values):
                    raise ShapeError(
                        f"Shape {final_shape} cần {_prod(final_shape)} phần tử "
                        f"nhưng nhận {len(values)}."
                    )
            self.dtype = _infer_dtype(values, dtype)
            self._data = _storage(
                [_coerce(value, self.dtype) for value in values], self.dtype
            )
            self._shape = final_shape
            self._strides = _strides_for(final_shape)
            self._offset = 0
        self.requires_grad = bool(requires_grad) and self.dtype in ("float64", "float32")
        if requires_grad and self.dtype not in ("float64", "float32"):
            raise TypeError("Chỉ tensor số thực mới có thể yêu cầu gradient.")
        if requires_grad and not is_grad_enabled():
            self.requires_grad = False
        self.grad: Tensor | None = None
        self._prev = tuple(_prev)
        self._backward = _backward
        self._op = _op
        self._ctx = _ctx

    # ── Thuộc tính cơ bản ────────────────────────────────────────────────

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def numel(self) -> int:
        return _prod(self._shape)

    @property
    def size(self) -> int:
        return self.numel

    @property
    def strides(self) -> tuple[int, ...]:
        return self._strides

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def is_contiguous(self) -> bool:
        return self._strides == _strides_for(self._shape)

    @property
    def T(self) -> "Tensor":
        if self.ndim < 2:
            return self
        return self.permute(*reversed(range(self.ndim)))

    def numel_of(self, dim: int) -> int:
        return self._shape[_normalize_axis(dim, self.ndim)]

    def __len__(self) -> int:
        if not self._shape:
            raise TypeError("Tensor 0 chiều không có len().")
        return self._shape[0]

    def __iter__(self) -> Iterator["Tensor"]:
        if not self._shape:
            raise TypeError("Tensor 0 chiều không thể lặp.")
        for index in range(self._shape[0]):
            yield self[index]

    def __bool__(self) -> bool:
        if self.numel != 1:
            raise ValueError(
                "Chỉ tensor một phần tử mới dùng được trong ngữ cảnh boolean; "
                f"tensor này có {self.numel} phần tử."
            )
        return self._data[self._offset] != 0.0

    def item(self, *index: int) -> float | int | bool:
        """Trả về giá trị Python của tensor một phần tử.

        Có thể truyền chỉ số, ví dụ ``t.item(0, 1)``, để lấy phần tử cụ thể.
        """
        target = self[index] if index else self
        if target.numel != 1:
            raise ValueError(f"item() cần đúng 1 phần tử, tensor có {target.numel}.")
        value = target._data[target._offset]
        if target.dtype == "int64":
            return int(value)
        if target.dtype == "bool":
            return bool(value)
        return float(value)

    def __float__(self) -> float:
        return float(self.item())

    def tolist(self) -> Any:
        if (
            self.is_contiguous
            and self._offset == 0
            and len(self._data) == self.numel
        ):
            return _nest(self._data, self._shape)
        flat = [
            self._data[offset]
            for offset in _iter_offsets(self._shape, self._strides, self._offset)
        ]
        return _nest(flat, self._shape)

    def numpy(self) -> Any:
        try:
            import numpy as np
        except Exception as error:  # pragma: no cover - phụ thuộc môi trường
            raise ImportError(
                "NumPy không có sẵn. Kyn ML không bắt buộc NumPy cho chức năng cơ bản."
            ) from error
        dtype = {
            "float32": np.float32,
            "float64": np.float64,
            "int64": np.int64,
            "bool": np.bool_,
        }[self.dtype]
        return np.asarray(self.tolist(), dtype=dtype)

    def __array__(self, dtype=None):  # pragma: no cover - phụ thuộc NumPy
        array = self.numpy()
        return array.astype(dtype) if dtype is not None else array

    def __repr__(self) -> str:
        preview = self.tolist()
        text = repr(preview)
        if len(text) > 200:
            text = text[:197] + "..."
        extras = []
        if self.dtype != "float64":
            extras.append(f"dtype={self.dtype}")
        if self.requires_grad:
            extras.append("requires_grad=True")
        suffix = f", {', '.join(extras)}" if extras else ""
        return f"Tensor({text}, shape={self._shape}{suffix})"

    def __format__(self, spec: str) -> str:
        return format(self.item(), spec)

    # ── Tạo tensor từ dữ liệu hiện có ────────────────────────────────────

    def _view(
        self,
        shape: Sequence[int],
        strides: Sequence[int],
        offset: int,
        *,
        op: str = "view",
        backward: Any = None,
        ctx: Any = None,
    ) -> "Tensor":
        requires = self.requires_grad and is_grad_enabled()
        return Tensor(
            [],
            shape=tuple(shape),
            dtype=self.dtype,
            requires_grad=requires,
            _flat=self._data,
            _strides=tuple(strides),
            _offset=offset,
            _trusted=True,
            _prev=(self,) if requires else (),
            _backward=backward if requires else None,
            _op=op,
            _ctx=ctx,
        )

    def _contiguous_data(self) -> list[float]:
        if self.is_contiguous and self._offset == 0 and len(self._data) == self.numel:
            return self._data
        return [self._data[offset] for offset in _iter_offsets(self._shape, self._strides, self._offset)]

    def contiguous(self) -> "Tensor":
        if self.is_contiguous and self._offset == 0 and len(self._data) == self.numel:
            return self
        return _new_contiguous(
            self._contiguous_data(),
            self._shape,
            self.dtype,
            self.requires_grad,
            (self,),
            lambda grad: (grad.reshape(self._shape).contiguous(),),
            "contiguous",
        )

    def clone(self) -> "Tensor":
        return _new_contiguous(
            list(self._contiguous_data()),
            self._shape,
            self.dtype,
            self.requires_grad,
            (self,),
            lambda grad: (grad,),
            "clone",
        )

    def detach(self) -> "Tensor":
        return Tensor(
            [],
            shape=self._shape,
            dtype=self.dtype,
            requires_grad=False,
            _flat=self._data,
            _strides=self._strides,
            _offset=self._offset,
            _trusted=True,
        )

    def requires_grad_(self, requires_grad: bool = True) -> "Tensor":
        if requires_grad and self.dtype not in ("float64", "float32"):
            raise TypeError("Chỉ tensor số thực mới có thể yêu cầu gradient.")
        self.requires_grad = bool(requires_grad)
        return self

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.grad = None if set_to_none else (
            zeros(self._shape, dtype=self.dtype) if self.grad is None else self.grad.zero_()
        )

    def _accumulate(self, value: "Tensor") -> None:
        if not self.requires_grad:
            return
        if value.shape != self._shape:
            value = value.reshape(self._shape)
        if self.grad is None:
            self.grad = value.detach().clone()
        else:
            self.grad._data = [
                x + y for x, y in zip(self.grad._data, value._contiguous_data())
            ]
            self.grad._shape = self._shape
            self.grad._strides = _strides_for(self._shape)
            self.grad._offset = 0

    def backward(self, gradient: "Tensor | Sequence[Any] | None" = None, retain_graph: bool = False) -> None:
        if not self.requires_grad:
            raise RuntimeError(
                "Tensor này không yêu cầu gradient; không thể gọi backward()."
            )
        if gradient is None:
            if self.numel != 1:
                raise RuntimeError(
                    "backward() không có gradient chỉ hợp lệ cho tensor vô hướng; "
                    "hãy truyền gradient cùng shape."
                )
            gradient = ones(self._shape, dtype=self.dtype)
        elif not isinstance(gradient, Tensor):
            gradient = tensor(gradient, dtype=self.dtype)
        if tuple(gradient.shape) != self._shape:
            raise ShapeError(
                f"Gradient có shape {gradient.shape} khác shape đầu ra {self._shape}."
            )
        order: list[Tensor] = []
        visited: set[int] = set()

        def visit(node: Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node._prev:
                visit(parent)
            order.append(node)

        visit(self)
        self.grad = gradient.detach().clone()
        for node in reversed(order):
            if node._backward is None or node.grad is None:
                continue
            grads = node._backward(node.grad)
            if grads is None:
                continue
            if not isinstance(grads, tuple):
                grads = (grads,)
            for parent, value in zip(node._prev, grads):
                if value is not None:
                    parent._accumulate(value)
            if not retain_graph:
                node._backward = None
                node._prev = ()

    # ── Chỉ mục & lát cắt ────────────────────────────────────────────────

    def _normalize_key(self, key: Any) -> tuple:
        if not isinstance(key, tuple):
            key = (key,)
        # Xử lý Ellipsis
        if any(item is Ellipsis for item in key):
            count = sum(1 for item in key if item is not Ellipsis)
            fill = self.ndim - count
            expanded: list[Any] = []
            for item in key:
                if item is Ellipsis:
                    expanded.extend([slice(None)] * max(fill, 0))
                else:
                    expanded.append(item)
            key = tuple(expanded)
        consuming = sum(1 for item in key if item is not None and item is not Ellipsis)
        if consuming > self.ndim:
            raise IndexError(
                f"Tensor {self.ndim} chiều nhận tối đa {self.ndim} chỉ số, nhận {consuming}."
            )
        key = key + (slice(None),) * (self.ndim - consuming)
        return key

    def _descriptor(self, key: Any) -> dict[str, Any]:
        normalized = self._normalize_key(key)
        offset = self._offset
        strides: list[int] = []
        shape: list[int] = []
        # Với mỗi chiều đầu ra: (parent_dim, start, step) hoặc None cho newaxis.
        axis_map: list[tuple[int, int, int] | None] = []
        fixed: list[tuple[int, int]] = []
        used_dims = 0
        for item in normalized:
            if item is None:
                strides.append(0)
                shape.append(1)
                axis_map.append(None)
                continue
            if used_dims >= self.ndim:
                raise IndexError("Quá nhiều chỉ số cho tensor.")
            size = self._shape[used_dims]
            stride = self._strides[used_dims]
            if isinstance(item, bool):
                raise IndexError("Chỉ số boolean không được hỗ trợ; hãy dùng Tensor bool.")
            if isinstance(item, int):
                index = item + size if item < 0 else item
                if index < 0 or index >= size:
                    raise IndexError(
                        f"Chỉ số {item} nằm ngoài phạm vi chiều {used_dims} có kích thước {size}."
                    )
                offset += index * stride
                fixed.append((used_dims, index))
                used_dims += 1
                continue
            if isinstance(item, slice):
                start, stop, step = item.indices(size)
                length = max(0, (stop - start + (step - (1 if step > 0 else -1))) // step)
                offset += start * stride
                strides.append(stride * step)
                shape.append(length)
                axis_map.append((used_dims, start, step))
                used_dims += 1
                continue
            raise IndexError(f"Loại chỉ số không được hỗ trợ: {type(item).__name__}.")
        # Các chiều còn lại
        while used_dims < self.ndim:
            strides.append(self._strides[used_dims])
            shape.append(self._shape[used_dims])
            axis_map.append((used_dims, 0, 1))
            used_dims += 1
        if self.ndim == 0 and normalized:
            raise IndexError("Tensor 0 chiều không nhận chỉ số.")
        return {
            "shape": tuple(shape),
            "strides": tuple(strides),
            "offset": offset,
            "axis_map": tuple(axis_map),
            "fixed": tuple(fixed),
        }

    def __getitem__(self, key: Any) -> "Tensor":
        descriptor = self._descriptor(key)
        ctx = {
            "parent_shape": self._shape,
            "parent_strides": self._strides,
            "parent_offset": self._offset,
            "key": key,
        }

        def backward(grad: Tensor) -> tuple[Tensor]:
            base = [0.0] * _prod(self._shape)
            grad_flat = grad._contiguous_data()
            for out_index, value in zip(_iter_indices(descriptor["shape"]), grad_flat):
                if value == 0.0:
                    continue
                parent_index = [0] * self.ndim
                for parent_dim, position in descriptor["fixed"]:
                    parent_index[parent_dim] = position
                for out_axis, mapping in enumerate(descriptor["axis_map"]):
                    if mapping is None:
                        continue
                    parent_dim, start, step = mapping
                    parent_index[parent_dim] = start + out_index[out_axis] * step
                # `base` là gradient theo bố cục logic row-major của chính tensor
                # đang được index, không phải theo bố cục lưu trữ của view.
                flat = sum(i * s for i, s in zip(parent_index, _strides_for(self._shape)))
                base[flat] += value
            return (Tensor([], shape=self._shape, dtype=self.dtype, _flat=base),)

        result = self._view(
            descriptor["shape"],
            descriptor["strides"],
            descriptor["offset"],
            op="getitem",
            backward=backward,
            ctx=ctx,
        )
        return result

    def index_select(self, indices: Sequence[int] | Tensor) -> "Tensor":
        """Chọn các mẫu theo danh sách chỉ số ở chiều đầu tiên."""
        values = indices.tolist() if isinstance(indices, Tensor) else list(indices)
        if self.ndim == 0:
            raise ShapeError("Không thể index_select tensor 0 chiều.")
        pieces = []
        for value in values:
            index = int(value)
            if index < 0:
                index += self._shape[0]
            if index < 0 or index >= self._shape[0]:
                raise IndexError(f"Chỉ số {value} nằm ngoài phạm vi chiều 0.")
            pieces.append(self[index])
        if not pieces:
            return Tensor([], shape=(0,) + self._shape[1:], dtype=self.dtype)
        return stack(pieces, axis=0)

    def __setitem__(self, key: Any, value: Any) -> None:
        if self.requires_grad and is_grad_enabled():
            raise RuntimeError(
                "Không gán trực tiếp vào tensor yêu cầu gradient; hãy dùng no_grad() "
                "hoặc thao tác ngoài đồ thị."
            )
        descriptor = self._descriptor(key)
        if isinstance(value, Tensor):
            source = value
        else:
            source = tensor(value, dtype=self.dtype)
        if source.numel == 1:
            fill = source.item()
            for offset in _iter_offsets(
                descriptor["shape"], descriptor["strides"], descriptor["offset"]
            ):
                self._data[offset] = _coerce(fill, self.dtype)
            return
        if tuple(source.shape) != descriptor["shape"]:
            try:
                source = source.broadcast_to(descriptor["shape"])
            except ShapeError as error:
                raise ShapeError(
                    f"Không thể gán giá trị shape {source.shape} vào vùng shape "
                    f"{descriptor['shape']}."
                ) from error
        values = source._contiguous_data()
        for offset, item in zip(
            _iter_offsets(descriptor["shape"], descriptor["strides"], descriptor["offset"]),
            values,
        ):
            self._data[offset] = _coerce(item, self.dtype)

    def __delitem__(self, key: Any) -> None:
        raise TypeError("Tensor không hỗ trợ xóa phần tử; hãy tạo tensor mới.")

    # ── Phép toán phần tử ────────────────────────────────────────────────

    def _binary(
        self,
        other: Any,
        fn,
        grad_self,
        grad_other,
        op: str,
        result_dtype: str | None = None,
    ) -> "Tensor":
        scalar_other = not isinstance(other, Tensor) and isinstance(other, (int, float, bool))
        right = other if isinstance(other, Tensor) else tensor(other)
        out_shape = broadcast_shapes(self._shape, right._shape)
        left_data = self._contiguous_data()
        right_data = right._contiguous_data()
        if self._shape == right._shape == out_shape:
            result = [fn(a, b) for a, b in zip(left_data, right_data)]
        else:
            left_offsets = _broadcast_strides(self._shape, self._strides, out_shape)
            right_offsets = _broadcast_strides(right._shape, right._strides, out_shape)
            result = []
            for lo, ro in zip(
                _iter_offsets(out_shape, left_offsets, self._offset),
                _iter_offsets(out_shape, right_offsets, right._offset),
            ):
                result.append(fn(self._data[lo], right._data[ro]))
        requires = (self.requires_grad or right.requires_grad) and is_grad_enabled()
        if result_dtype is not None:
            dtype = result_dtype
        elif scalar_other:
            # Python scalar không tự nâng float32 lên float64.
            if self.dtype == "float64":
                dtype = "float64"
            elif self.dtype == "float32":
                dtype = "float32"
            elif op in ("div", "pow") or (
                isinstance(other, float) and not isinstance(other, bool)
            ):
                dtype = "float64"
            else:
                dtype = "int64"
        elif self.dtype == "float64" or right.dtype == "float64":
            dtype = "float64"
        elif self.dtype == "float32" or right.dtype == "float32":
            dtype = "float32"
        elif op in ("div", "pow", "exp", "log", "sqrt", "sin", "cos", "tanh"):
            dtype = "float64"
        else:
            dtype = "int64"

        def backward(grad: Tensor) -> tuple[Tensor | None, Tensor | None]:
            flat = grad._contiguous_data()
            if self._shape == right._shape == out_shape:
                g_self = [grad_self(a, b, g) for a, b, g in zip(left_data, right_data, flat)]
                g_right = [grad_other(a, b, g) for a, b, g in zip(left_data, right_data, flat)]
            else:
                left_offsets_b = _broadcast_strides(self._shape, self._strides, out_shape)
                right_offsets_b = _broadcast_strides(right._shape, right._strides, out_shape)
                g_self = []
                g_right = []
                for lo, ro, g in zip(
                    _iter_offsets(out_shape, left_offsets_b, self._offset),
                    _iter_offsets(out_shape, right_offsets_b, right._offset),
                    flat,
                ):
                    a, b = self._data[lo], right._data[ro]
                    g_self.append(grad_self(a, b, g))
                    g_right.append(grad_other(a, b, g))
            grad_self_t = Tensor(
                [], shape=self._shape, dtype=self.dtype,
                _flat=_reduce_flat_to_shape(g_self, out_shape, self._shape),
            )
            grad_other_t = Tensor(
                [], shape=right._shape, dtype=right.dtype,
                _flat=_reduce_flat_to_shape(g_right, out_shape, right._shape),
            )
            return (
                grad_self_t if self.requires_grad else None,
                grad_other_t if right.requires_grad else None,
            )

        return Tensor([], shape=out_shape, dtype=dtype, requires_grad=requires,
                      _flat=result, _prev=(self, right) if requires else (),
                      _backward=backward if requires else None, _op=op)

    def __add__(self, other: Any) -> "Tensor":
        return self._binary(
            other, lambda a, b: a + b, lambda a, b, g: g, lambda a, b, g: g, "add"
        )

    def __radd__(self, other: Any) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Tensor":
        return self._binary(
            other, lambda a, b: a - b, lambda a, b, g: g, lambda a, b, g: -g, "sub"
        )

    def __rsub__(self, other: Any) -> "Tensor":
        dtype = self.dtype if self.dtype in ("float32", "float64") else "float64"
        return tensor(other, dtype=dtype).__sub__(self)

    def __mul__(self, other: Any) -> "Tensor":
        return self._binary(
            other, lambda a, b: a * b, lambda a, b, g: g * b, lambda a, b, g: g * a, "mul"
        )

    def __rmul__(self, other: Any) -> "Tensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "Tensor":
        return self._binary(
            other,
            lambda a, b: _safe_div(a, b),
            lambda a, b, g: g / b if b != 0 else math.nan,
            lambda a, b, g: -g * a / (b * b) if b != 0 else math.nan,
            "div",
        )

    def __rtruediv__(self, other: Any) -> "Tensor":
        dtype = self.dtype if self.dtype in ("float32", "float64") else "float64"
        return tensor(other, dtype=dtype).__truediv__(self)

    def __pow__(self, other: Any) -> "Tensor":
        exponent = other if isinstance(other, Tensor) else tensor(other, dtype=self.dtype)

        def grad_self(a: float, b: float, g: float) -> float:
            if a == 0.0 and b < 1.0:
                return math.nan
            return g * b * _pow_float(a, b - 1.0)

        def grad_other(a: float, b: float, g: float) -> float:
            if a <= 0.0:
                return 0.0
            return g * _pow_float(a, b) * math.log(a)

        return self._binary(exponent, _pow_float, grad_self, grad_other, "pow")

    def __rpow__(self, other: Any) -> "Tensor":
        dtype = self.dtype if self.dtype in ("float32", "float64") else "float64"
        return tensor(other, dtype=dtype).__pow__(self)

    def __neg__(self) -> "Tensor":
        return self._unary(lambda a: -a, lambda a, g: -g, "neg")

    def __pos__(self) -> "Tensor":
        return self

    def __abs__(self) -> "Tensor":
        return self._unary(abs, lambda a, g: g if a >= 0 else -g, "abs")

    def _unary(self, fn, grad_fn, op: str, result_dtype: str | None = None) -> "Tensor":
        source = self._contiguous_data()
        result = [fn(value) for value in source]
        requires = self.requires_grad and is_grad_enabled()
        dtype = result_dtype or ("bool" if op.startswith("cmp_") else self.dtype if self.dtype in ("float64", "float32") else "float64")

        def backward(grad: Tensor) -> tuple[Tensor]:
            flat = grad._contiguous_data()
            return (
                Tensor(
                    [],
                    shape=self._shape,
                    dtype=self.dtype,
                    _flat=[grad_fn(a, g) for a, g in zip(source, flat)],
                ),
            )

        return Tensor([], shape=self._shape, dtype=dtype, requires_grad=requires,
                      _flat=result, _prev=(self,) if requires else (),
                      _backward=backward if requires else None, _op=op)

    def exp(self) -> "Tensor":
        return self._unary(_exp, lambda a, g: g * _exp(a), "exp")

    def log(self) -> "Tensor":
        return self._unary(_log, lambda a, g: g / a if a > 0 else (0.0 if g == 0 else math.nan), "log")

    def sqrt(self) -> "Tensor":
        return self._unary(_sqrt, lambda a, g: g / (2.0 * _sqrt(a)) if a > 0 else (0.0 if g == 0 else math.nan), "sqrt")

    def tanh(self) -> "Tensor":
        return self._unary(lambda a: math.tanh(a), lambda a, g: g * (1.0 - math.tanh(a) ** 2), "tanh")

    def sin(self) -> "Tensor":
        return self._unary(math.sin, lambda a, g: g * math.cos(a), "sin")

    def cos(self) -> "Tensor":
        return self._unary(math.cos, lambda a, g: -g * math.sin(a), "cos")

    def abs(self) -> "Tensor":
        return abs(self)

    def pow(self, exponent: Any) -> "Tensor":
        """Lũy thừa không tại chỗ (giữ nguyên đạo hàm)."""
        return self ** exponent

    def has_nan(self) -> bool:
        """True nếu có ít nhất một phần tử NaN."""
        return any(math.isnan(v) for v in self._contiguous_data())

    def has_inf(self) -> bool:
        """True nếu có ít nhất một phần tử ±Inf."""
        return any(math.isinf(v) for v in self._contiguous_data())

    def isfinite(self) -> "Tensor":
        """Tensor boolean cho biết từng phần tử hữu hạn (không NaN/Inf)."""
        return tensor(
            [1.0 if math.isfinite(v) else 0.0 for v in self._contiguous_data()],
            shape=self._shape,
            dtype="bool",
        )

    def relu(self) -> "Tensor":
        return self._unary(lambda a: a if a > 0 else 0.0, lambda a, g: g if a > 0 else 0.0, "relu")

    def sigmoid(self) -> "Tensor":
        def forward(a: float) -> float:
            if a >= 0:
                z = math.exp(-a)
                return 1.0 / (1.0 + z)
            z = math.exp(a)
            return z / (1.0 + z)

        def backward(a: float, g: float) -> float:
            s = forward(a)
            return g * s * (1.0 - s)

        return self._unary(forward, backward, "sigmoid")

    def silu(self) -> "Tensor":
        return self * self.sigmoid()

    def gelu(self) -> "Tensor":
        # Xấp xỉ tanh chuẩn (Hendrycks & Gimpel)
        return 0.5 * self * (1.0 + (0.7978845608028654 * (self + 0.044715 * (self ** 3))).tanh())

    def clip(self, min_value: float, max_value: float) -> "Tensor":
        low, high = float(min_value), float(max_value)
        if low > high:
            raise ValueError("clip cần min_value <= max_value.")
        return self._unary(
            lambda a: min(max(a, low), high),
            lambda a, g: g if low <= a <= high else 0.0,
            "clip",
        )

    def clamp(self, min_value: float | None = None, max_value: float | None = None) -> "Tensor":
        low = -math.inf if min_value is None else float(min_value)
        high = math.inf if max_value is None else float(max_value)
        return self.clip(low, high)

    def __eq__(self, other: Any) -> "Tensor":  # type: ignore[override]
        return self._compare(other, lambda a, b: a == b, "cmp_eq")

    def __ne__(self, other: Any) -> "Tensor":  # type: ignore[override]
        return self._compare(other, lambda a, b: a != b, "cmp_ne")

    def __lt__(self, other: Any) -> "Tensor":
        return self._compare(other, lambda a, b: a < b, "cmp_lt")

    def __le__(self, other: Any) -> "Tensor":
        return self._compare(other, lambda a, b: a <= b, "cmp_le")

    def __gt__(self, other: Any) -> "Tensor":
        return self._compare(other, lambda a, b: a > b, "cmp_gt")

    def __ge__(self, other: Any) -> "Tensor":
        return self._compare(other, lambda a, b: a >= b, "cmp_ge")

    def _compare(self, other: Any, fn, op: str) -> "Tensor":
        right = other if isinstance(other, Tensor) else tensor(other)
        out_shape = broadcast_shapes(self._shape, right._shape)
        left_offsets = _broadcast_strides(self._shape, self._strides, out_shape)
        right_offsets = _broadcast_strides(right._shape, right._strides, out_shape)
        result = [
            1.0 if fn(self._data[lo], right._data[ro]) else 0.0
            for lo, ro in zip(
                _iter_offsets(out_shape, left_offsets, self._offset),
                _iter_offsets(out_shape, right_offsets, right._offset),
            )
        ]
        return Tensor([], shape=out_shape, dtype="bool", _flat=result)

    __hash__ = None  # type: ignore[assignment]

    # ── Shape ───────────────────────────────────────────────────────────

    def reshape(self, *shape: Any) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            target = tuple(_dimension(v, allow_infer=True) for v in shape[0])
        else:
            target = tuple(_dimension(v, allow_infer=True) for v in shape)
        if target.count(-1) > 1:
            raise ShapeError("Chỉ được dùng một -1 trong reshape.")
        if -1 in target:
            known = _prod(v for v in target if v != -1)
            if known == 0 or self.numel % known != 0:
                raise ShapeError(f"Không thể suy ra shape {target} cho tensor {self._shape}.")
            target = tuple(self.numel // known if v == -1 else v for v in target)
        if _prod(target) != self.numel:
            raise ShapeError(
                f"Không thể reshape {self._shape} ({self.numel} phần tử) thành {target}."
            )
        source = self
        if self.is_contiguous and self._offset == 0 and len(self._data) == self.numel:
            result = self._view(
                target,
                _strides_for(target),
                0,
                op="reshape",
                backward=lambda grad: (grad.reshape(source._shape).contiguous(),),
                ctx=source._shape,
            )
        else:
            data = self._contiguous_data()
            result = _new_contiguous(
                data,
                target,
                self.dtype,
                self.requires_grad,
                (self,),
                lambda grad: (grad.reshape(source._shape).contiguous(),),
                "reshape",
            )
        return result

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        if self.ndim == 0:
            return self.reshape(1)
        start = _normalize_axis(start_dim, self.ndim)
        end = _normalize_axis(end_dim, self.ndim)
        if start > end:
            raise ShapeError("flatten: start_dim phải <= end_dim.")
        merged = _prod(self._shape[start : end + 1])
        target = self._shape[:start] + (merged,) + self._shape[end + 1 :]
        return self.reshape(target)

    def squeeze(self, dim: int | None = None) -> "Tensor":
        if dim is None:
            target = tuple(v for v in self._shape if v != 1)
            return self.reshape(target)
        axis = _normalize_axis(dim, self.ndim)
        if self._shape[axis] != 1:
            return self
        return self.reshape(self._shape[:axis] + self._shape[axis + 1 :])

    def unsqueeze(self, dim: int) -> "Tensor":
        axis = int(dim)
        if axis < 0:
            axis += self.ndim + 1
        if axis < 0 or axis > self.ndim:
            raise ShapeError(f"unsqueeze: trục {dim} không hợp lệ cho {self.ndim} chiều.")
        target = self._shape[:axis] + (1,) + self._shape[axis:]
        return self.reshape(target)

    def expand(self, *shape: Any) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        target = _normalize_shape(shape)
        if len(target) < self.ndim:
            raise ShapeError("expand không được giảm số chiều.")
        padding = len(target) - self.ndim
        aligned = self._shape
        new_strides = [0] * len(target)
        source_strides = _broadcast_strides(
            aligned, self._strides, (1,) * padding + aligned
        )
        for dim, value in enumerate(target):
            source_dim = dim - padding
            if source_dim < 0:
                # Chiều mới được thêm ở phía trước và phát sóng từ kích thước 1.
                new_strides[dim] = 0
            elif aligned[source_dim] == value:
                new_strides[dim] = source_strides[dim]
            elif aligned[source_dim] == 1:
                new_strides[dim] = 0
            else:
                raise ShapeError(
                    f"Không thể expand {self._shape} thành {target} tại chiều {dim}."
                )
        source = self
        expand_axes = tuple(
            dim
            for dim, value in enumerate(target)
            if (dim - padding < 0)
            or (aligned[dim - padding] == 1 and value != 1)
        )

        def backward(grad: Tensor) -> tuple[Tensor]:
            reshaped = grad.reshape(target)
            if expand_axes:
                reshaped = reshaped.sum(axis=expand_axes, keepdims=True)
            return (reshaped.reshape(source._shape).contiguous(),)

        return self._view(
            target,
            new_strides,
            self._offset,
            op="expand",
            backward=backward,
            ctx=source._shape,
        )

    def broadcast_to(self, shape: Sequence[int]) -> "Tensor":
        return self.expand(tuple(shape))

    def permute(self, *dims: int) -> "Tensor":
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        if len(dims) != self.ndim:
            raise ShapeError(f"permute cần {self.ndim} trục, nhận {len(dims)}.")
        axes = tuple(_normalize_axis(d, self.ndim) for d in dims)
        if len(set(axes)) != self.ndim:
            raise ShapeError(f"permute cần hoán vị không trùng: {axes}.")
        new_shape = tuple(self._shape[axis] for axis in axes)
        new_strides = tuple(self._strides[axis] for axis in axes)
        inverse = tuple(axes.index(i) for i in range(self.ndim))
        source = self
        return self._view(
            new_shape,
            new_strides,
            self._offset,
            op="permute",
            backward=lambda grad: (grad.permute(*inverse).reshape(source._shape),),
            ctx=axes,
        )

    def transpose(self, dim0: int, dim1: int) -> "Tensor":
        a = _normalize_axis(dim0, self.ndim)
        b = _normalize_axis(dim1, self.ndim)
        axes = list(range(self.ndim))
        axes[a], axes[b] = axes[b], axes[a]
        return self.permute(*axes)

    def movedim(self, source: int, destination: int) -> "Tensor":
        axes = list(range(self.ndim))
        axis = axes.pop(_normalize_axis(source, self.ndim))
        axes.insert(_normalize_axis(destination, self.ndim), axis)
        return self.permute(*axes)

    def repeat(self, *repeats: int) -> "Tensor":
        if len(repeats) == 1 and isinstance(repeats[0], (tuple, list)):
            repeats = tuple(repeats[0])
        if len(repeats) != self.ndim:
            raise ShapeError("repeat cần số lần lặp cho từng chiều.")
        counts = tuple(int(v) for v in repeats)
        target = tuple(s * r for s, r in zip(self._shape, counts))
        out = [0.0] * _prod(target)
        out_strides = _strides_for(target)
        source_data = self._contiguous_data()
        source_strides = _strides_for(self._shape)
        for index in _iter_indices(target):
            source_index = tuple(i % s for i, s in zip(index, self._shape))
            out[sum(i * s for i, s in zip(index, out_strides))] = source_data[
                sum(i * s for i, s in zip(source_index, source_strides))
            ]
        return _new_contiguous(
            out, target, self.dtype, self.requires_grad, (self,),
            lambda grad: (grad.reshape(target)[
                tuple(slice(0, None, r) for r in counts)
            ].reshape(self._shape).contiguous(),),
            "repeat",
        )

    # ── Reduction ───────────────────────────────────────────────────────

    def _reduce(self, op: str, axis: Any = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            axes = tuple(range(self.ndim))
        elif isinstance(axis, int):
            axes = (_normalize_axis(axis, self.ndim),)
        else:
            axes = tuple(sorted({_normalize_axis(a, self.ndim) for a in axis}))
        kept = tuple(dim for dim in range(self.ndim) if dim not in axes)
        if keepdims:
            out_shape = tuple(
                1 if dim in axes else size for dim, size in enumerate(self._shape)
            )
        else:
            out_shape = tuple(self._shape[dim] for dim in kept)
        out_strides = _strides_for(out_shape)
        source = self._contiguous_data()

        def out_flat(index: tuple[int, ...]) -> int:
            if keepdims:
                return sum(index[dim] * out_strides[dim] for dim in kept)
            return sum(index[dim] * out_strides[pos] for pos, dim in enumerate(kept))

        count_out = max(1, _prod(out_shape))
        reduced_size = _prod(self._shape[dim] for dim in axes)
        if op in ("mean", "max", "min") and reduced_size == 0:
            raise ValueError(
                f"Không thể tính {op} trên vùng rỗng (shape {self._shape}, axis {axis})."
            )
        if op == "mean":
            total = self._reduce("sum", axis=axis, keepdims=keepdims)
            divisor = self.numel // count_out
            if not divisor:
                return total
            divisor_dtype = self.dtype if self.dtype in ("float32", "float64") else "float64"
            return total / tensor(float(divisor), dtype=divisor_dtype)
        if op == "sum":
            result = [0.0] * count_out
            for index, value in zip(_iter_indices(self._shape), source):
                result[out_flat(index)] += value
        elif op == "prod":
            result = [1.0] * count_out
            for index, value in zip(_iter_indices(self._shape), source):
                result[out_flat(index)] *= value
        elif op in ("max", "min"):
            fill = -math.inf if op == "max" else math.inf
            result = [fill] * count_out
            for index, value in zip(_iter_indices(self._shape), source):
                slot = out_flat(index)
                if (op == "max" and value > result[slot]) or (
                    op == "min" and value < result[slot]
                ):
                    result[slot] = value
        else:  # pragma: no cover
            raise ValueError(f"Reduction không được hỗ trợ: {op}")

        requires = self.requires_grad and is_grad_enabled()
        dtype = "int64" if self.dtype == "int64" else self.dtype

        def backward(grad: Tensor) -> tuple[Tensor]:
            flat = grad._contiguous_data()
            values: list[float] = []
            if op == "sum":
                values = [flat[out_flat(index)] for index in _iter_indices(self._shape)]
            elif op in ("max", "min"):
                counts: dict[int, int] = {}
                entries = []
                for index, value in zip(_iter_indices(self._shape), source):
                    slot = out_flat(index)
                    entries.append((slot, value))
                    if value == result[slot]:
                        counts[slot] = counts.get(slot, 0) + 1
                values = [
                    flat[slot] / max(counts.get(slot, 1), 1)
                    if value == result[slot]
                    else 0.0
                    for slot, value in entries
                ]
            else:
                groups: dict[int, list[float]] = {}
                slots = []
                for index, value in zip(_iter_indices(self._shape), source):
                    slot = out_flat(index)
                    slots.append(slot)
                    groups.setdefault(slot, []).append(value)
                positions: dict[int, int] = {}
                for slot, value in zip(slots, source):
                    position = positions.get(slot, 0)
                    positions[slot] = position + 1
                    block = groups[slot]
                    others = 1.0
                    for offset, item in enumerate(block):
                        if offset != position:
                            others *= item
                    values.append(flat[slot] * others)
            return (Tensor([], shape=self._shape, dtype=self.dtype, _flat=values),)

        return Tensor([], shape=out_shape, dtype=dtype, requires_grad=requires,
                      _flat=result, _prev=(self,) if requires else (),
                      _backward=backward if requires else None, _op=op)

    def sum(self, axis: Any = None, keepdims: bool = False) -> "Tensor":
        return self._reduce("sum", axis, keepdims)

    def mean(self, axis: Any = None, keepdims: bool = False) -> "Tensor":
        return self._reduce("mean", axis, keepdims)

    def max(self, axis: Any = None, keepdims: bool = False) -> "Tensor":
        return self._reduce("max", axis, keepdims)

    def min(self, axis: Any = None, keepdims: bool = False) -> "Tensor":
        return self._reduce("min", axis, keepdims)

    def all(self) -> bool:
        """True nếu mọi phần tử khác 0 (dùng cho mặt nạ boolean)."""
        return all(v != 0.0 for v in self._contiguous_data())

    def any(self) -> bool:
        """True nếu có ít nhất một phần tử khác 0."""
        return any(v != 0.0 for v in self._contiguous_data())

    def prod(self, axis: Any = None, keepdims: bool = False) -> "Tensor":
        return self._reduce("prod", axis, keepdims)

    def argmax(self, axis: int | None = None) -> "Tensor":
        if axis is None:
            flat = self._contiguous_data()
            if not flat:
                raise ValueError("Không thể argmax trên tensor rỗng.")
            index = max(range(len(flat)), key=lambda i: flat[i])
            return Tensor([index], dtype="int64")
        ax = _normalize_axis(axis, self.ndim)
        if self._shape[ax] == 0:
            raise ValueError("Không thể argmax trên chiều có kích thước 0.")
        moved = self.movedim(ax, self.ndim - 1)
        outer = _prod(moved.shape[:-1])
        size = moved.shape[-1]
        data = moved._contiguous_data()
        result = [float(max(range(size), key=lambda j: data[i * size + j])) for i in range(outer)]
        return Tensor(result, shape=moved.shape[:-1], dtype="int64")

    def softmax(self, axis: int = -1) -> "Tensor":
        return softmax(self, axis=axis)

    def log_softmax(self, axis: int = -1) -> "Tensor":
        return log_softmax(self, axis=axis)

    def norm(self, p: float = 2.0, axis: Any = None, keepdims: bool = False) -> "Tensor":
        if p == 2.0:
            return (self * self).sum(axis=axis, keepdims=keepdims).sqrt()
        if p == 1.0:
            return abs(self).sum(axis=axis, keepdims=keepdims)
        if math.isinf(p):
            return abs(self).max(axis=axis, keepdims=keepdims)
        return (abs(self) ** p).sum(axis=axis, keepdims=keepdims) ** (1.0 / p)

    # ── Nhân ma trận ────────────────────────────────────────────────────

    def __matmul__(self, other: Any) -> "Tensor":
        if not isinstance(other, Tensor):
            raise TypeError("Toán hạng @ phải là Tensor.")
        return matmul(self, other)

    def __rmatmul__(self, other: Any) -> "Tensor":
        return matmul(tensor(other), self)

    # ── Gán tại chỗ (chỉ ngoài đồ thị) ──────────────────────────────────

    def _check_inplace(self) -> None:
        if self.requires_grad and is_grad_enabled():
            raise RuntimeError(
                "Không thể cập nhật tại chỗ tensor yêu cầu gradient ngoài no_grad()."
            )

    def add_(self, other: Any, alpha: float = 1.0) -> "Tensor":
        self._check_inplace()
        source = other if isinstance(other, Tensor) else tensor(other)
        values = source._contiguous_data()
        if source.numel == 1:
            delta = values[0] * alpha
            for i in range(len(self._data)):
                self._data[i] += delta
            return self
        source = source.broadcast_to(self._shape) if source.shape != self._shape else source
        values = source._contiguous_data()
        for offset, value in zip(
            _iter_offsets(self._shape, self._strides, self._offset), values
        ):
            self._data[offset] += value * alpha
        return self

    def sub_(self, other: Any, alpha: float = 1.0) -> "Tensor":
        return self.add_(other, -alpha)

    def mul_(self, other: Any) -> "Tensor":
        self._check_inplace()
        source = other if isinstance(other, Tensor) else tensor(other)
        if source.numel == 1:
            factor = source._contiguous_data()[0]
            for offset in _iter_offsets(self._shape, self._strides, self._offset):
                self._data[offset] *= factor
            return self
        source = source.broadcast_to(self._shape) if source.shape != self._shape else source
        for offset, value in zip(
            _iter_offsets(self._shape, self._strides, self._offset),
            source._contiguous_data(),
        ):
            self._data[offset] *= value
        return self

    def div_(self, other: Any) -> "Tensor":
        self._check_inplace()
        source = other if isinstance(other, Tensor) else tensor(other)
        if source.numel == 1:
            divisor = source._contiguous_data()[0]
            for offset in _iter_offsets(self._shape, self._strides, self._offset):
                self._data[offset] = _safe_div(self._data[offset], divisor)
            return self
        source = source.broadcast_to(self._shape) if source.shape != self._shape else source
        for offset, value in zip(
            _iter_offsets(self._shape, self._strides, self._offset),
            source._contiguous_data(),
        ):
            self._data[offset] = _safe_div(self._data[offset], value)
        return self

    def pow_(self, exponent: float) -> "Tensor":
        self._check_inplace()
        for offset in _iter_offsets(self._shape, self._strides, self._offset):
            self._data[offset] = _pow_float(self._data[offset], exponent)
        return self

    def zero_(self) -> "Tensor":
        self._check_inplace()
        for offset in _iter_offsets(self._shape, self._strides, self._offset):
            self._data[offset] = 0.0
        return self

    def fill_(self, value: float) -> "Tensor":
        self._check_inplace()
        number = _coerce(value, self.dtype)
        for offset in _iter_offsets(self._shape, self._strides, self._offset):
            self._data[offset] = number
        return self

    def copy_(self, other: "Tensor") -> "Tensor":
        self._check_inplace()
        source = other.broadcast_to(self._shape) if other.shape != self._shape else other
        values = source._contiguous_data()
        for offset, value in zip(
            _iter_offsets(self._shape, self._strides, self._offset), values
        ):
            self._data[offset] = _coerce(value, self.dtype)
        return self

    def astype(self, dtype: str) -> "Tensor":
        target = _normalize_dtype(dtype)
        return Tensor([], shape=self._shape, dtype=target,
                      _flat=[_coerce(v, target) for v in self._contiguous_data()])

    def to(self, dtype: str | None = None) -> "Tensor":
        if dtype is None:
            return self
        return self.astype(dtype)

    def allclose(self, other: Any, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        if not isinstance(other, Tensor):
            other = tensor(other)
        if self._shape != other._shape:
            return False
        return all(
            abs(a - b) <= atol + rtol * abs(b)
            for a, b in zip(self._contiguous_data(), other._contiguous_data())
        )

    def sum_list(self) -> float:
        return float(sum(self._contiguous_data()))


# ─────────────────────────────────────────────────────────────────────────────
# Hàm hỗ trợ toán học an toàn
# ─────────────────────────────────────────────────────────────────────────────


def _safe_div(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _exp(value: float) -> float:
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def _log(value: float) -> float:
    if value > 0.0:
        return math.log(value)
    if value == 0.0:
        return -math.inf
    return math.nan


def _sqrt(value: float) -> float:
    if value >= 0.0:
        return math.sqrt(value)
    return math.nan


def _pow_float(a: float, b: float) -> float:
    try:
        return float(a**b)
    except (OverflowError, ZeroDivisionError, ValueError):
        if a < 0.0:
            return math.nan
        if a == 0.0 and b < 0.0:
            return math.inf
        return math.inf


def _nest(flat: Sequence[float], shape: Sequence[int]) -> Any:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    size = _prod(shape[1:])
    return [_nest(flat[i * size : (i + 1) * size], shape[1:]) for i in range(shape[0])]


def _new_contiguous(
    data: list[float],
    shape: Sequence[int],
    dtype: str,
    requires_grad: bool,
    prev: tuple[Tensor, ...],
    backward: Any,
    op: str,
) -> Tensor:
    requires = requires_grad and is_grad_enabled()
    return Tensor(
        [],
        shape=tuple(shape),
        dtype=dtype,
        requires_grad=requires,
        _flat=data,
        _prev=prev if requires else (),
        _backward=backward if requires else None,
        _op=op,
    )


# ─────────────────────────────────────────────────────────────────────────────
# API tạo tensor
# ─────────────────────────────────────────────────────────────────────────────


def tensor(
    data: Any,
    dtype: str | None = None,
    requires_grad: bool = False,
    shape: Sequence[int] | None = None,
) -> Tensor:
    if isinstance(data, Tensor):
        if dtype is None and not requires_grad and shape is None:
            return data
        result = data.astype(dtype) if dtype is not None else data.clone()
        if shape is not None:
            result = result.reshape(shape)
        if requires_grad:
            result.requires_grad_(True)
        return result
    return Tensor(data, shape=shape, dtype=dtype, requires_grad=requires_grad)


def zeros(
    shape: Sequence[int] | int,
    *rest: int,
    dtype: str = "float64",
    requires_grad: bool = False,
) -> Tensor:
    final = _normalize_shape((shape, *rest) if rest else shape)
    return Tensor([], shape=final, dtype=dtype, requires_grad=requires_grad,
                  _flat=[0.0] * _prod(final))


def ones(
    shape: Sequence[int] | int,
    *rest: int,
    dtype: str = "float64",
    requires_grad: bool = False,
) -> Tensor:
    final = _normalize_shape((shape, *rest) if rest else shape)
    return Tensor([], shape=final, dtype=dtype, requires_grad=requires_grad,
                  _flat=[1.0] * _prod(final))


def full(
    shape: Sequence[int], value: Any, dtype: str = "float64", requires_grad: bool = False
) -> Tensor:
    final = _normalize_shape(shape)
    number = _coerce(value, _normalize_dtype(dtype))
    return Tensor([], shape=final, dtype=dtype, requires_grad=requires_grad,
                  _flat=[number] * _prod(final))


def arange(start: float, stop: float | None = None, step: float = 1.0, dtype: str | None = None) -> Tensor:
    if stop is None:
        start, stop = 0.0, start
    if step == 0:
        raise ValueError("arange cần step khác 0.")
    count = int(math.ceil((stop - start) / step))
    count = max(count, 0)
    values = [start + i * step for i in range(count)]
    return Tensor(values, dtype=dtype or "float64")


def linspace(start: float, stop: float, steps: int, dtype: str = "float64") -> Tensor:
    if steps <= 0:
        raise ValueError("linspace cần steps > 0.")
    if steps == 1:
        return tensor([float(start)], dtype=dtype)
    delta = (stop - start) / (steps - 1)
    return Tensor([start + i * delta for i in range(steps)], dtype=dtype)


def eye(n: int, m: int | None = None, dtype: str = "float64") -> Tensor:
    rows, cols = int(n), int(m if m is not None else n)
    result = [0.0] * (rows * cols)
    for i in range(min(rows, cols)):
        result[i * cols + i] = 1.0
    return Tensor([], shape=(rows, cols), dtype=dtype, _flat=result)


def rand(*shape: int, dtype: str = "float64", generator=None, requires_grad: bool = False) -> Tensor:
    import random as _random

    rng = generator if generator is not None else _random.Random()
    final = _normalize_shape(shape)
    return Tensor([], shape=final, dtype=dtype, requires_grad=requires_grad,
                  _flat=[rng.random() for _ in range(_prod(final))])


def randn(*shape: int, dtype: str = "float64", generator=None, requires_grad: bool = False) -> Tensor:
    import random as _random

    rng = generator if generator is not None else _random.Random()
    final = _normalize_shape(shape)
    return Tensor([], shape=final, dtype=dtype, requires_grad=requires_grad,
                  _flat=[rng.gauss(0.0, 1.0) for _ in range(_prod(final))])


def randint(
    low: int, high: int, shape: Sequence[int], generator=None
) -> Tensor:
    import random as _random

    if high <= low:
        raise ValueError("randint cần high > low.")
    rng = generator if generator is not None else _random.Random()
    final = _normalize_shape(shape)
    return Tensor([], shape=final, dtype="int64",
                  _flat=[float(rng.randrange(low, high)) for _ in range(_prod(final))])


# ─────────────────────────────────────────────────────────────────────────────
# Phép toán cấp cao
# ─────────────────────────────────────────────────────────────────────────────


def matmul(a: Tensor, b: Tensor) -> Tensor:
    if a.ndim == 0 or b.ndim == 0:
        raise ShapeError("matmul không hỗ trợ tensor 0 chiều.")
    a_was_1d = a.ndim == 1
    b_was_1d = b.ndim == 1
    left = a.reshape(1, a.shape[0]) if a_was_1d else a
    right = b.reshape(b.shape[0], 1) if b_was_1d else b
    if left.shape[-1] != right.shape[-2]:
        raise ShapeError(
            f"matmul: chiều cuối của {a.shape} ({left.shape[-1]}) phải bằng "
            f"chiều áp chót của {b.shape} ({right.shape[-2]})."
        )
    m, k, n = left.shape[-2], left.shape[-1], right.shape[-1]
    batch = broadcast_shapes(left.shape[:-2], right.shape[:-2])
    left_view = (
        left if left.shape[:-2] == batch else left.broadcast_to(batch + left.shape[-2:])
    )
    right_view = (
        right if right.shape[:-2] == batch else right.broadcast_to(batch + right.shape[-2:])
    )
    out_shape = batch + (m, n)
    # Dữ liệu được đóng gói row-major (packed) sau _contiguous_data(); vì vậy
    # offset của từng batch là chỉ số batch phẳng nhân với kích thước một khối.
    left_data = left_view._contiguous_data()
    right_data = right_view._contiguous_data()
    batch_indices = list(_iter_indices(batch)) if batch else [()]
    block_a = m * k
    block_b = k * n
    backend = get_backend()
    use_backend = m * k * n >= 4096
    result: list[float] = []
    for batch_index in range(len(batch_indices)):
        left_offset = batch_index * block_a
        right_offset = batch_index * block_b
        if use_backend:
            a_rows = left_data[left_offset : left_offset + block_a]
            b_rows = right_data[right_offset : right_offset + block_b]
            result.extend(backend.matmul2d(a_rows, b_rows, m, k, n))
        else:
            block = [0.0] * (m * n)
            for i in range(m):
                a_base = left_offset + i * k
                out_base = i * n
                for p in range(k):
                    value = left_data[a_base + p]
                    if value == 0.0:
                        continue
                    b_base = right_offset + p * n
                    for j in range(n):
                        block[out_base + j] += value * right_data[b_base + j]
            result.extend(block)
    requires = (a.requires_grad or b.requires_grad) and is_grad_enabled()

    def backward(grad: Tensor) -> tuple[Tensor | None, Tensor | None]:
        flat = grad.reshape(out_shape)._contiguous_data()
        grad_a = [0.0] * (len(batch_indices) * block_a)
        grad_b = [0.0] * (len(batch_indices) * block_b)
        backend_local = get_backend() if use_backend else None
        for batch_index in range(len(batch_indices)):
            left_offset = batch_index * block_a
            right_offset = batch_index * block_b
            a_rows = left_data[left_offset : left_offset + block_a]
            b_rows = right_data[right_offset : right_offset + block_b]
            g_rows = flat[batch_index * m * n : (batch_index + 1) * m * n]
            ga_base = batch_index * block_a
            gb_base = batch_index * block_b
            if backend_local is not None:
                b_t = [b_rows[p * n + j] for j in range(n) for p in range(k)]
                grad_a[ga_base : ga_base + block_a] = backend_local.matmul2d(
                    g_rows, b_t, m, n, k
                )
                a_t = [a_rows[i * k + p] for p in range(k) for i in range(m)]
                grad_b[gb_base : gb_base + block_b] = backend_local.matmul2d(
                    a_t, g_rows, k, m, n
                )
            else:
                for i in range(m):
                    g_row = i * n
                    a_row = i * k
                    for p in range(k):
                        total = 0.0
                        b_row = p * n
                        for j in range(n):
                            total += g_rows[g_row + j] * b_rows[b_row + j]
                        grad_a[ga_base + a_row + p] = total
                for p in range(k):
                    b_row = p * n
                    for j in range(n):
                        total = 0.0
                        for i in range(m):
                            total += a_rows[i * k + p] * g_rows[i * n + j]
                        grad_b[gb_base + b_row + j] = total

        def to_operand(
            flat_values: list[float], operand: Tensor, rows: int, cols: int
        ) -> Tensor | None:
            if not operand.requires_grad:
                return None
            block_shape = batch + (rows, cols)
            target_shape = operand.shape[:-2] + (rows, cols)
            reduced = _reduce_flat_to_shape(flat_values, block_shape, target_shape)
            return Tensor([], shape=operand.shape, dtype=operand.dtype, _flat=reduced)

        grad_left = to_operand(grad_a, left, m, k)
        grad_right = to_operand(grad_b, right, k, n)
        if a_was_1d and grad_left is not None:
            grad_left = grad_left.reshape(a.shape)
        if b_was_1d and grad_right is not None:
            grad_right = grad_right.reshape(b.shape)
        return (grad_left, grad_right)

    out_dtype = (
        "float64" if a.dtype == "float64" or b.dtype == "float64" else
        "float32" if a.dtype == "float32" or b.dtype == "float32" else
        "int64"
    )
    result_tensor = Tensor(
        [], shape=out_shape, dtype=out_dtype, requires_grad=requires,
        _flat=result, _prev=(a, b) if requires else (),
        _backward=backward if requires else None, _op="matmul",
    )
    if a_was_1d and b_was_1d:
        return result_tensor.reshape(())
    if a_was_1d:
        return result_tensor.reshape(result_tensor.shape[:-2] + (n,))
    if b_was_1d:
        return result_tensor.reshape(result_tensor.shape[:-1])
    return result_tensor


def concatenate(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    if not tensors:
        raise ValueError("concatenate cần ít nhất một tensor.")
    items = [t if isinstance(t, Tensor) else tensor(t) for t in tensors]
    ndim = items[0].ndim
    if any(item.ndim != ndim for item in items):
        raise ShapeError("concatenate yêu cầu các tensor cùng số chiều.")
    ax = _normalize_axis(axis, ndim)
    reference = list(items[0].shape)
    total = 0
    for item in items:
        for dim in range(ndim):
            if dim != ax and item.shape[dim] != reference[dim]:
                raise ShapeError(
                    f"concatenate: shape {item.shape} không khớp {tuple(reference)} ở chiều {dim}."
                )
        total += item.shape[ax]
    out_shape = tuple(total if dim == ax else reference[dim] for dim in range(ndim))
    out = [0.0] * _prod(out_shape)
    out_strides = _strides_for(out_shape)
    axis_start = 0
    ranges = []
    for item in items:
        for index in _iter_indices(item.shape):
            out_index = list(index)
            out_index[ax] += axis_start
            out[sum(i * s for i, s in zip(out_index, out_strides))] = item._data[
                sum(i * s for i, s in zip(index, item._strides)) + item._offset
            ]
        ranges.append((axis_start, axis_start + item.shape[ax]))
        axis_start += item.shape[ax]
    requires = any(item.requires_grad for item in items) and is_grad_enabled()
    dtype = items[0].dtype if all(item.dtype == items[0].dtype for item in items) else "float64"

    def backward(grad: Tensor) -> tuple[Tensor | None, ...]:
        result = []
        for item, (start, end) in zip(items, ranges):
            if not item.requires_grad:
                result.append(None)
                continue
            keys = [slice(None)] * ndim
            keys[ax] = slice(start, end)
            result.append(grad[tuple(keys)].reshape(item.shape).contiguous())
        return tuple(result)

    return Tensor([], shape=out_shape, dtype=dtype, requires_grad=requires,
                  _flat=out, _prev=tuple(items) if requires else (),
                  _backward=backward if requires else None, _op="concatenate")


cat = concatenate


def stack(tensors: Sequence[Tensor], axis: int = 0) -> Tensor:
    items = [t if isinstance(t, Tensor) else tensor(t) for t in tensors]
    if not items:
        raise ValueError("stack cần ít nhất một tensor.")
    ax = axis if axis >= 0 else axis + items[0].ndim + 1
    return concatenate([item.unsqueeze(ax) for item in items], axis=ax)


def where(condition: Tensor, x: Any, y: Any) -> Tensor:
    if not isinstance(condition, Tensor) or condition.dtype != "bool":
        condition = tensor(condition, dtype="bool")
    scalar_left = not isinstance(x, Tensor) and isinstance(x, (int, float, bool))
    scalar_right = not isinstance(y, Tensor) and isinstance(y, (int, float, bool))
    left = x if isinstance(x, Tensor) else tensor(x)
    right = y if isinstance(y, Tensor) else tensor(y)
    out_shape = broadcast_shapes(condition.shape, left.shape, right.shape)
    c = condition.broadcast_to(out_shape)
    left_t = left.broadcast_to(out_shape)
    r = right.broadcast_to(out_shape)
    condition_data = c._contiguous_data()
    left_data = left_t._contiguous_data()
    right_data = r._contiguous_data()
    result = [
        lv if cv != 0 else rv
        for cv, lv, rv in zip(condition_data, left_data, right_data)
    ]
    requires = (left.requires_grad or right.requires_grad) and is_grad_enabled()
    if left.dtype == right.dtype:
        dtype = left.dtype
    elif scalar_left and not scalar_right:
        dtype = right.dtype if right.dtype in ("float32", "float64") else "float64"
    elif scalar_right and not scalar_left:
        dtype = left.dtype if left.dtype in ("float32", "float64") else "float64"
    elif left.dtype == "float32" or right.dtype == "float32":
        dtype = "float32"
    elif left.dtype == "int64" and right.dtype == "int64":
        dtype = "int64"
    else:
        dtype = "float64"

    def backward(grad: Tensor) -> tuple[Tensor | None, Tensor | None]:
        flat = grad._contiguous_data()
        grad_left_flat = [value if cv != 0 else 0.0 for cv, value in zip(condition_data, flat)]
        grad_right_flat = [0.0 if cv != 0 else value for cv, value in zip(condition_data, flat)]
        grad_left = (
            Tensor(
                [],
                shape=left.shape,
                dtype=left.dtype,
                _flat=_reduce_flat_to_shape(grad_left_flat, out_shape, left.shape),
            )
            if left.requires_grad
            else None
        )
        grad_right = (
            Tensor(
                [],
                shape=right.shape,
                dtype=right.dtype,
                _flat=_reduce_flat_to_shape(grad_right_flat, out_shape, right.shape),
            )
            if right.requires_grad
            else None
        )
        return (grad_left, grad_right)

    return _new_contiguous(
        result, out_shape, dtype, requires, (left, right), backward, "where"
    )


def gather_rows(weight: Tensor, indices: Tensor) -> Tensor:
    """Chọn các hàng của ``weight`` theo chỉ số nguyên (dùng cho Embedding)."""
    if not isinstance(indices, Tensor):
        indices = tensor(indices, dtype="int64")
    if indices.dtype != "int64":
        raise TypeError("gather_rows cần chỉ số int64.")
    if weight.ndim < 1:
        raise ShapeError("gather_rows cần weight ít nhất 1 chiều.")
    rows = weight.shape[0]
    dim = _prod(weight.shape[1:])
    out_shape = indices.shape + weight.shape[1:]
    flat = weight._contiguous_data()
    index_values = [int(v) for v in indices._contiguous_data()]
    result: list[float] = []
    for value in index_values:
        if value < 0:
            value += rows
        if value < 0 or value >= rows:
            raise IndexError(f"Chỉ số embedding {value} nằm ngoài phạm vi 0..{rows - 1}.")
        result.extend(flat[value * dim : (value + 1) * dim])
    requires = (weight.requires_grad or indices.requires_grad) and is_grad_enabled()

    def backward(grad: Tensor) -> tuple[Tensor | None, None]:
        contributions = [0.0] * (rows * dim)
        grad_flat = grad._contiguous_data()
        for position, value in enumerate(index_values):
            target = (value + rows) % rows
            block = grad_flat[position * dim : (position + 1) * dim]
            base = target * dim
            for i, item in enumerate(block):
                contributions[base + i] += item
        return (Tensor([], shape=weight.shape, dtype=weight.dtype, _flat=contributions), None)

    return Tensor([], shape=out_shape, dtype=weight.dtype, requires_grad=requires,
                  _flat=result, _prev=(weight, indices) if requires else (),
                  _backward=backward if requires else None, _op="gather_rows")


def one_hot(indices: Tensor, num_classes: int) -> Tensor:
    if num_classes <= 0:
        raise ValueError("num_classes phải dương.")
    indices = indices if isinstance(indices, Tensor) else tensor(indices, dtype="int64")
    values = [int(v) for v in indices._contiguous_data()]
    result = [0.0] * (len(values) * num_classes)
    for row, value in enumerate(values):
        if value < 0 or value >= num_classes:
            raise IndexError(f"one_hot: chỉ số {value} ngoài phạm vi 0..{num_classes - 1}.")
        result[row * num_classes + value] = 1.0
    return Tensor([], shape=indices.shape + (num_classes,), dtype="float64", _flat=result)


def softmax(value: Tensor, axis: int = -1) -> Tensor:
    ax = _normalize_axis(axis, value.ndim)
    if value.numel == 0 or value.shape[ax] == 0:
        raise ValueError("Không thể softmax trên tensor rỗng.")
    shifted = value - value.max(axis=ax, keepdims=True)
    exponents = shifted.exp()
    return exponents / exponents.sum(axis=ax, keepdims=True)


def logsumexp(value: Tensor, axis: int = -1, keepdims: bool = False) -> Tensor:
    ax = _normalize_axis(axis, value.ndim)
    if value.numel == 0 or value.shape[ax] == 0:
        raise ValueError("Không thể logsumexp trên tensor rỗng.")
    maximum = value.max(axis=ax, keepdims=True)
    total = (value - maximum).exp().sum(axis=ax, keepdims=True).log()
    result = maximum + total
    if not keepdims:
        result = result.squeeze(ax)
    return result


def log_softmax(value: Tensor, axis: int = -1) -> Tensor:
    ax = _normalize_axis(axis, value.ndim)
    return value - logsumexp(value, axis=ax, keepdims=True)


# Cho phép ``from kyn.ml import tensor`` vừa là module (truy cập Tensor)
# vừa gọi được như factory, tránh xung đột tên module/hàm.
class _TensorModule(_types.ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> "Tensor":
        return tensor(*args, **kwargs)


_sys.modules[__name__].__class__ = _TensorModule
