"""Kiểm tra gradient bằng sai phân hữu hạn, độc lập với autograd."""

from __future__ import annotations

import math
import sys as _sys
import types as _types
from typing import Any, Callable, Sequence

from .tensor import Tensor, tensor

__all__ = ["numerical_gradient", "gradcheck", "GradientCheckError"]


class GradientCheckError(AssertionError):
    """Gradient giải tích lệch quá ngưỡng so với sai phân hữu hạn."""


def _flat_values(value: Tensor) -> list[float]:
    return [float(v) for v in value._contiguous_data()]


def _wrap(values: list[float], shape: Sequence[int]) -> Tensor:
    result = Tensor([], shape=tuple(shape), dtype="float64", _flat=list(values))
    return result


def numerical_gradient(
    function: Callable[..., Tensor],
    inputs: Sequence[Tensor] | Tensor,
    *,
    epsilon: float = 1e-6,
    output_index: int | None = None,
) -> list[list[float]]:
    """
    Tính gradient số bằng sai phân trung tâm.

    ``function`` phải trả về Tensor vô hướng (hoặc dùng ``output_index`` để chọn
    một phần tử của đầu ra phẳng).
    """
    items = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    gradients: list[list[float]] = []
    for item in items:
        base = _flat_values(item)
        grad: list[float] = []
        for index in range(len(base)):
            plus = list(base)
            minus = list(base)
            plus[index] += epsilon
            minus[index] -= epsilon
            args_plus = [
                _wrap(plus if candidate is item else _flat_values(candidate), candidate.shape)
                for candidate in items
            ]
            args_minus = [
                _wrap(minus if candidate is item else _flat_values(candidate), candidate.shape)
                for candidate in items
            ]
            with _no_grad():
                out_plus = function(*args_plus)
                out_minus = function(*args_minus)
            flat_plus = _flat_values(out_plus)
            flat_minus = _flat_values(out_minus)
            if output_index is None:
                if len(flat_plus) != 1:
                    raise ValueError(
                        "Hàm kiểm tra gradient phải trả về vô hướng hoặc chỉ định output_index."
                    )
                value = (flat_plus[0] - flat_minus[0]) / (2.0 * epsilon)
            else:
                value = (flat_plus[output_index] - flat_minus[output_index]) / (
                    2.0 * epsilon
                )
            grad.append(value)
        gradients.append(grad)
    return gradients


class _no_grad:
    def __enter__(self):
        from .tensor import no_grad

        self._context = no_grad()
        return self._context.__enter__()

    def __exit__(self, *exc):
        return self._context.__exit__(*exc)


def gradcheck(
    function: Callable[..., Tensor],
    inputs: Sequence[Tensor] | Tensor,
    *,
    epsilon: float = 1e-6,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    output_index: int | None = None,
    raise_on_failure: bool = True,
) -> bool:
    """So sánh gradient autograd với gradient số; trả về True nếu khớp."""
    items = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    prepared = [tensor(item, dtype="float64").detach().clone().requires_grad_(True) for item in items]
    output = function(*prepared)
    if output_index is not None:
        if output.numel <= output_index:
            raise ValueError("output_index vượt quá số phần tử đầu ra.")
        selected = output.reshape(-1)[output_index]
    else:
        selected = output
    selected.backward()
    analytic = [item.grad._contiguous_data() if item.grad is not None else [0.0] * item.numel for item in prepared]
    numeric = numerical_gradient(
        function,
        [item.detach() for item in prepared],
        epsilon=epsilon,
        output_index=output_index,
    )
    failures: list[str] = []
    for position, (left, right) in enumerate(zip(analytic, numeric)):
        if len(left) != len(right):
            failures.append(
                f"input[{position}]: số phần tử gradient {len(left)} != {len(right)}"
            )
            continue
        for index, (actual, expected) in enumerate(zip(left, right)):
            tolerance = atol + rtol * abs(expected)
            if not math.isfinite(actual) and not math.isfinite(expected):
                continue
            if abs(actual - expected) > tolerance:
                failures.append(
                    f"input[{position}][{index}]: autograd={actual:.10g} "
                    f"sai phân={expected:.10g} sai lệch={abs(actual - expected):.3g} "
                    f"dung sai={tolerance:.3g}"
                )
                if len(failures) >= 12:
                    break
        if len(failures) >= 12:
            break
    if failures:
        message = "Gradient kiểm tra thất bại:\n" + "\n".join(failures)
        if raise_on_failure:
            raise GradientCheckError(message)
        return False
    return True


class _GradcheckModule(_types.ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> bool:
        return gradcheck(*args, **kwargs)


_sys.modules[__name__].__class__ = _GradcheckModule
