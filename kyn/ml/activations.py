"""Hàm kích hoạt cho Kyn ML (Tensor-first, gradient do Autograd đảm nhiệm)."""

from __future__ import annotations

import math
from typing import Callable

from .tensor import Tensor
from .tensor import log_softmax as _log_softmax
from .tensor import softmax as _softmax

__all__ = [
    "linear",
    "sigmoid",
    "relu",
    "leaky_relu",
    "prelu",
    "elu",
    "gelu",
    "silu",
    "swish",
    "tanh",
    "softmax",
    "log_softmax",
    "get_activation",
    "ACTIVATIONS",
    "ACTIVATION_ALIASES",
]

ActivationFn = Callable[[Tensor], Tensor]


def linear(value: Tensor) -> Tensor:
    return value


def sigmoid(value: Tensor) -> Tensor:
    return value.sigmoid()


def relu(value: Tensor) -> Tensor:
    return value.relu()


def leaky_relu(value: Tensor, negative_slope: float = 0.01) -> Tensor:
    slope = float(negative_slope)
    return value._unary(
        lambda a: a if a > 0.0 else a * slope,
        lambda a, g: g if a > 0.0 else g * slope,
        "leaky_relu",
    )


def prelu(value: Tensor, weight: Tensor | float) -> Tensor:
    slope = weight if isinstance(weight, Tensor) else Tensor([float(weight)])
    if slope.numel != 1 and slope.numel != value.shape[-1]:
        raise ValueError("PReLU cần weight vô hướng hoặc đúng số kênh cuối.")
    if slope.numel == 1:
        alpha = float(slope.item())
        return value._unary(
            lambda a: a if a >= 0.0 else a * alpha,
            lambda a, g: g if a >= 0.0 else g * alpha,
            "prelu",
        )
    # weight theo kênh: nhân với view phát sóng ở chiều cuối.
    target = (1,) * (value.ndim - 1) + (slope.shape[0],)
    alpha = slope.reshape(target)
    positive = value > 0.0
    return _where_broadcast(positive, value, value * alpha)


def _where_broadcast(condition: Tensor, left: Tensor, right: Tensor) -> Tensor:
    from .tensor import where

    return where(condition, left, right)


def elu(value: Tensor, alpha: float = 1.0) -> Tensor:
    scale = float(alpha)
    return value._unary(
        lambda a: a if a > 0.0 else scale * (math.exp(a) - 1.0),
        lambda a, g: g if a > 0.0 else g * scale * math.exp(a),
        "elu",
    )


def gelu(value: Tensor, approximate: str = "tanh") -> Tensor:
    if approximate == "tanh":
        return value.gelu()
    if approximate == "none":
        # CDF chuẩn qua erf
        return 0.5 * value * (1.0 + value._unary(
            lambda a: math.erf(a / math.sqrt(2.0)),
            lambda a, g: g * math.sqrt(2.0 / math.pi) * math.exp(-0.5 * a * a),
            "erf",
        ))
    raise ValueError("gelu chỉ hỗ trợ approximate='tanh' hoặc 'none'.")


def silu(value: Tensor) -> Tensor:
    return value.silu()


swish = silu


def tanh(value: Tensor) -> Tensor:
    return value.tanh()


def softmax(value: Tensor, axis: int = -1) -> Tensor:
    return _softmax(value, axis=axis)


def log_softmax(value: Tensor, axis: int = -1) -> Tensor:
    return _log_softmax(value, axis=axis)


ACTIVATIONS: dict[str, ActivationFn] = {
    "linear": linear,
    "sigmoid": sigmoid,
    "relu": relu,
    "leaky_relu": leaky_relu,
    "elu": elu,
    "gelu": gelu,
    "silu": silu,
    "swish": swish,
    "tanh": tanh,
    "softmax": softmax,
    "log_softmax": log_softmax,
}

ACTIVATION_ALIASES: dict[str, str] = {
    "tuyến tính": "linear",
    "tuyen_tinh": "linear",
    "đồng nhất": "linear",
    "dong_nhat": "linear",
    "rò rỉ": "leaky_relu",
    "ro_ri": "leaky_relu",
    "dò rỉ": "leaky_relu",
    "softmax": "softmax",
    "logsoftmax": "log_softmax",
    "log_softmax": "log_softmax",
    "swish": "silu",
    "hàm mịn": "silu",
}


def get_activation(name: str | Callable[[Tensor], Tensor]) -> ActivationFn:
    """Tra cứu hàm kích hoạt theo tên (hỗ trợ bí danh tiếng Việt)."""
    if callable(name):
        return name  # type: ignore[return-value]
    key = str(name).strip().lower()
    key = ACTIVATION_ALIASES.get(key, key)
    if key not in ACTIVATIONS:
        raise ValueError(
            f"Hàm kích hoạt '{name}' không được hỗ trợ. "
            f"Các lựa chọn: {', '.join(sorted(ACTIVATIONS))}."
        )
    return ACTIVATIONS[key]
