"""Optimizer Engine: SGD, Momentum, Nesterov, AdaGrad, RMSprop, Adam, AdamW.

Công thức bám sát tài liệu gốc; trạng thái optimizer có thể lưu/nạp để tiếp tục
huấn luyện. Mọi cập nhật chạy trong ``no_grad`` và không tạo đồ thị mới.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Iterator, Sequence

from .tensor import Tensor, no_grad

__all__ = [
    "Optimizer",
    "SGD",
    "AdaGrad",
    "RMSprop",
    "Adam",
    "AdamW",
    "clip_grad_norm_",
    "clip_grad_value_",
    "LRScheduler",
    "StepLR",
    "ExponentialLR",
    "CosineAnnealingLR",
    "LinearLR",
    "LambdaLR",
    "ReduceLROnPlateau",
    "build_optimizer",
    "OPTIMIZERS",
]


def _as_params(params: Iterable[Tensor] | Iterable[dict[str, Any]] | Tensor) -> list[dict[str, Any]]:
    if isinstance(params, Tensor):
        items: list[Any] = [params]
    else:
        items = list(params)
    if not items:
        raise ValueError("Optimizer cần ít nhất một tham số.")
    if isinstance(items[0], dict):
        result = []
        for group in items:  # type: ignore[assignment]
            if "params" not in group:
                raise ValueError("Param group cần khóa 'params'.")
            result.append(dict(group))
        return result
    for value in items:
        if not isinstance(value, Tensor):
            raise TypeError("Tham số optimizer phải là Tensor.")
    return [{"params": items}]


class Optimizer:
    kind = "base"

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, Any]],
        defaults: dict[str, Any],
    ) -> None:
        self.param_groups = _as_params(params)
        for group in self.param_groups:
            for key, value in defaults.items():
                group.setdefault(key, value)
            group["params"] = [p for p in group["params"] if isinstance(p, Tensor)]
        self.state: dict[int, dict[str, Any]] = {}
        self._index: dict[int, int] = {}
        counter = 0
        for group in self.param_groups:
            for parameter in group["params"]:
                self._index[id(parameter)] = counter
                counter += 1

    def _all_params(self) -> Iterator[tuple[int, Tensor, dict[str, Any]]]:
        for group in self.param_groups:
            for parameter in group["params"]:
                yield self._index[id(parameter)], parameter, group

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, parameter, _ in self._all_params():
            parameter.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        groups = []
        for group in self.param_groups:
            saved = {
                key: _encode_state_value(value)
                for key, value in group.items()
                if key != "params"
            }
            saved["params"] = [self._index[id(p)] for p in group["params"]]
            groups.append(saved)
        return {
            "kind": self.kind,
            "step_count": int(getattr(self, "_step_count", 0)),
            "param_groups": groups,
            "state": {
                str(index): {
                    key: _encode_state_value(value)
                    for key, value in payload.items()
                }
                for index, payload in self.state.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or state.get("kind") != self.kind:
            raise ValueError(
                f"Optimizer state không khớp loại '{self.kind}'."
            )
        groups = state.get("param_groups", [])
        if len(groups) != len(self.param_groups):
            raise ValueError("Số param group trong checkpoint không khớp.")
        for group, saved in zip(self.param_groups, groups):
            for key, value in saved.items():
                if key == "params":
                    continue
                group[key] = _decode_state_value(value)
        if "step_count" in state:
            self._step_count = int(state["step_count"])
        restored: dict[int, dict[str, Any]] = {}
        for index_text, payload in state.get("state", {}).items():
            index = int(index_text)
            restored[index] = {
                key: _decode_state_value(value) for key, value in payload.items()
            }
        self.state = restored

    def _update(self, parameter: Tensor, data: Tensor) -> None:
        with no_grad():
            parameter.copy_(data)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(lr={self.param_groups[0]['lr']})"


class SGD(Optimizer):
    """Stochastic Gradient Descent với Momentum/Nesterov tùy chọn."""

    kind = "sgd"

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        if lr < 0:
            raise ValueError("lr không được âm.")
        if momentum < 0:
            raise ValueError("momentum không được âm.")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov cần momentum > 0 và dampening = 0.")
        super().__init__(
            params,
            {
                "lr": float(lr),
                "momentum": float(momentum),
                "dampening": float(dampening),
                "weight_decay": float(weight_decay),
                "nesterov": bool(nesterov),
            },
        )

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            loss = closure()
        with no_grad():
            for index, parameter, group in self._all_params():
                if parameter.grad is None:
                    continue
                gradient = list(parameter.grad._contiguous_data())
                if group["weight_decay"]:
                    gradient = [
                        g + group["weight_decay"] * p
                        for g, p in zip(gradient, parameter._contiguous_data())
                    ]
                if group["momentum"]:
                    payload = self.state.setdefault(index, {"momentum_buffer": Tensor([0.0] * parameter.numel, shape=parameter.shape)})
                    buffer = payload["momentum_buffer"]
                    if buffer.shape != parameter.shape:
                        buffer = Tensor([0.0] * parameter.numel, shape=parameter.shape)
                        payload["momentum_buffer"] = buffer
                    previous = buffer._contiguous_data()
                    updated = [
                        group["momentum"] * v + (1.0 - group["dampening"]) * g
                        if group["dampening"]
                        else group["momentum"] * v + g
                        for v, g in zip(previous, gradient)
                    ]
                    buffer._data = updated
                    if group["nesterov"]:
                        gradient = [
                            g + group["momentum"] * v for g, v in zip(gradient, updated)
                        ]
                    else:
                        gradient = updated
                lr = group["lr"]
                parameter._data = [
                    p - lr * g for p, g in zip(parameter._contiguous_data(), gradient)
                ]
                parameter._shape = parameter.shape
                parameter._strides = _contiguous_strides(parameter.shape)
                parameter._offset = 0
        return loss


def _encode_state_value(value: Any) -> Any:
    if isinstance(value, Tensor):
        return {
            "__kyn_tensor__": True,
            "shape": list(value.shape),
            "dtype": value.dtype,
            "data": value.tolist(),
        }
    return value


def _decode_state_value(value: Any) -> Any:
    if isinstance(value, dict) and value.get("__kyn_tensor__"):
        return Tensor(
            value["data"],
            shape=tuple(int(v) for v in value["shape"]),
            dtype=str(value.get("dtype", "float64")),
        )
    return value


def _contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides = [0] * len(shape)
    stride = 1
    for index in range(len(shape) - 1, -1, -1):
        strides[index] = stride
        stride *= shape[index]
    return tuple(strides)


class AdaGrad(Optimizer):
    kind = "adagrad"

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        lr_decay: float = 0.0,
        weight_decay: float = 0.0,
        eps: float = 1e-10,
        initial_accumulator_value: float = 0.0,
    ) -> None:
        if lr < 0 or lr_decay < 0 or eps < 0:
            raise ValueError("lr/lr_decay/eps không được âm.")
        super().__init__(
            params,
            {
                "lr": float(lr),
                "lr_decay": float(lr_decay),
                "weight_decay": float(weight_decay),
                "eps": float(eps),
                "initial_accumulator_value": float(initial_accumulator_value),
            },
        )
        self._step_count = 0

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = closure() if closure is not None else None
        self._step_count += 1
        with no_grad():
            for index, parameter, group in self._all_params():
                if parameter.grad is None:
                    continue
                state = self.state.setdefault(
                    index,
                    {
                        "sum": Tensor(
                            [group["initial_accumulator_value"]] * parameter.numel,
                            shape=parameter.shape,
                        )
                    },
                )
                if state["sum"].shape != parameter.shape:
                    raise ValueError("Trạng thái AdaGrad không khớp shape tham số.")
                gradient = list(parameter.grad._contiguous_data())
                if group["weight_decay"]:
                    gradient = [
                        g + group["weight_decay"] * p
                        for g, p in zip(gradient, parameter._contiguous_data())
                    ]
                accumulated = state["sum"]._contiguous_data()
                updated = [s + g * g for s, g in zip(accumulated, gradient)]
                state["sum"]._data = updated
                effective_lr = group["lr"] / (1.0 + (self._step_count - 1) * group["lr_decay"])
                parameter._data = [
                    p - effective_lr * g / (math.sqrt(s) + group["eps"])
                    for p, g, s in zip(parameter._contiguous_data(), gradient, updated)
                ]
                parameter._strides = _contiguous_strides(parameter.shape)
                parameter._offset = 0
        return loss


class RMSprop(Optimizer):
    kind = "rmsprop"

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        alpha: float = 0.99,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        centered: bool = False,
    ) -> None:
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha phải trong [0, 1).")
        super().__init__(
            params,
            {
                "lr": float(lr),
                "alpha": float(alpha),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
                "momentum": float(momentum),
                "centered": bool(centered),
            },
        )

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = closure() if closure is not None else None
        with no_grad():
            for index, parameter, group in self._all_params():
                if parameter.grad is None:
                    continue
                state = self.state.setdefault(
                    index,
                    {
                        "square_avg": Tensor([0.0] * parameter.numel, shape=parameter.shape),
                        "momentum_buffer": Tensor([0.0] * parameter.numel, shape=parameter.shape),
                        "grad_avg": Tensor([0.0] * parameter.numel, shape=parameter.shape),
                    },
                )
                for key in ("square_avg", "momentum_buffer", "grad_avg"):
                    if state[key].shape != parameter.shape:
                        state[key] = Tensor([0.0] * parameter.numel, shape=parameter.shape)
                gradient = list(parameter.grad._contiguous_data())
                if group["weight_decay"]:
                    gradient = [
                        g + group["weight_decay"] * p
                        for g, p in zip(gradient, parameter._contiguous_data())
                    ]
                square = state["square_avg"]._contiguous_data()
                updated = [
                    group["alpha"] * s + (1.0 - group["alpha"]) * g * g
                    for s, g in zip(square, gradient)
                ]
                state["square_avg"]._data = updated
                if group["centered"]:
                    average = state["grad_avg"]._contiguous_data()
                    new_average = [
                        group["alpha"] * a + (1.0 - group["alpha"]) * g
                        for a, g in zip(average, gradient)
                    ]
                    state["grad_avg"]._data = new_average
                    denominator = [
                        math.sqrt(max(s - a * a, 0.0)) + group["eps"]
                        for s, a in zip(updated, new_average)
                    ]
                else:
                    denominator = [math.sqrt(s) + group["eps"] for s in updated]
                values = [g / d for g, d in zip(gradient, denominator)]
                if group["momentum"]:
                    buffer = state["momentum_buffer"]._contiguous_data()
                    values = [
                        group["momentum"] * b + v for b, v in zip(buffer, values)
                    ]
                    state["momentum_buffer"]._data = values
                parameter._data = [
                    p - group["lr"] * v
                    for p, v in zip(parameter._contiguous_data(), values)
                ]
                parameter._strides = _contiguous_strides(parameter.shape)
                parameter._offset = 0
        return loss


class Adam(Optimizer):
    """Adam; ``decoupled_weight_decay=True`` cho AdamW."""

    kind = "adam"

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        decoupled_weight_decay: bool = False,
    ) -> None:
        beta1, beta2 = betas
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("betas phải trong [0, 1).")
        if eps < 0:
            raise ValueError("eps không được âm.")
        super().__init__(
            params,
            {
                "lr": float(lr),
                "beta1": float(beta1),
                "beta2": float(beta2),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
                "amsgrad": bool(amsgrad),
                "decoupled_weight_decay": bool(decoupled_weight_decay),
            },
        )
        self._step_count = 0
        self.kind = "adamw" if decoupled_weight_decay else "adam"

    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = closure() if closure is not None else None
        self._step_count += 1
        with no_grad():
            for index, parameter, group in self._all_params():
                if parameter.grad is None:
                    continue
                state = self.state.setdefault(
                    index,
                    {
                        "step": 0,
                        "exp_avg": Tensor([0.0] * parameter.numel, shape=parameter.shape),
                        "exp_avg_sq": Tensor([0.0] * parameter.numel, shape=parameter.shape),
                        "max_exp_avg_sq": Tensor([0.0] * parameter.numel, shape=parameter.shape),
                    },
                )
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if state[key].shape != parameter.shape:
                        state[key] = Tensor([0.0] * parameter.numel, shape=parameter.shape)
                state["step"] = int(state.get("step", 0)) + 1
                step = state["step"]
                beta1, beta2 = group["beta1"], group["beta2"]
                gradient = list(parameter.grad._contiguous_data())
                if group["weight_decay"]:
                    if group["decoupled_weight_decay"]:
                        parameter._data = [
                            p * (1.0 - group["lr"] * group["weight_decay"])
                            for p in parameter._contiguous_data()
                        ]
                    else:
                        gradient = [
                            g + group["weight_decay"] * p
                            for g, p in zip(gradient, parameter._contiguous_data())
                        ]
                first = state["exp_avg"]._contiguous_data()
                second = state["exp_avg_sq"]._contiguous_data()
                new_first = [beta1 * m + (1.0 - beta1) * g for m, g in zip(first, gradient)]
                new_second = [beta2 * v + (1.0 - beta2) * g * g for v, g in zip(second, gradient)]
                state["exp_avg"]._data = new_first
                state["exp_avg_sq"]._data = new_second
                bias1 = 1.0 - beta1**step
                bias2 = 1.0 - beta2**step
                denominator = new_second
                if group["amsgrad"]:
                    maximum = state["max_exp_avg_sq"]._contiguous_data()
                    updated_max = [max(a, b) for a, b in zip(maximum, new_second)]
                    state["max_exp_avg_sq"]._data = updated_max
                    denominator = updated_max
                parameter._data = [
                    p - group["lr"] * (m / bias1) / (math.sqrt(v / bias2) + group["eps"])
                    for p, m, v in zip(parameter._contiguous_data(), new_first, denominator)
                ]
                parameter._strides = _contiguous_strides(parameter.shape)
                parameter._offset = 0
        return loss


class AdamW(Adam):
    kind = "adamw"

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        amsgrad: bool = False,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
            decoupled_weight_decay=True,
        )
        self.kind = "adamw"


OPTIMIZERS = {
    "sgd": SGD,
    "adagrad": AdaGrad,
    "rmsprop": RMSprop,
    "adam": Adam,
    "adamw": AdamW,
}


def build_optimizer(name: str, params: Iterable[Tensor], **kwargs: Any) -> Optimizer:
    key = str(name).strip().lower()
    aliases = {"gradient_descent": "sgd", "gd": "sgd", "momentum": "sgd"}
    key = aliases.get(key, key)
    if key not in OPTIMIZERS:
        raise ValueError(
            f"Optimizer '{name}' không được hỗ trợ. Các lựa chọn: {', '.join(sorted(OPTIMIZERS))}."
        )
    return OPTIMIZERS[key](params, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Gradient clipping
# ─────────────────────────────────────────────────────────────────────────────


def clip_grad_norm_(
    parameters: Iterable[Tensor],
    max_norm: float,
    norm_type: float = 2.0,
) -> float:
    params = [p for p in parameters if isinstance(p, Tensor) and p.grad is not None]
    if not params:
        return 0.0
    if max_norm <= 0:
        raise ValueError("max_norm phải dương.")
    if norm_type <= 0:
        raise ValueError("norm_type phải dương.")
    if math.isinf(norm_type):
        values = [abs(v) for p in params for v in p.grad._contiguous_data()]
        if not values:
            return 0.0
        total = max(values)
        scale = max_norm / (total + 1e-12)
        if scale < 1.0:
            with no_grad():
                for parameter in params:
                    parameter.grad._data = [
                        v * scale for v in parameter.grad._contiguous_data()
                    ]
        return float(total)
    total = 0.0
    for parameter in params:
        for value in parameter.grad._contiguous_data():
            total += abs(value) ** norm_type
    total = total ** (1.0 / norm_type)
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        with no_grad():
            for parameter in params:
                parameter.grad._data = [
                    v * scale for v in parameter.grad._contiguous_data()
                ]
    return float(total)


def clip_grad_value_(parameters: Iterable[Tensor], clip_value: float) -> None:
    if clip_value <= 0:
        raise ValueError("clip_value phải dương.")
    with no_grad():
        for parameter in parameters:
            if isinstance(parameter, Tensor) and parameter.grad is not None:
                parameter.grad._data = [
                    max(-clip_value, min(clip_value, v))
                    for v in parameter.grad._contiguous_data()
                ]


# ─────────────────────────────────────────────────────────────────────────────
# Learning-rate schedulers
# ─────────────────────────────────────────────────────────────────────────────


class LRScheduler:
    def __init__(self, optimizer: Optimizer, last_epoch: int = -1) -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError("Scheduler cần một Optimizer.")
        self.optimizer = optimizer
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.last_epoch = int(last_epoch)
        self.step()

    def get_lr(self) -> list[float]:
        raise NotImplementedError

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def step(self, metric: float | None = None) -> list[float]:
        self.last_epoch += 1
        values = self.get_lr()
        for group, value in zip(self.optimizer.param_groups, values):
            group["lr"] = float(value)
        return values

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "last_epoch": self.last_epoch,
            "base_lrs": list(self.base_lrs),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.last_epoch = int(state.get("last_epoch", self.last_epoch))
        self.base_lrs = [float(v) for v in state.get("base_lrs", self.base_lrs)]
        # Khôi phục đúng LR tại epoch đã lưu, không tăng last_epoch thêm lần nữa.
        values = self.get_lr()
        for group, value in zip(self.optimizer.param_groups, values):
            group["lr"] = float(value)


class StepLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1, last_epoch: int = -1) -> None:
        if step_size <= 0:
            raise ValueError("step_size phải dương.")
        self.step_size = int(step_size)
        self.gamma = float(gamma)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        factor = self.gamma ** (self.last_epoch // self.step_size)
        return [base * factor for base in self.base_lrs]


class ExponentialLR(LRScheduler):
    def __init__(self, optimizer: Optimizer, gamma: float, last_epoch: int = -1) -> None:
        if gamma <= 0:
            raise ValueError("gamma phải dương.")
        self.gamma = float(gamma)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        return [base * self.gamma**self.last_epoch for base in self.base_lrs]


class CosineAnnealingLR(LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        T_max: int,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        if T_max <= 0:
            raise ValueError("T_max phải dương.")
        self.T_max = int(T_max)
        self.eta_min = float(eta_min)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        progress = self.last_epoch % (2 * self.T_max)
        if progress > self.T_max:
            progress = 2 * self.T_max - progress
        factor = 0.5 * (1.0 + math.cos(math.pi * progress / self.T_max))
        return [self.eta_min + (base - self.eta_min) * factor for base in self.base_lrs]


class LinearLR(LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        start_factor: float = 0.1,
        end_factor: float = 1.0,
        total_iters: int = 5,
        last_epoch: int = -1,
    ) -> None:
        if not 0.0 < start_factor <= 1.0 or not 0.0 < end_factor <= 1.0:
            raise ValueError("start_factor/end_factor phải trong (0, 1].")
        if total_iters <= 0:
            raise ValueError("total_iters phải dương.")
        self.start_factor = float(start_factor)
        self.end_factor = float(end_factor)
        self.total_iters = int(total_iters)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        progress = min(self.last_epoch / self.total_iters, 1.0)
        factor = self.start_factor + (self.end_factor - self.start_factor) * progress
        return [base * factor for base in self.base_lrs]


class LambdaLR(LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        lr_lambda: Callable[[int], float] | Sequence[Callable[[int], float]],
        last_epoch: int = -1,
    ) -> None:
        self.lr_lambdas = (
            [lr_lambda] * len(optimizer.param_groups)
            if callable(lr_lambda)
            else list(lr_lambda)
        )
        if len(self.lr_lambdas) != len(optimizer.param_groups):
            raise ValueError("Số lr_lambda phải bằng số param group.")
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        return [
            base * function(self.last_epoch)
            for base, function in zip(self.base_lrs, self.lr_lambdas)
        ]


class ReduceLROnPlateau:
    def __init__(
        self,
        optimizer: Optimizer,
        mode: str = "min",
        factor: float = 0.1,
        patience: int = 10,
        min_lr: float = 0.0,
        threshold: float = 1e-4,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode phải là 'min' hoặc 'max'.")
        if not 0.0 < factor < 1.0:
            raise ValueError("factor phải trong (0, 1).")
        self.optimizer = optimizer
        self.mode = mode
        self.factor = float(factor)
        if patience < 0:
            raise ValueError("patience không được âm.")
        if min_lr < 0:
            raise ValueError("min_lr không được âm.")
        self.patience = int(patience)
        self.min_lr = float(min_lr)
        self.threshold = float(threshold)
        self.best = math.inf if mode == "min" else -math.inf
        self.num_bad_epochs = 0
        self.last_epoch = 0
        self.cooldown_counter = 0

    def step(self, metric: float) -> list[float]:
        if metric is None:
            raise ValueError("ReduceLROnPlateau cần metric.")
        self.last_epoch += 1
        improved = (
            metric < self.best - self.threshold
            if self.mode == "min"
            else metric > self.best + self.threshold
        )
        if improved:
            self.best = float(metric)
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        if self.num_bad_epochs > self.patience and self.cooldown_counter == 0:
            for group in self.optimizer.param_groups:
                group["lr"] = max(self.min_lr, group["lr"] * self.factor)
            self.num_bad_epochs = 0
            self.cooldown_counter = 0
        return self.get_last_lr()

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "best": self.best,
            "num_bad_epochs": self.num_bad_epochs,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best = float(state.get("best", self.best))
        self.num_bad_epochs = int(state.get("num_bad_epochs", 0))
        self.last_epoch = int(state.get("last_epoch", 0))
