"""Hàm mất mát (Loss) với reduction rõ ràng và ổn định số học."""

from __future__ import annotations

import math
from typing import Any

from .tensor import (
    ShapeError,
    Tensor,
    log_softmax,
    tensor,
    where,
)

__all__ = [
    "Reduction",
    "mse_loss",
    "mae_loss",
    "huber_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "categorical_cross_entropy",
    "cross_entropy",
    "negative_log_likelihood",
    "hinge_loss",
    "kl_divergence",
    "MSELoss",
    "MAELoss",
    "HuberLoss",
    "BCELoss",
    "BCEWithLogitsLoss",
    "CrossEntropyLoss",
    "NLLLoss",
    "HingeLoss",
    "KLDivLoss",
    "get_loss",
]

Reduction = str


def _check_reduction(reduction: str) -> str:
    key = str(reduction).strip().lower()
    aliases = {
        "none": "none",
        "sum": "sum",
        "mean": "mean",
        "trung_bình": "mean",
        "tổng": "sum",
        "không": "none",
    }
    if key not in aliases:
        raise ValueError(
            f"reduction '{reduction}' không hợp lệ; dùng 'none', 'sum' hoặc 'mean'."
        )
    return aliases[key]


def _reduce(value: Tensor, reduction: str) -> Tensor:
    mode = _check_reduction(reduction)
    if mode == "none":
        return value
    if mode == "sum":
        return value.sum()
    return value.mean()


def _same_shape(prediction: Tensor, target: Tensor | Tensor | Any) -> tuple[Tensor, Tensor]:
    if not isinstance(target, Tensor):
        target = tensor(target)
    if prediction.shape != target.shape:
        raise ShapeError(
            f"Shape dự đoán {prediction.shape} khác shape nhãn {target.shape}."
        )
    return prediction, target


def mse_loss(prediction: Tensor, target: Tensor | Any, reduction: str = "mean") -> Tensor:
    prediction, target = _same_shape(prediction, target)
    return _reduce((prediction - target) ** 2, reduction)


def mae_loss(prediction: Tensor, target: Tensor | Any, reduction: str = "mean") -> Tensor:
    prediction, target = _same_shape(prediction, target)
    return _reduce(abs(prediction - target), reduction)


def huber_loss(
    prediction: Tensor,
    target: Tensor | Any,
    reduction: str = "mean",
    delta: float = 1.0,
) -> Tensor:
    if delta <= 0:
        raise ValueError("delta phải dương.")
    prediction, target = _same_shape(prediction, target)
    difference = prediction - target
    absolute = abs(difference)
    quadratic = 0.5 * difference * difference
    linear = delta * (absolute - 0.5 * delta)
    values = where(absolute <= delta, quadratic, linear)
    return _reduce(values, reduction)


def binary_cross_entropy(
    prediction: Tensor,
    target: Tensor | Any,
    reduction: str = "mean",
    eps: float = 1e-12,
) -> Tensor:
    prediction, target = _same_shape(prediction, target)
    clamped = prediction.clip(eps, 1.0 - eps)
    values = -(target * clamped.log() + (1.0 - target) * (1.0 - clamped).log())
    return _reduce(values, reduction)


def binary_cross_entropy_with_logits(
    logits: Tensor,
    target: Tensor | Any,
    reduction: str = "mean",
    pos_weight: Tensor | float | None = None,
) -> Tensor:
    logits, target = _same_shape(logits, target)
    # max(x,0) - x*y + log(1 + exp(-|x|)) ổn định với |x| lớn.
    stable = logits.clip(0.0, math.inf)
    values = stable - logits * target + ((-abs(logits)).exp() + 1.0).log()
    if pos_weight is not None:
        weight = pos_weight if isinstance(pos_weight, Tensor) else tensor(pos_weight)
        weights = 1.0 + (weight - 1.0) * target
        values = values * weights
    return _reduce(values, reduction)


def _prepare_class_targets(
    logits: Tensor,
    target: Tensor | Any,
    num_classes: int,
    ignore_index: int | None = None,
) -> tuple[Tensor, Tensor]:
    if not isinstance(target, Tensor):
        target = tensor(target)
    if target.dtype == "int64":
        if target.ndim != logits.ndim - 1:
            raise ShapeError(
                f"Nhãn lớp có shape {target.shape} không khớp logits {logits.shape}."
            )
        flat = target.reshape(-1)
        values = [
            value
            for value in flat._contiguous_data()
            if ignore_index is None or int(value) != ignore_index
        ]
        if values and (min(values) < 0 or max(values) >= num_classes):
            raise ValueError("Nhãn lớp nằm ngoài phạm vi num_classes.")
        return target, flat
    if target.shape == logits.shape:
        return target, target.reshape(-1, num_classes)
    raise ShapeError(
        "Nhãn cross entropy phải là chỉ số int64 shape logits[:-1] hoặc one-hot cùng shape."
    )


def categorical_cross_entropy(
    logits: Tensor,
    target: Tensor | Any,
    reduction: str = "mean",
    weight: Tensor | None = None,
    ignore_index: int | None = None,
    label_smoothing: float = 0.0,
) -> Tensor:
    if logits.ndim < 2:
        raise ShapeError("categorical_cross_entropy cần logits ít nhất 2 chiều.")
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing phải trong [0, 1).")
    num_classes = logits.shape[-1]
    mode = _check_reduction(reduction)
    target_tensor, flat_target = _prepare_class_targets(
        logits, target, num_classes, ignore_index
    )
    log_probabilities = log_softmax(logits, axis=-1)

    if target_tensor.dtype == "int64":
        batch_size = max(1, logits.numel // num_classes)
        flat_log = log_probabilities.reshape(batch_size, num_classes)
        weights = weight if weight is not None else None
        pieces: list[Tensor] = []
        mask_values: list[float] = []
        rows = [int(v) for v in flat_target._contiguous_data()]
        for row, index in enumerate(rows):
            if ignore_index is not None and index == ignore_index:
                mask_values.append(0.0)
                pieces.append(Tensor([0.0]))
                continue
            log_row = flat_log[row]
            if label_smoothing:
                smooth = log_row.mean() * label_smoothing
                piece = -((1.0 - label_smoothing) * log_row[index] + smooth)
            else:
                piece = -log_row[index]
            if weights is not None:
                piece = piece * weights[index]
            mask_values.append(1.0)
            pieces.append(piece)
        values = _stack_scalars(pieces)
        if mask_values and any(v == 0.0 for v in mask_values):
            mask = Tensor(mask_values)
            values = values * mask
            if mode == "mean":
                count = sum(mask_values)
                return values.sum() / count if count else values.sum()
        return _reduce(values, mode)

    # One-hot / phân phối mềm
    if ignore_index is not None:
        raise ValueError("ignore_index chỉ dùng với nhãn int64.")
    values = -(target_tensor * log_probabilities)
    if label_smoothing:
        smooth = -log_probabilities.mean(axis=-1, keepdims=True)
        values = (1.0 - label_smoothing) * values + label_smoothing * smooth
    if weight is not None:
        values = values * weight
    values = values.sum(axis=-1)
    return _reduce(values, reduction)


def _stack_scalars(values: list[Tensor]) -> Tensor:
    from .tensor import stack

    if not values:
        return Tensor([0.0])
    return stack([value.reshape(1) for value in values], axis=0)


def cross_entropy(
    logits: Tensor,
    target: Tensor | Any,
    reduction: str = "mean",
    weight: Tensor | None = None,
    ignore_index: int | None = None,
    label_smoothing: float = 0.0,
) -> Tensor:
    return categorical_cross_entropy(
        logits,
        target,
        reduction=reduction,
        weight=weight,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def negative_log_likelihood(
    log_probabilities: Tensor,
    target: Tensor | Any,
    reduction: str = "mean",
    weight: Tensor | None = None,
    ignore_index: int | None = None,
) -> Tensor:
    if log_probabilities.ndim < 2:
        raise ShapeError("negative_log_likelihood cần log-probabilities ít nhất 2 chiều.")
    if not isinstance(target, Tensor):
        target = tensor(target)
    if target.dtype != "int64":
        raise TypeError("NLL cần nhãn int64.")
    if target.shape != log_probabilities.shape[:-1]:
        raise ShapeError("Shape nhãn NLL không khớp.")
    num_classes = log_probabilities.shape[-1]
    mode = _check_reduction(reduction)
    flat_log = log_probabilities.reshape(-1, num_classes)
    rows = [int(v) for v in target.reshape(-1)._contiguous_data()]
    pieces: list[Tensor] = []
    mask: list[float] = []
    for row, index in enumerate(rows):
        if ignore_index is not None and index == ignore_index:
            pieces.append(Tensor([0.0]))
            mask.append(0.0)
            continue
        if index < 0 or index >= num_classes:
            raise ValueError(f"Nhãn NLL {index} nằm ngoài phạm vi num_classes.")
        piece = -flat_log[row][index]
        if weight is not None:
            piece = piece * weight[index]
        pieces.append(piece)
        mask.append(1.0)
    values = _stack_scalars(pieces)
    if any(v == 0.0 for v in mask) and mode == "mean":
        count = sum(mask)
        return (values * Tensor(mask)).sum() / count if count else values.sum()
    if any(v == 0.0 for v in mask):
        values = values * Tensor(mask)
    return _reduce(values, mode)


def hinge_loss(
    prediction: Tensor,
    target: Tensor | Any,
    reduction: str = "mean",
    margin: float = 1.0,
) -> Tensor:
    prediction, target = _same_shape(prediction, target)
    if margin <= 0:
        raise ValueError("margin phải dương.")
    values = (margin - target * prediction).relu()
    return _reduce(values, reduction)


def kl_divergence(
    input_log_probabilities: Tensor,
    target_probabilities: Tensor | Any,
    reduction: str = "mean",
    eps: float = 1e-12,
) -> Tensor:
    input_log_probabilities, target_probabilities = _same_shape(
        input_log_probabilities, target_probabilities
    )
    safe_target = target_probabilities.clip(eps, 1.0)
    values = safe_target * (safe_target.log() - input_log_probabilities)
    mode = _check_reduction(reduction)
    if mode == "mean":
        # PyTorch `batchmean`: chia theo batch, không chia theo số phần tử.
        batch = input_log_probabilities.shape[0] if input_log_probabilities.ndim else 1
        return values.sum() / max(batch, 1)
    return _reduce(values, mode)


# ─────────────────────────────────────────────────────────────────────────────
# Module wrappers
# ─────────────────────────────────────────────────────────────────────────────


class _Loss:
    def __init__(self, reduction: str = "mean") -> None:
        self.reduction = _check_reduction(reduction)

    def __call__(self, prediction: Tensor, target: Any) -> Tensor:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(reduction={self.reduction!r})"


class MSELoss(_Loss):
    def __call__(self, prediction: Tensor, target: Any) -> Tensor:
        return mse_loss(prediction, target, self.reduction)


class MAELoss(_Loss):
    def __call__(self, prediction: Tensor, target: Any) -> Tensor:
        return mae_loss(prediction, target, self.reduction)


class HuberLoss(_Loss):
    def __init__(self, reduction: str = "mean", delta: float = 1.0) -> None:
        super().__init__(reduction)
        self.delta = float(delta)

    def __call__(self, prediction: Tensor, target: Any) -> Tensor:
        return huber_loss(prediction, target, self.reduction, self.delta)


class BCELoss(_Loss):
    def __call__(self, prediction: Tensor, target: Any) -> Tensor:
        return binary_cross_entropy(prediction, target, self.reduction)


class BCEWithLogitsLoss(_Loss):
    def __init__(
        self, reduction: str = "mean", pos_weight: Tensor | float | None = None
    ) -> None:
        super().__init__(reduction)
        self.pos_weight = pos_weight

    def __call__(self, logits: Tensor, target: Any) -> Tensor:
        return binary_cross_entropy_with_logits(
            logits, target, self.reduction, pos_weight=self.pos_weight
        )


class CrossEntropyLoss(_Loss):
    def __init__(
        self,
        reduction: str = "mean",
        weight: Tensor | None = None,
        ignore_index: int | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index
        self.label_smoothing = float(label_smoothing)

    def __call__(self, logits: Tensor, target: Any) -> Tensor:
        return cross_entropy(
            logits,
            target,
            reduction=self.reduction,
            weight=self.weight,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


class NLLLoss(_Loss):
    def __init__(
        self,
        reduction: str = "mean",
        weight: Tensor | None = None,
        ignore_index: int | None = None,
    ) -> None:
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index

    def __call__(self, log_probabilities: Tensor, target: Any) -> Tensor:
        return negative_log_likelihood(
            log_probabilities,
            target,
            reduction=self.reduction,
            weight=self.weight,
            ignore_index=self.ignore_index,
        )


class HingeLoss(_Loss):
    def __init__(self, reduction: str = "mean", margin: float = 1.0) -> None:
        super().__init__(reduction)
        self.margin = float(margin)

    def __call__(self, prediction: Tensor, target: Any) -> Tensor:
        return hinge_loss(prediction, target, self.reduction, self.margin)


class KLDivLoss(_Loss):
    def __call__(self, input_log_probabilities: Tensor, target: Any) -> Tensor:
        return kl_divergence(input_log_probabilities, target, self.reduction)


LOSSES = {
    "mse": MSELoss,
    "mae": MAELoss,
    "huber": HuberLoss,
    "bce": BCELoss,
    "bce_logits": BCEWithLogitsLoss,
    "cross_entropy": CrossEntropyLoss,
    "nll": NLLLoss,
    "hinge": HingeLoss,
    "kl": KLDivLoss,
}


def get_loss(name: str, **kwargs: Any) -> Any:
    key = str(name).strip().lower()
    aliases = {
        "mse_loss": "mse",
        "mae_loss": "mae",
        "categorical_cross_entropy": "cross_entropy",
        "crossentropy": "cross_entropy",
        "ce": "cross_entropy",
        "bcewithlogits": "bce_logits",
    }
    key = aliases.get(key, key)
    if key not in LOSSES:
        raise ValueError(
            f"Loss '{name}' không được hỗ trợ. Các lựa chọn: {', '.join(sorted(LOSSES))}."
        )
    return LOSSES[key](**kwargs)
