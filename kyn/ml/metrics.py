"""Metrics đánh giá mô hình, tính từ Tensor hoặc dãy số thuần."""

from __future__ import annotations

import math
from typing import Any, Sequence

from .tensor import Tensor

__all__ = [
    "accuracy",
    "binary_accuracy",
    "confusion_matrix",
    "precision_recall_f1",
    "precision",
    "recall",
    "f1_score",
    "top_k_accuracy",
    "mse",
    "mae",
    "rmse",
    "r2_score",
    "roc_auc",
    "mean_squared_error",
    "mean_absolute_error",
]


def _flat(value: Any) -> list[float]:
    if isinstance(value, Tensor):
        return [float(v) for v in value._contiguous_data()]
    result: list[float] = []
    for item in value:
        if isinstance(item, (list, tuple)):
            result.extend(_flat(item))
        else:
            result.append(float(item))
    return result


def _labels(value: Any) -> list[int]:
    return [int(v) for v in _flat(value)]


def _target_labels(value: Any) -> list[int]:
    """Nhãn thật; one-hot 2 chiều được rút gọn thành argmax từng hàng."""
    if isinstance(value, Tensor):
        if value.ndim == 2 and value.shape[-1] > 1:
            rows = value.tolist()
            return [max(range(len(row)), key=lambda index: row[index]) for row in rows]
    elif (
        isinstance(value, (list, tuple))
        and value
        and isinstance(value[0], (list, tuple))
        and len(value[0]) > 1
    ):
        return [max(range(len(row)), key=lambda index: row[index]) for row in value]
    return _labels(value)


def _as_labels(prediction: Any, target: Any) -> list[int]:
    if isinstance(prediction, Tensor):
        if prediction.ndim >= 2:
            rows = prediction.reshape(
                prediction.numel // prediction.shape[-1], prediction.shape[-1]
            ).tolist()
            if prediction.shape[-1] == 1:
                # Đầu ra (N, 1): xác suất -> ngưỡng 0.5; logits -> ngưỡng 0.
                values = [row[0] for row in rows]
                if all(0.0 <= value <= 1.0 for value in values):
                    return [1 if value >= 0.5 else 0 for value in values]
                return [1 if value >= 0.0 else 0 for value in values]
            return [max(range(len(row)), key=lambda index: row[index]) for row in rows]
    return [int(v) for v in _flat(prediction)]


def accuracy(prediction: Any, target: Any) -> float:
    predicted = _as_labels(prediction, target)
    actual = _target_labels(target)
    if len(predicted) != len(actual):
        raise ValueError("Số dự đoán và số nhãn phải bằng nhau.")
    if not actual:
        return 0.0
    return sum(1 for p, t in zip(predicted, actual) if int(p) == int(t)) / len(actual)


def binary_accuracy(logits: Any, target: Any, threshold: float = 0.5) -> float:
    if isinstance(logits, Tensor) and logits.ndim >= 2 and logits.shape[-1] > 1:
        rows = logits.reshape(logits.numel // logits.shape[-1], logits.shape[-1]).tolist()
        scores = [row[-1] for row in rows]
    else:
        scores = _flat(logits)
    actual = _target_labels(target)
    if len(scores) != len(actual):
        raise ValueError("Số dự đoán và số nhãn phải bằng nhau.")
    if not actual:
        return 0.0
    return sum(
        1 for score, label in zip(scores, actual) if int(score >= threshold) == int(label)
    ) / len(actual)


def confusion_matrix(
    prediction: Any, target: Any, num_classes: int | None = None
) -> list[list[int]]:
    predicted = _as_labels(prediction, target)
    actual = _target_labels(target)
    if len(predicted) != len(actual):
        raise ValueError("Số dự đoán và số nhãn phải bằng nhau.")
    if num_classes is None:
        values = predicted + actual
        num_classes = (max(values) + 1) if values else 0
    if num_classes <= 0:
        return []
    matrix = [[0] * num_classes for _ in range(num_classes)]
    for p, t in zip(predicted, actual):
        if p < 0 or p >= num_classes or t < 0 or t >= num_classes:
            raise ValueError("Nhãn nằm ngoài num_classes.")
        matrix[t][p] += 1
    return matrix


def precision_recall_f1(
    prediction: Any,
    target: Any,
    *,
    average: str = "macro",
    num_classes: int | None = None,
) -> dict[str, float]:
    predicted = _as_labels(prediction, target)
    actual = _target_labels(target)
    if average not in ("macro", "micro", "weighted", "binary"):
        raise ValueError("average phải là macro/micro/weighted/binary.")
    if num_classes is None:
        values = predicted + actual
        num_classes = (max(values) + 1) if values else 0
    if average == "binary":
        if num_classes != 2:
            raise ValueError("average='binary' chỉ dùng cho 2 lớp.")
        tp = sum(1 for p, t in zip(predicted, actual) if p == 1 and t == 1)
        fp = sum(1 for p, t in zip(predicted, actual) if p == 1 and t == 0)
        fn = sum(1 for p, t in zip(predicted, actual) if p == 0 and t == 1)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return {"precision": prec, "recall": rec, "f1": f1}
    matrix = confusion_matrix(predicted, actual, num_classes)
    per_class = []
    support = []
    for index in range(num_classes):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(num_classes)) - tp
        fn = sum(matrix[index]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class.append((prec, rec, f1))
        support.append(sum(matrix[index]))
    if average == "micro":
        total = sum(support)
        tp_total = sum(matrix[i][i] for i in range(num_classes))
        prec = tp_total / total if total else 0.0
        return {"precision": prec, "recall": prec, "f1": prec}
    if average == "weighted":
        total = sum(support)
        if not total:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        return {
            name: sum(item[position] * support[index] for index, item in enumerate(per_class)) / total
            for position, name in enumerate(("precision", "recall", "f1"))
        }
    return {
        name: sum(item[position] for item in per_class) / num_classes if num_classes else 0.0
        for position, name in enumerate(("precision", "recall", "f1"))
    }


def precision(prediction: Any, target: Any, **kwargs: Any) -> float:
    return precision_recall_f1(prediction, target, **kwargs)["precision"]


def recall(prediction: Any, target: Any, **kwargs: Any) -> float:
    return precision_recall_f1(prediction, target, **kwargs)["recall"]


def f1_score(prediction: Any, target: Any, **kwargs: Any) -> float:
    return precision_recall_f1(prediction, target, **kwargs)["f1"]


def top_k_accuracy(
    logits: Tensor | Sequence[Sequence[float]], target: Any, k: int = 1
) -> float:
    if k <= 0:
        raise ValueError("k phải dương.")
    if isinstance(logits, Tensor):
        if logits.ndim == 1:
            scores = [logits.tolist()]
        elif logits.ndim == 2:
            scores = logits.tolist()
        else:
            raise ValueError("top_k_accuracy cần logits 1D hoặc 2D.")
    else:
        scores = [list(row) if isinstance(row, (list, tuple)) else [row] for row in logits]
    labels = _target_labels(target)
    if len(scores) != len(labels):
        raise ValueError("Số mẫu logits và nhãn phải bằng nhau.")
    if not labels:
        return 0.0
    hits = 0
    for row, label in zip(scores, labels):
        order = sorted(range(len(row)), key=lambda index: row[index], reverse=True)[:k]
        if label in order:
            hits += 1
    return hits / len(labels)


def mse(prediction: Any, target: Any) -> float:
    predicted = _flat(prediction)
    actual = _flat(target)
    if len(predicted) != len(actual):
        raise ValueError("Số phần tử dự đoán và nhãn phải bằng nhau.")
    if not actual:
        return 0.0
    return sum((p - t) ** 2 for p, t in zip(predicted, actual)) / len(actual)


def mae(prediction: Any, target: Any) -> float:
    predicted = _flat(prediction)
    actual = _flat(target)
    if len(predicted) != len(actual):
        raise ValueError("Số phần tử dự đoán và nhãn phải bằng nhau.")
    if not actual:
        return 0.0
    return sum(abs(p - t) for p, t in zip(predicted, actual)) / len(actual)


def rmse(prediction: Any, target: Any) -> float:
    return math.sqrt(mse(prediction, target))


def r2_score(prediction: Any, target: Any) -> float:
    predicted = _flat(prediction)
    actual = _flat(target)
    if len(predicted) != len(actual):
        raise ValueError("Số phần tử dự đoán và nhãn phải bằng nhau.")
    if not actual:
        return 0.0
    mean = sum(actual) / len(actual)
    total = sum((t - mean) ** 2 for t in actual)
    residual = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    if total == 0.0:
        return 1.0 if residual == 0.0 else 0.0
    return 1.0 - residual / total


def roc_auc(scores: Any, target: Any) -> float:
    """AUC nhị phân qua xác suất xếp hạng (Mann–Whitney U)."""
    predicted = _flat(scores)
    labels = _labels(target)
    if len(predicted) != len(labels):
        raise ValueError("Số điểm và nhãn phải bằng nhau.")
    positives = [s for s, y in zip(predicted, labels) if y == 1]
    negatives = [s for s, y in zip(predicted, labels) if y == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


mean_squared_error = mse
mean_absolute_error = mae
