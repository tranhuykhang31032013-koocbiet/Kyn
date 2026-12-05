# -*- coding: utf-8 -*-
"""Các thước đo đánh giá bổ sung cho `kyn.ml` (`kyn/ml/metrics_extra.py`)."""

from __future__ import annotations

import math
from typing import Sequence


def ma_trận_nhầm_lẫn(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int | None = None) -> list[list[int]]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true và y_pred phải cùng độ dài.")
    if not y_true:
        return []
    n_cls = num_classes if num_classes is not None else max(max(y_true), max(y_pred)) + 1
    mat = [[0] * n_cls for _ in range(n_cls)]
    for yt, yp in zip(y_true, y_pred):
        mat[int(yt)][int(yp)] += 1
    return mat


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true và y_pred phải cùng độ dài > 0.")
    mean_y = sum(y_true) / len(y_true)
    ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred))
    ss_tot = sum((yt - mean_y) ** 2 for yt in y_true)
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - (ss_res / ss_tot)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("Hai vector phải cùng độ dài > 0.")
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def top_k_accuracy(y_true: Sequence[int], probs: Sequence[Sequence[float]], k: int = 1) -> float:
    if len(y_true) != len(probs) or not y_true:
        raise ValueError("Dữ liệu đầu vào không hợp lệ.")
    if k <= 0:
        raise ValueError("k phải > 0.")
    hits = 0
    for yt, row in zip(y_true, probs):
        ranked = sorted(range(len(row)), key=lambda i: row[i], reverse=True)[:k]
        if int(yt) in ranked:
            hits += 1
    return hits / len(y_true)


__all__ = ["ma_trận_nhầm_lẫn", "r2_score", "cosine_similarity", "top_k_accuracy"]
