"""Machine Learning cổ điển: hồi quy, phân loại, cây, rừng, K-Means, PCA.

Tất cả thuật toán có API thống nhất ``fit`` / ``predict`` / ``evaluate``,
lưu/nạp JSON an toàn và không phụ thuộc NumPy.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import tempfile
from typing import Any, Sequence

from .metrics import accuracy, mse, r2_score
from .random import Generator, default_generator

__all__ = [
    "BaseEstimator",
    "LinearRegression",
    "LogisticRegression",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "GaussianNB",
    "DecisionTreeClassifier",
    "RandomForestClassifier",
    "KMeans",
    "PCA",
]


def _as_rows(value: Any) -> list[list[float]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    rows = [list(row) if isinstance(row, (list, tuple)) else [row] for row in value]
    if not rows:
        return []
    width = len(rows[0])
    if width == 0:
        raise ValueError("Mỗi mẫu phải có ít nhất một đặc trưng.")
    if any(len(row) != width for row in rows):
        raise ValueError("Dữ liệu phải là bảng chữ nhật.")
    return [[float(v) for v in row] for row in rows]


def _as_labels(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    result = []
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) == 1:
            result.append(item[0])
        elif isinstance(item, float) and item.is_integer():
            result.append(int(item))
        else:
            result.append(item)
    return result


def _unique(values: Sequence[Any]) -> list[Any]:
    seen = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


class BaseEstimator:
    """Lớp cơ sở: tham số, state_dict, lưu/nạp JSON nguyên tử."""

    format_version = 1

    def get_params(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if not key.endswith("_") and not key.startswith("_")
        }

    def set_params(self, **params: Any) -> "BaseEstimator":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Tham số '{key}' không tồn tại trên {type(self).__name__}.")
            setattr(self, key, value)
        return self

    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def load_state_dict(self, state: dict[str, Any]) -> None:
        raise NotImplementedError

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        target = pathlib.Path(path)
        payload = {
            "format": "kyn-sklearn",
            "format_version": self.format_version,
            "estimator": type(self).__name__,
            "state": self.state_dict(),
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except BaseException:  # noqa: E002  (cleanup file tam roi raise lai)
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return target

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "BaseEstimator":
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != "kyn-sklearn":
            raise ValueError("Tệp model không phải định dạng kyn-sklearn.")
        if data.get("estimator") not in _ESTIMATORS:
            raise ValueError(f"Estimator không hỗ trợ: {data.get('estimator')!r}.")
        estimator = _ESTIMATORS[data["estimator"]]()
        estimator.load_state_dict(data.get("state", {}))
        return estimator

    def fit(self, X: Any, y: Any) -> "BaseEstimator":
        raise NotImplementedError

    def predict(self, X: Any) -> list[Any]:
        raise NotImplementedError

    def evaluate(self, X: Any, y: Any) -> dict[str, float]:
        predicted = self.predict(X)
        return {"accuracy": accuracy(predicted, y)}

    def score(self, X: Any, y: Any) -> float:
        return self.evaluate(X, y)["accuracy"]


# ─────────────────────────────────────────────────────────────────────────────
# Đại số tuyến tính nhỏ
# ─────────────────────────────────────────────────────────────────────────────


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    n = len(matrix)
    augmented = [list(map(float, matrix[i])) + [float(vector[i])] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Hệ suy biến; hãy tăng ridge hoặc giảm số đặc trưng.")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            augmented[row] = [
                a - factor * b for a, b in zip(augmented[row], augmented[column])
            ]
    return [augmented[i][n] for i in range(n)]


def _inverse(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    augmented = [
        list(map(float, matrix[i])) + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Ma trận suy biến.")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    a - factor * b for a, b in zip(augmented[row], augmented[column])
                ]
    return [row[n:] for row in augmented]


def _jacobi_eigen(matrix: list[list[float]], max_iter: int = 200, tol: float = 1e-12) -> tuple[list[float], list[list[float]]]:
    """Phân rã eigen cho ma trận đối xứng bằng phép quay Jacobi."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    vectors = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_iter):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < tol:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = vectors[k][p], vectors[k][q]
                    vectors[k][p] = c * vkp - s * vkq
                    vectors[k][q] = s * vkp + c * vkq
    return [a[i][i] for i in range(n)], vectors


# ─────────────────────────────────────────────────────────────────────────────
# Hồi quy
# ─────────────────────────────────────────────────────────────────────────────


class LinearRegression(BaseEstimator):
    def __init__(self, fit_intercept: bool = True, ridge: float = 0.0) -> None:
        if ridge < 0:
            raise ValueError("ridge không được âm.")
        self.fit_intercept = bool(fit_intercept)
        self.ridge = float(ridge)
        self.coef_: list[list[float]] = []
        self.intercept_: list[float] = []
        self.n_features_: int = 0
        self.n_outputs_: int = 1

    def fit(self, X: Any, y: Any) -> "LinearRegression":
        rows = _as_rows(X)
        targets = _as_rows(y)
        if len(rows) != len(targets):
            raise ValueError("Số mẫu X và y phải bằng nhau.")
        if not rows:
            raise ValueError("Không thể fit trên dữ liệu rỗng.")
        self.n_features_ = len(rows[0])
        self.n_outputs_ = len(targets[0])
        design = [[1.0] + row for row in rows] if self.fit_intercept else rows
        width = len(design[0])
        gram = [[0.0] * width for _ in range(width)]
        right = [[0.0] * self.n_outputs_ for _ in range(width)]
        for row, target in zip(design, targets):
            for i in range(width):
                for j in range(width):
                    gram[i][j] += row[i] * row[j]
                for k in range(self.n_outputs_):
                    right[i][k] += row[i] * target[k]
        for i in range(width):
            gram[i][i] += self.ridge
        inverse = _inverse(gram)
        coefficients = [
            [sum(inverse[i][j] * right[j][k] for j in range(width)) for k in range(self.n_outputs_)]
            for i in range(width)
        ]
        if self.fit_intercept:
            self.intercept_ = [coefficients[0][k] for k in range(self.n_outputs_)]
            self.coef_ = [
                [coefficients[i + 1][k] for k in range(self.n_outputs_)]
                for i in range(self.n_features_)
            ]
        else:
            self.intercept_ = [0.0] * self.n_outputs_
            self.coef_ = coefficients
        return self

    def predict(self, X: Any) -> list[Any]:
        rows = _as_rows(X)
        if rows and len(rows[0]) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        result = []
        for row in rows:
            values = []
            for k in range(self.n_outputs_):
                total = self.intercept_[k]
                total += sum(row[i] * self.coef_[i][k] for i in range(self.n_features_))
                values.append(total)
            result.append(values[0] if self.n_outputs_ == 1 else values)
        return result

    def evaluate(self, X: Any, y: Any) -> dict[str, float]:
        predicted = self.predict(X)
        actual = _as_rows(y)
        if actual and isinstance(actual[0], list) and len(actual[0]) == 1:
            actual = [row[0] for row in actual]
        return {"mse": mse(predicted, actual), "r2": r2_score(predicted, actual)}

    def score(self, X: Any, y: Any) -> float:
        return self.evaluate(X, y)["r2"]

    def state_dict(self) -> dict[str, Any]:
        return {
            "fit_intercept": self.fit_intercept,
            "ridge": self.ridge,
            "coef": self.coef_,
            "intercept": self.intercept_,
            "n_features": self.n_features_,
            "n_outputs": self.n_outputs_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.fit_intercept = bool(state["fit_intercept"])
        self.ridge = float(state["ridge"])
        self.coef_ = [[float(v) for v in row] for row in state["coef"]]
        self.intercept_ = [float(v) for v in state["intercept"]]
        self.n_features_ = int(state["n_features"])
        self.n_outputs_ = int(state["n_outputs"])


class LogisticRegression(BaseEstimator):
    """Hồi quy logistic nhị phân/nhiều lớp bằng gradient descent toàn lô."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 500,
        l2: float = 0.0,
        tol: float = 1e-7,
        fit_intercept: bool = True,
    ) -> None:
        if learning_rate <= 0 or max_iter <= 0 or l2 < 0:
            raise ValueError("learning_rate/max_iter phải dương, l2 không âm.")
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.l2 = float(l2)
        self.tol = float(tol)
        self.fit_intercept = bool(fit_intercept)
        self.classes_: list[Any] = []
        self.coef_: list[list[float]] = []
        self.intercept_: list[float] = []
        self.n_features_: int = 0

    def fit(self, X: Any, y: Any) -> "LogisticRegression":
        rows = _as_rows(X)
        labels = _as_labels(y)
        if len(rows) != len(labels):
            raise ValueError("Số mẫu X và y phải bằng nhau.")
        if not rows:
            raise ValueError("Không thể fit trên dữ liệu rỗng.")
        self.classes_ = sorted(_unique(labels), key=str)
        self.n_features_ = len(rows[0])
        classes = len(self.classes_)
        mapping = {label: index for index, label in enumerate(self.classes_)}
        encoded = [mapping[label] for label in labels]
        width = self.n_features_ + (1 if self.fit_intercept else 0)
        design = [[1.0] + row for row in rows] if self.fit_intercept else rows
        if classes == 2:
            weights = [0.0] * width
            for _ in range(self.max_iter):
                gradient = [0.0] * width
                for row, label in zip(design, encoded):
                    score = sum(w * v for w, v in zip(weights, row))
                    probability = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, score))))
                    error = probability - label
                    for j in range(width):
                        gradient[j] += error * row[j]
                for j in range(width):
                    regularization = 0.0 if (self.fit_intercept and j == 0) else self.l2
                    gradient[j] += regularization * weights[j]
                    weights[j] -= self.learning_rate * gradient[j] / len(design)
                if max(abs(g) for g in gradient) / len(design) < self.tol:
                    break
            if not all(math.isfinite(value) for value in weights):
                raise RuntimeError(
                    "LogisticRegression phân kỳ (trọng số NaN/Inf); hãy giảm learning_rate hoặc l2."
                )
            self.coef_ = [weights[1:]] if self.fit_intercept else [weights]
            self.intercept_ = [weights[0]] if self.fit_intercept else [0.0]
        else:
            weights = [[0.0] * width for _ in range(classes)]
            for _ in range(self.max_iter):
                gradients = [[0.0] * width for _ in range(classes)]
                for row, label in zip(design, encoded):
                    scores = [sum(w * v for w, v in zip(class_weights, row)) for class_weights in weights]
                    maximum = max(scores)
                    exponents = [math.exp(score - maximum) for score in scores]
                    total = sum(exponents)
                    probabilities = [value / total for value in exponents]
                    for k in range(classes):
                        error = probabilities[k] - (1.0 if k == label else 0.0)
                        for j in range(width):
                            gradients[k][j] += error * row[j]
                for k in range(classes):
                    for j in range(width):
                        regularization = 0.0
                        if not (self.fit_intercept and j == 0):
                            regularization = self.l2
                        gradients[k][j] += regularization * weights[k][j]
                        weights[k][j] -= self.learning_rate * gradients[k][j] / len(design)
                if max(abs(g) for row in gradients for g in row) / len(design) < self.tol:
                    break
            if not all(math.isfinite(value) for row in weights for value in row):
                raise RuntimeError(
                    "LogisticRegression phân kỳ (trọng số NaN/Inf); hãy giảm learning_rate hoặc l2."
                )
            if self.fit_intercept:
                self.intercept_ = [row[0] for row in weights]
                self.coef_ = [row[1:] for row in weights]
            else:
                self.intercept_ = [0.0] * classes
                self.coef_ = weights
        return self

    def decision_function(self, X: Any) -> list[Any]:
        rows = _as_rows(X)
        if rows and len(rows[0]) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        result = []
        for row in rows:
            scores = [
                self.intercept_[k] + sum(row[i] * self.coef_[k][i] for i in range(self.n_features_))
                for k in range(len(self.classes_))
            ]
            result.append(scores[0] if len(scores) == 1 else scores)
        return result

    def predict_proba(self, X: Any) -> list[list[float]]:
        rows = _as_rows(X)
        if not self.classes_:
            raise RuntimeError("LogisticRegression chưa được fit.")
        if rows and len(rows[0]) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        if len(self.classes_) == 2:
            output = []
            for row in rows:
                score = self.intercept_[0] + sum(
                    row[i] * self.coef_[0][i] for i in range(self.n_features_)
                )
                probability = 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, score))))
                output.append([1.0 - probability, probability])
            return output
        output = []
        for row in rows:
            scores = [
                self.intercept_[k] + sum(row[i] * self.coef_[k][i] for i in range(self.n_features_))
                for k in range(len(self.classes_))
            ]
            maximum = max(scores)
            exponents = [math.exp(score - maximum) for score in scores]
            total = sum(exponents)
            output.append([value / total for value in exponents])
        return output

    def predict(self, X: Any) -> list[Any]:
        probabilities = self.predict_proba(X)
        return [
            self.classes_[max(range(len(row)), key=lambda index: row[index])]
            for row in probabilities
        ]

    def state_dict(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "l2": self.l2,
            "tol": self.tol,
            "fit_intercept": self.fit_intercept,
            "classes": self.classes_,
            "coef": self.coef_,
            "intercept": self.intercept_,
            "n_features": self.n_features_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.learning_rate = float(state["learning_rate"])
        self.max_iter = int(state["max_iter"])
        self.l2 = float(state["l2"])
        self.tol = float(state["tol"])
        self.fit_intercept = bool(state["fit_intercept"])
        self.classes_ = list(state["classes"])
        self.coef_ = [[float(v) for v in row] for row in state["coef"]]
        self.intercept_ = [float(v) for v in state["intercept"]]
        self.n_features_ = int(state["n_features"])


# ─────────────────────────────────────────────────────────────────────────────
# KNN
# ─────────────────────────────────────────────────────────────────────────────


class KNeighborsClassifier(BaseEstimator):
    def __init__(self, n_neighbors: int = 5, weights: str = "uniform") -> None:
        if n_neighbors <= 0:
            raise ValueError("n_neighbors phải dương.")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights phải là 'uniform' hoặc 'distance'.")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.X_: list[list[float]] = []
        self.y_: list[Any] = []
        self.n_features_: int = 0

    def fit(self, X: Any, y: Any) -> "KNeighborsClassifier":
        rows = _as_rows(X)
        labels = _as_labels(y)
        if len(rows) != len(labels):
            raise ValueError("Số mẫu X và y phải bằng nhau.")
        if not rows:
            raise ValueError("Không thể fit KNN trên dữ liệu rỗng.")
        self.X_ = rows
        self.y_ = labels
        self.classes_ = sorted(_unique(labels), key=str)
        self.n_features_ = len(rows[0])
        return self

    def _neighbors(self, row: list[float]) -> list[tuple[float, Any]]:
        if not self.X_:
            raise RuntimeError(f"{type(self).__name__} chưa được fit.")
        if len(row) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        distances = [
            (math.sqrt(sum((a - b) ** 2 for a, b in zip(row, other))), label)
            for other, label in zip(self.X_, self.y_)
        ]
        distances.sort(key=lambda item: item[0])
        return distances[: self.n_neighbors]

    def predict_proba(self, X: Any) -> list[list[float]]:
        rows = _as_rows(X)
        classes = sorted(_unique(self.y_), key=str)
        output = []
        if not classes:
            raise RuntimeError("KNeighborsClassifier chưa được fit.")
        for row in rows:
            neighbors = self._neighbors(row)
            scores = [0.0] * len(classes)
            if self.weights == "distance":
                exact = [(distance, label) for distance, label in neighbors if distance <= 1e-12]
                if exact:
                    neighbors = exact
            for distance, label in neighbors:
                weight = 1.0 if self.weights == "uniform" or distance <= 1e-12 else 1.0 / distance
                scores[classes.index(label)] += weight
            total = sum(scores)
            output.append([value / total if total else 1.0 / len(classes) for value in scores])
        return output

    def predict(self, X: Any) -> list[Any]:
        classes = sorted(_unique(self.y_), key=str)
        return [
            classes[max(range(len(row)), key=lambda index: row[index])]
            for row in self.predict_proba(X)
        ]

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_neighbors": self.n_neighbors,
            "weights": self.weights,
            "X": self.X_,
            "y": self.y_,
            "classes": self.classes_,
            "n_features": self.n_features_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_neighbors = int(state["n_neighbors"])
        self.weights = str(state["weights"])
        self.X_ = [[float(v) for v in row] for row in state["X"]]
        self.y_ = list(state["y"])
        self.classes_ = list(state.get("classes", sorted(_unique(self.y_), key=str)))
        self.n_features_ = int(state["n_features"])


class KNeighborsRegressor(KNeighborsClassifier):
    def predict(self, X: Any) -> list[float]:
        rows = _as_rows(X)
        output = []
        for row in rows:
            neighbors = self._neighbors(row)
            if self.weights == "uniform":
                output.append(sum(float(label) for _, label in neighbors) / len(neighbors))
            else:
                exact = [(distance, label) for distance, label in neighbors if distance <= 1e-12]
                if exact:
                    weights = [1.0] * len(exact)
                    neighbors = exact
                else:
                    weights = [1.0 / distance for distance, _ in neighbors]
                total = sum(weights)
                output.append(
                    sum(weight * float(label) for weight, (_, label) in zip(weights, neighbors))
                    / total
                )
        return output

    def evaluate(self, X: Any, y: Any) -> dict[str, float]:
        predicted = self.predict(X)
        actual = _as_labels(y)
        return {"mse": mse(predicted, actual), "r2": r2_score(predicted, actual)}

    def score(self, X: Any, y: Any) -> float:
        return self.evaluate(X, y)["r2"]

    def predict_proba(self, X: Any) -> list[list[float]]:
        raise NotImplementedError("KNeighborsRegressor không có predict_proba.")


# ─────────────────────────────────────────────────────────────────────────────
# Naive Bayes
# ─────────────────────────────────────────────────────────────────────────────


class GaussianNB(BaseEstimator):
    def __init__(self, var_smoothing: float = 1e-9) -> None:
        if var_smoothing < 0:
            raise ValueError("var_smoothing không được âm.")
        self.var_smoothing = float(var_smoothing)
        self.classes_: list[Any] = []
        self.mean_: list[list[float]] = []
        self.var_: list[list[float]] = []
        self.priors_: list[float] = []

    def fit(self, X: Any, y: Any) -> "GaussianNB":
        rows = _as_rows(X)
        labels = _as_labels(y)
        if len(rows) != len(labels):
            raise ValueError("Số mẫu X và y phải bằng nhau.")
        if not rows:
            raise ValueError("Không thể fit GaussianNB trên dữ liệu rỗng.")
        self.classes_ = sorted(_unique(labels), key=str)
        self.mean_ = []
        self.var_ = []
        self.priors_ = []
        global_variance = 0.0
        for label in self.classes_:
            subset = [row for row, value in zip(rows, labels) if value == label]
            count = len(subset)
            means = [sum(row[j] for row in subset) / count for j in range(len(rows[0]))]
            variances = [
                sum((row[j] - means[j]) ** 2 for row in subset) / count
                for j in range(len(rows[0]))
            ]
            self.mean_.append(means)
            self.var_.append(variances)
            self.priors_.append(count / len(rows))
            global_variance = max(global_variance, max(variances))
        epsilon = self.var_smoothing * max(global_variance, 1e-12)
        self.var_ = [[value + epsilon for value in row] for row in self.var_]
        return self

    def _log_likelihood(self, row: list[float], index: int) -> float:
        total = math.log(self.priors_[index])
        for value, mean, variance in zip(row, self.mean_[index], self.var_[index]):
            total += -0.5 * math.log(2.0 * math.pi * variance) - (value - mean) ** 2 / (2.0 * variance)
        return total

    def predict_log_proba(self, X: Any) -> list[list[float]]:
        rows = _as_rows(X)
        if not self.classes_:
            raise RuntimeError("GaussianNB chưa được fit.")
        if rows and len(rows[0]) != len(self.mean_[0]):
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        output = []
        for row in rows:
            scores = [self._log_likelihood(row, index) for index in range(len(self.classes_))]
            maximum = max(scores)
            log_total = maximum + math.log(sum(math.exp(score - maximum) for score in scores))
            output.append([score - log_total for score in scores])
        return output

    def predict_proba(self, X: Any) -> list[list[float]]:
        return [[math.exp(value) for value in row] for row in self.predict_log_proba(X)]

    def predict(self, X: Any) -> list[Any]:
        return [
            self.classes_[max(range(len(row)), key=lambda index: row[index])]
            for row in self.predict_log_proba(X)
        ]

    def state_dict(self) -> dict[str, Any]:
        return {
            "var_smoothing": self.var_smoothing,
            "classes": self.classes_,
            "mean": self.mean_,
            "var": self.var_,
            "priors": self.priors_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.var_smoothing = float(state["var_smoothing"])
        self.classes_ = list(state["classes"])
        self.mean_ = [[float(v) for v in row] for row in state["mean"]]
        self.var_ = [[float(v) for v in row] for row in state["var"]]
        self.priors_ = [float(v) for v in state["priors"]]


# ─────────────────────────────────────────────────────────────────────────────
# Decision Tree
# ─────────────────────────────────────────────────────────────────────────────


def _entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    result = 0.0
    for count in counts:
        if count:
            probability = count / total
            result -= probability * math.log2(probability)
    return result


def _gini(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    return 1.0 - sum((count / total) ** 2 for count in counts)


class DecisionTreeClassifier(BaseEstimator):
    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "gini",
        random_state: int | None = None,
        max_features: int | str | None = None,
    ) -> None:
        if max_depth is not None and max_depth <= 0:
            raise ValueError("max_depth phải dương.")
        if min_samples_split < 2 or min_samples_leaf < 1:
            raise ValueError("min_samples_split>=2 và min_samples_leaf>=1.")
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion phải là gini hoặc entropy.")
        if max_features not in (None, "sqrt", "log2"):
            if not isinstance(max_features, int) or isinstance(max_features, bool) or max_features <= 0:
                raise ValueError("max_features không hợp lệ.")
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.criterion = criterion
        self.random_state = random_state
        self.max_features = max_features
        self.tree_: dict[str, Any] | None = None
        self.classes_: list[Any] = []
        self.n_features_: int = 0
        self.feature_importances_: list[float] = []
        self._rng = Generator(random_state) if random_state is not None else default_generator()

    def _impurity(self, counts: Sequence[int]) -> float:
        return _entropy(counts) if self.criterion == "entropy" else _gini(counts)

    def _feature_subset(self, n_features: int) -> list[int]:
        if self.max_features is None:
            return list(range(n_features))
        if self.max_features == "sqrt":
            count = max(1, int(math.sqrt(n_features)))
        elif self.max_features == "log2":
            count = max(1, int(math.log2(n_features)))
        else:
            count = min(int(self.max_features), n_features)
        if count >= n_features:
            return list(range(n_features))
        indices = list(range(n_features))
        self._rng.shuffle(indices)
        return sorted(indices[:count])

    def fit(
        self, X: Any, y: Any, classes: Sequence[Any] | None = None
    ) -> "DecisionTreeClassifier":
        rows = _as_rows(X)
        labels = _as_labels(y)
        if len(rows) != len(labels):
            raise ValueError("Số mẫu X và y phải bằng nhau.")
        if not rows:
            raise ValueError("Không thể fit trên dữ liệu rỗng.")
        self.classes_ = (
            sorted(_unique(classes), key=str)
            if classes is not None
            else sorted(_unique(labels), key=str)
        )
        self.n_features_ = len(rows[0])
        self.feature_importances_ = [0.0] * self.n_features_
        mapping = {label: index for index, label in enumerate(self.classes_)}
        encoded = [mapping[label] for label in labels]
        self.tree_ = self._build(rows, encoded, depth=0)
        total = sum(self.feature_importances_)
        if total:
            self.feature_importances_ = [value / total for value in self.feature_importances_]
        return self

    def _build(self, rows: list[list[float]], labels: list[int], depth: int) -> dict[str, Any]:
        counts = [labels.count(index) for index in range(len(self.classes_))]
        node: dict[str, Any] = {
            "counts": counts,
            "samples": len(labels),
            "value": max(range(len(counts)), key=lambda index: counts[index]),
        }
        impurity = self._impurity(counts)
        node["impurity"] = impurity
        if (
            impurity == 0.0
            or (self.max_depth is not None and depth >= self.max_depth)
            or len(labels) < self.min_samples_split
        ):
            return node
        best: dict[str, Any] | None = None
        parent_score = impurity
        for feature in self._feature_subset(len(rows[0])):
            values = sorted({row[feature] for row in rows})
            if len(values) < 2:
                continue
            for left, right in zip(values, values[1:]):
                threshold = (left + right) / 2.0
                left_counts = [0] * len(self.classes_)
                right_counts = [0] * len(self.classes_)
                left_size = right_size = 0
                for row, label in zip(rows, labels):
                    if row[feature] <= threshold:
                        left_counts[label] += 1
                        left_size += 1
                    else:
                        right_counts[label] += 1
                        right_size += 1
                if left_size < self.min_samples_leaf or right_size < self.min_samples_leaf:
                    continue
                score = (left_size * self._impurity(left_counts) + right_size * self._impurity(right_counts)) / len(labels)
                if best is None or score < best["score"] - 1e-15:
                    best = {
                        "feature": feature,
                        "threshold": threshold,
                        "score": score,
                        "gain": parent_score - score,
                    }
        if best is None or best["gain"] <= 1e-15:
            return node
        feature = best["feature"]
        threshold = best["threshold"]
        left_rows, left_labels, right_rows, right_labels = [], [], [], []
        for row, label in zip(rows, labels):
            if row[feature] <= threshold:
                left_rows.append(row)
                left_labels.append(label)
            else:
                right_rows.append(row)
                right_labels.append(label)
        self.feature_importances_[feature] += best["gain"] * len(labels)
        node.update(
            {
                "feature": feature,
                "threshold": threshold,
                "left": self._build(left_rows, left_labels, depth + 1),
                "right": self._build(right_rows, right_labels, depth + 1),
            }
        )
        return node

    def _predict_index(self, row: list[float]) -> int:
        node = self.tree_
        while node is not None and "feature" in node:
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        if node is None:
            raise RuntimeError("Cây quyết định chưa được fit.")
        return int(node["value"])

    def predict(self, X: Any) -> list[Any]:
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier chưa được fit.")
        rows = _as_rows(X)
        if rows and len(rows[0]) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        return [self.classes_[self._predict_index(row)] for row in rows]

    def predict_proba(self, X: Any) -> list[list[float]]:
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeClassifier chưa được fit.")
        rows = _as_rows(X)
        if rows and len(rows[0]) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        output = []
        for row in rows:
            node = self.tree_
            while node is not None and "feature" in node:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            counts = node["counts"] if node else [0] * len(self.classes_)
            total = sum(counts)
            output.append([value / total if total else 0.0 for value in counts])
        return output

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "criterion": self.criterion,
            "random_state": self.random_state,
            "max_features": self.max_features,
            "tree": self.tree_,
            "classes": self.classes_,
            "n_features": self.n_features_,
            "feature_importances": self.feature_importances_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.max_depth = state["max_depth"]
        self.min_samples_split = int(state["min_samples_split"])
        self.min_samples_leaf = int(state["min_samples_leaf"])
        self.criterion = str(state["criterion"])
        self.random_state = state["random_state"]
        self.max_features = state["max_features"]
        self.tree_ = state["tree"]
        self.classes_ = list(state["classes"])
        self.n_features_ = int(state["n_features"])
        self.feature_importances_ = [float(v) for v in state["feature_importances"]]


class RandomForestClassifier(BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | str | None = "sqrt",
        random_state: int | None = None,
    ) -> None:
        if n_estimators <= 0:
            raise ValueError("n_estimators phải dương.")
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = random_state
        self.estimators_: list[DecisionTreeClassifier] = []
        self.classes_: list[Any] = []
        self.n_features_: int = 0
        self.feature_importances_: list[float] = []
        self._rng = Generator(random_state) if random_state is not None else default_generator()

    def fit(self, X: Any, y: Any) -> "RandomForestClassifier":
        rows = _as_rows(X)
        labels = _as_labels(y)
        if len(rows) != len(labels):
            raise ValueError("Số mẫu X và y phải bằng nhau.")
        if not rows:
            raise ValueError("Không thể fit trên dữ liệu rỗng.")
        self.classes_ = sorted(_unique(labels), key=str)
        self.n_features_ = len(rows[0])
        if self.random_state is not None:
            self._rng = Generator(self.random_state)
        self.estimators_ = []
        importances = [0.0] * self.n_features_
        for index in range(self.n_estimators):
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self._rng.randint(0, 2**31 - 1),
            )
            sample_rows = []
            sample_labels = []
            for _ in range(len(rows)):
                position = self._rng.randint(0, len(rows) - 1)
                sample_rows.append(rows[position])
                sample_labels.append(labels[position])
            tree.fit(sample_rows, sample_labels, classes=self.classes_)
            self.estimators_.append(tree)
            for position, value in enumerate(tree.feature_importances_):
                importances[position] += value
        total = sum(importances)
        self.feature_importances_ = (
            [value / total for value in importances] if total else importances
        )
        return self

    def predict_proba(self, X: Any) -> list[list[float]]:
        if not self.estimators_:
            raise RuntimeError("RandomForestClassifier chưa được fit.")
        rows = _as_rows(X)
        output = []
        for position in range(len(rows)):
            scores = [0.0] * len(self.classes_)
            for tree in self.estimators_:
                probabilities = tree.predict_proba([rows[position]])[0]
                for index, value in enumerate(probabilities):
                    scores[index] += value
            total = sum(scores)
            output.append([value / total if total else 0.0 for value in scores])
        return output

    def predict(self, X: Any) -> list[Any]:
        return [
            self.classes_[max(range(len(row)), key=lambda index: row[index])]
            for row in self.predict_proba(X)
        ]

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state,
            "estimators": [tree.state_dict() for tree in self.estimators_],
            "classes": self.classes_,
            "n_features": self.n_features_,
            "feature_importances": self.feature_importances_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_estimators = int(state["n_estimators"])
        self.max_depth = state["max_depth"]
        self.min_samples_split = int(state["min_samples_split"])
        self.min_samples_leaf = int(state["min_samples_leaf"])
        self.max_features = state["max_features"]
        self.random_state = state["random_state"]
        self.classes_ = list(state["classes"])
        self.n_features_ = int(state["n_features"])
        self.feature_importances_ = [float(v) for v in state["feature_importances"]]
        self.estimators_ = []
        for payload in state["estimators"]:
            tree = DecisionTreeClassifier()
            tree.load_state_dict(payload)
            self.estimators_.append(tree)


# ─────────────────────────────────────────────────────────────────────────────
# K-Means
# ─────────────────────────────────────────────────────────────────────────────


class KMeans(BaseEstimator):
    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-6,
        n_init: int = 10,
        random_state: int | None = None,
    ) -> None:
        if n_clusters <= 0 or max_iter <= 0 or n_init <= 0:
            raise ValueError("n_clusters/max_iter/n_init phải dương.")
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.random_state = random_state
        self.cluster_centers_: list[list[float]] = []
        self.labels_: list[int] = []
        self.inertia_: float = 0.0
        self.n_features_: int = 0
        self._rng = Generator(random_state) if random_state is not None else default_generator()

    def _distance(self, a: list[float], b: list[float]) -> float:
        return sum((x - y) ** 2 for x, y in zip(a, b))

    def _init_centers(self, rows: list[list[float]]) -> list[list[float]]:
        centers = [list(rows[self._rng.randint(0, len(rows))])]
        while len(centers) < self.n_clusters:
            distances = [
                min(self._distance(row, center) for center in centers) for row in rows
            ]
            total = sum(distances)
            if total <= 0:
                centers.append(list(rows[len(centers) % len(rows)]))
                continue
            target = self._rng.random() * total
            cumulative = 0.0
            chosen = len(rows) - 1
            for index, value in enumerate(distances):
                cumulative += value
                if cumulative >= target:
                    chosen = index
                    break
            centers.append(list(rows[chosen]))
        return centers

    def fit(self, X: Any, y: Any = None) -> "KMeans":
        rows = _as_rows(X)
        if not rows:
            raise ValueError("Không thể fit KMeans trên dữ liệu rỗng.")
        if self.n_clusters > len(rows):
            raise ValueError("n_clusters không được lớn hơn số mẫu.")
        self.n_features_ = len(rows[0])
        if self.random_state is not None:
            self._rng = Generator(self.random_state)
        best_centers = None
        best_labels = None
        best_inertia = math.inf
        for _ in range(self.n_init):
            centers = self._init_centers(rows)
            labels = [0] * len(rows)
            for _ in range(self.max_iter):
                changed = False
                for index, row in enumerate(rows):
                    label = min(
                        range(self.n_clusters),
                        key=lambda k: self._distance(row, centers[k]),
                    )
                    if labels[index] != label:
                        labels[index] = label
                        changed = True
                new_centers = []
                for cluster in range(self.n_clusters):
                    members = [row for row, label in zip(rows, labels) if label == cluster]
                    if members:
                        new_centers.append(
                            [
                                sum(row[j] for row in members) / len(members)
                                for j in range(self.n_features_)
                            ]
                        )
                    else:
                        new_centers.append(list(rows[self._rng.randint(0, len(rows))]))
                shift = max(
                    self._distance(a, b) for a, b in zip(centers, new_centers)
                )
                centers = new_centers
                if not changed or shift <= self.tol * self.tol:
                    break
            inertia = sum(self._distance(row, centers[label]) for row, label in zip(rows, labels))
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = list(labels)
        self.cluster_centers_ = best_centers or []
        self.labels_ = best_labels or []
        self.inertia_ = best_inertia
        return self

    def predict(self, X: Any) -> list[int]:
        if not self.cluster_centers_:
            raise RuntimeError("KMeans chưa được fit.")
        rows = _as_rows(X)
        if rows and len(rows[0]) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        return [
            min(
                range(self.n_clusters),
                key=lambda k: self._distance(row, self.cluster_centers_[k]),
            )
            for row in rows
        ]

    def fit_predict(self, X: Any, y: Any = None) -> list[int]:
        return self.fit(X, y).labels_

    def transform(self, X: Any) -> list[list[float]]:
        if not self.cluster_centers_:
            raise RuntimeError("KMeans chưa được fit.")
        rows = _as_rows(X)
        if rows and len(rows[0]) != self.n_features_:
            raise ValueError("Số đặc trưng không khớp lúc fit.")
        return [
            [math.sqrt(self._distance(row, center)) for center in self.cluster_centers_]
            for row in rows
        ]

    def evaluate(self, X: Any, y: Any = None) -> dict[str, float]:
        return {"inertia": self.inertia_}

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_clusters": self.n_clusters,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "n_init": self.n_init,
            "random_state": self.random_state,
            "cluster_centers": self.cluster_centers_,
            "labels": self.labels_,
            "inertia": self.inertia_,
            "n_features": self.n_features_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_clusters = int(state["n_clusters"])
        self.max_iter = int(state["max_iter"])
        self.tol = float(state["tol"])
        self.n_init = int(state["n_init"])
        self.random_state = state["random_state"]
        self.cluster_centers_ = [[float(v) for v in row] for row in state["cluster_centers"]]
        self.labels_ = [int(v) for v in state["labels"]]
        self.inertia_ = float(state["inertia"])
        self.n_features_ = int(state["n_features"])


# ─────────────────────────────────────────────────────────────────────────────
# PCA
# ─────────────────────────────────────────────────────────────────────────────


class PCA(BaseEstimator):
    def __init__(self, n_components: int | None = None, whiten: bool = False) -> None:
        if n_components is not None and n_components <= 0:
            raise ValueError("n_components phải dương.")
        self.n_components = n_components
        self.whiten = bool(whiten)
        self.mean_: list[float] = []
        self.components_: list[list[float]] = []
        self.explained_variance_: list[float] = []
        self.explained_variance_ratio_: list[float] = []
        self.n_features_: int = 0

    def fit(self, X: Any, y: Any = None) -> "PCA":
        rows = _as_rows(X)
        if not rows:
            raise ValueError("Không thể fit PCA trên dữ liệu rỗng.")
        self.n_features_ = len(rows[0])
        components = self.n_components or self.n_features_
        if components > self.n_features_:
            raise ValueError("n_components không được lớn hơn số đặc trưng.")
        self.mean_ = [sum(row[j] for row in rows) / len(rows) for j in range(self.n_features_)]
        centered = [
            [row[j] - self.mean_[j] for j in range(self.n_features_)] for row in rows
        ]
        covariance = [[0.0] * self.n_features_ for _ in range(self.n_features_)]
        for row in centered:
            for i in range(self.n_features_):
                for j in range(self.n_features_):
                    covariance[i][j] += row[i] * row[j]
        divisor = max(len(rows) - 1, 1)
        covariance = [[value / divisor for value in row] for row in covariance]
        eigenvalues, eigenvectors = _jacobi_eigen(covariance)
        order = sorted(range(len(eigenvalues)), key=lambda index: eigenvalues[index], reverse=True)[:components]
        self.components_ = []
        for index in order:
            vector = [eigenvectors[row][index] for row in range(self.n_features_)]
            # Chuẩn hóa dấu để kết quả tất định.
            pivot = max(range(len(vector)), key=lambda position: abs(vector[position]))
            if vector[pivot] < 0:
                vector = [-value for value in vector]
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            self.components_.append([value / norm for value in vector])
        self.explained_variance_ = [max(eigenvalues[index], 0.0) for index in order]
        total = sum(max(value, 0.0) for value in eigenvalues)
        self.explained_variance_ratio_ = [
            value / total if total else 0.0 for value in self.explained_variance_
        ]
        return self

    def transform(self, X: Any) -> list[list[float]]:
        if not self.components_:
            raise RuntimeError("PCA chưa được fit.")
        rows = _as_rows(X)
        output = []
        for row in rows:
            centered = [row[j] - self.mean_[j] for j in range(self.n_features_)]
            projected = [
                sum(centered[j] * component[j] for j in range(self.n_features_))
                for component in self.components_
            ]
            if self.whiten:
                projected = [
                    value / math.sqrt(variance) if variance > 1e-12 else 0.0
                    for value, variance in zip(projected, self.explained_variance_)
                ]
            output.append(projected)
        return output

    def fit_transform(self, X: Any, y: Any = None) -> list[list[float]]:
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X: Any) -> list[list[float]]:
        if not self.components_:
            raise RuntimeError("PCA chưa được fit.")
        rows = _as_rows(X)
        if rows and len(rows[0]) != len(self.components_):
            raise ValueError("Số thành phần không khớp lúc fit.")
        output = []
        for row in rows:
            reconstructed = list(self.mean_)
            for coefficient, component in zip(row, self.components_):
                for j in range(self.n_features_):
                    reconstructed[j] += coefficient * component[j]
            output.append(reconstructed)
        return output

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_components": self.n_components,
            "whiten": self.whiten,
            "mean": self.mean_,
            "components": self.components_,
            "explained_variance": self.explained_variance_,
            "explained_variance_ratio": self.explained_variance_ratio_,
            "n_features": self.n_features_,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n_components = state["n_components"]
        self.whiten = bool(state["whiten"])
        self.mean_ = [float(v) for v in state["mean"]]
        self.components_ = [[float(v) for v in row] for row in state["components"]]
        self.explained_variance_ = [float(v) for v in state["explained_variance"]]
        self.explained_variance_ratio_ = [float(v) for v in state["explained_variance_ratio"]]
        self.n_features_ = int(state["n_features"])


_ESTIMATORS = {
    "LinearRegression": LinearRegression,
    "LogisticRegression": LogisticRegression,
    "KNeighborsClassifier": KNeighborsClassifier,
    "KNeighborsRegressor": KNeighborsRegressor,
    "GaussianNB": GaussianNB,
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "RandomForestClassifier": RandomForestClassifier,
    "KMeans": KMeans,
    "PCA": PCA,
}
