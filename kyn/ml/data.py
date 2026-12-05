"""Dataset, DataLoader, chia dữ liệu và pipeline tiền xử lý cho Kyn ML."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterator, Sequence

from .random import Generator, default_generator
from .tensor import ShapeError, Tensor, stack, tensor

__all__ = [
    "Dataset",
    "TensorDataset",
    "Subset",
    "DataLoader",
    "random_split",
    "train_test_split",
    "StandardScaler",
    "MinMaxScaler",
    "SimpleImputer",
    "OneHotEncoder",
    "LabelEncoder",
    "Pipeline",
    "to_tensor",
    "from_tensor",
    "normalize",
    "standardize",
]


class Dataset:
    """Giao diện dataset tối thiểu."""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Any:
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, *tensors: Tensor | Sequence[Any]) -> None:
        if not tensors:
            raise ValueError("TensorDataset cần ít nhất một tensor.")
        items = [t if isinstance(t, Tensor) else tensor(t) for t in tensors]
        if any(item.ndim == 0 for item in items):
            raise ShapeError("TensorDataset cần tensor có ít nhất một chiều mẫu.")
        length = items[0].numel if items[0].ndim == 1 else items[0].shape[0]
        for item in items:
            item_length = item.numel if item.ndim == 1 else item.shape[0]
            if item_length != length:
                raise ShapeError("Các tensor trong TensorDataset phải cùng số mẫu.")
        self.tensors = items
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError("Chỉ số mẫu ngoài phạm vi.")
        return tuple(item[index] for item in self.tensors)


class Subset(Dataset):
    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Any:
        return self.dataset[self.indices[index]]


def _default_collate(items: Sequence[Any]) -> Any:
    first = items[0]
    if isinstance(first, Tensor):
        return stack(list(items), axis=0)
    if isinstance(first, (tuple, list)):
        return type(first)(
            _default_collate([item[index] for item in items]) for index in range(len(first))
        )
    if isinstance(first, dict):
        return {key: _default_collate([item[key] for item in items]) for key in first}
    return tensor(list(items))


class DataLoader:
    """Bộ lặp mini-batch có shuffle tái lập được."""

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: Generator | None = None,
        collate_fn: Callable[[Sequence[Any]], Any] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size phải dương.")
        if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
            raise TypeError("DataLoader cần dataset hỗ trợ len() và getitem().")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.generator = generator or default_generator()
        self.collate_fn = collate_fn or _default_collate
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        size = len(self.dataset)  # type: ignore[arg-type]
        if self.drop_last:
            return size // self.batch_size
        return (size + self.batch_size - 1) // self.batch_size

    def _indices(self) -> list[int]:
        size = len(self.dataset)  # type: ignore[arg-type]
        indices = list(range(size))
        if self.shuffle:
            self.generator.shuffle(indices)
        return indices

    def __iter__(self) -> Iterator[Any]:
        indices = self._indices()
        for start in range(0, len(indices), self.batch_size):
            chunk = indices[start : start + self.batch_size]
            if len(chunk) < self.batch_size and self.drop_last:
                continue
            items = [self.dataset[index] for index in chunk]  # type: ignore[index]
            yield self.collate_fn(items)


def random_split(
    dataset: Dataset,
    lengths: Sequence[int] | Sequence[float],
    generator: Generator | None = None,
) -> list[Subset]:
    total = len(dataset)  # type: ignore[arg-type]
    values = list(lengths)
    if not values:
        raise ValueError("lengths không được rỗng.")
    if all(isinstance(v, float) and 0.0 < v < 1.0 for v in values):
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError("Tổng tỉ lệ chia phải bằng 1.0.")
        sizes = [int(math.floor(total * v)) for v in values]
        sizes[-1] += total - sum(sizes)
    else:
        if any(isinstance(v, float) and not v.is_integer() for v in values):
            raise ValueError("Độ dài chia phải là số nguyên hoặc tỉ lệ trong (0, 1).")
        sizes = [int(v) for v in values]
        if any(v < 0 for v in sizes):
            raise ValueError("Độ dài chia không được âm.")
        if sum(sizes) != total:
            raise ValueError(
                f"Tổng độ dài chia ({sum(sizes)}) phải bằng số mẫu ({total})."
            )
    rng = generator or default_generator()
    indices = rng.permutation(total)
    result = []
    cursor = 0
    for size in sizes:
        result.append(Subset(dataset, indices[cursor : cursor + size]))
        cursor += size
    return result


def train_test_split(
    *arrays: Tensor | Sequence[Any],
    test_size: float | int = 0.25,
    shuffle: bool = True,
    seed: int | None = None,
    generator: Generator | None = None,
) -> list[Any]:
    """Chia các mảng/tensor theo cùng một hoán vị, trả về [train..., test...]."""
    if not arrays:
        raise ValueError("train_test_split cần ít nhất một mảng.")
    items = [item if isinstance(item, Tensor) else tensor(item) for item in arrays]
    length = items[0].shape[0] if items[0].ndim else items[0].numel
    for item in items:
        item_length = item.shape[0] if item.ndim else item.numel
        if item_length != length:
            raise ShapeError("Các mảng phải cùng số mẫu.")
    if length == 0:
        raise ValueError("Không thể chia train/test trên dữ liệu rỗng.")
    if isinstance(test_size, bool):
        raise TypeError("test_size phải là số nguyên hoặc tỉ lệ, không phải bool.")
    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size dạng tỉ lệ phải trong (0, 1).")
        test_count = max(1, int(round(length * test_size)))
    else:
        test_count = int(test_size)
    if test_count <= 0 or test_count >= length:
        raise ValueError("test_size phải nằm trong (0, số mẫu).")
    train_count = length - test_count
    rng = generator or (Generator(seed) if seed is not None else default_generator())
    indices = list(range(length))
    if shuffle:
        rng.shuffle(indices)
    train_indices = indices[:train_count]
    test_indices = indices[train_count:]
    result: list[Any] = []
    for item in items:
        result.append(item.index_select(train_indices))
    for item in items:
        result.append(item.index_select(test_indices))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Tiền xử lý
# ─────────────────────────────────────────────────────────────────────────────


def _as_matrix(value: Any) -> tuple[list[list[float]], tuple[int, int]]:
    if isinstance(value, Tensor):
        if value.ndim != 2:
            raise ShapeError("Tiền xử lý cần tensor 2 chiều (mẫu, đặc trưng).")
        rows = value.tolist()
        return [[float(v) for v in row] for row in rows], value.shape
    data = [list(row) for row in value]
    if not data:
        return [], (0, 0)
    width = len(data[0])
    if width == 0:
        raise ShapeError("Dữ liệu tiền xử lý phải có ít nhất một đặc trưng.")
    if any(len(row) != width for row in data):
        raise ShapeError("Dữ liệu tiền xử lý phải là bảng chữ nhật.")
    return [[float(v) for v in row] for row in data], (len(data), width)


def _matrix_tensor(matrix: list[list[float]]) -> Tensor:
    if not matrix:
        return Tensor([], shape=(0, 0), dtype="float64")
    return Tensor(matrix, dtype="float64")


class StandardScaler:
    """Chuẩn hóa về trung bình 0, độ lệch chuẩn 1 (ddof=0)."""

    def __init__(self) -> None:
        self.mean_: list[float] = []
        self.scale_: list[float] = []
        self.fitted = False

    def fit(self, value: Any) -> "StandardScaler":
        matrix, shape = _as_matrix(value)
        if shape[0] == 0:
            raise ValueError("Không thể fit StandardScaler trên dữ liệu rỗng.")
        columns = shape[1]
        means = [sum(row[j] for row in matrix) / shape[0] for j in range(columns)]
        variances = [
            sum((row[j] - means[j]) ** 2 for row in matrix) / shape[0]
            for j in range(columns)
        ]
        self.mean_ = means
        self.scale_ = [math.sqrt(v) if v > 0 else 1.0 for v in variances]
        self.fitted = True
        return self

    def transform(self, value: Any) -> Tensor:
        if not self.fitted:
            raise RuntimeError("StandardScaler chưa được fit.")
        matrix, shape = _as_matrix(value)
        if not matrix:
            return Tensor([], shape=(0, len(self.mean_)), dtype="float64")
        if shape[1] != len(self.mean_):
            raise ShapeError("Số đặc trưng khi transform khác lúc fit.")
        result = [
            [(row[j] - self.mean_[j]) / self.scale_[j] for j in range(shape[1])]
            for row in matrix
        ]
        return _matrix_tensor(result)

    def fit_transform(self, value: Any) -> Tensor:
        return self.fit(value).transform(value)

    def inverse_transform(self, value: Any) -> Tensor:
        if not self.fitted:
            raise RuntimeError("StandardScaler chưa được fit.")
        matrix, shape = _as_matrix(value)
        if not matrix:
            return Tensor([], shape=(0, len(self.mean_)), dtype="float64")
        if shape[1] != len(self.mean_):
            raise ShapeError("Số đặc trưng không khớp.")
        return _matrix_tensor(
            [
                [row[j] * self.scale_[j] + self.mean_[j] for j in range(shape[1])]
                for row in matrix
            ]
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "mean": list(self.mean_),
            "scale": list(self.scale_),
            "fitted": self.fitted,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean_ = [float(v) for v in state.get("mean", [])]
        self.scale_ = [float(v) for v in state.get("scale", [])]
        self.fitted = bool(state.get("fitted", bool(self.mean_)))


class MinMaxScaler:
    def __init__(self, feature_range: tuple[float, float] = (0.0, 1.0)) -> None:
        low, high = feature_range
        if high <= low:
            raise ValueError("feature_range phải có high > low.")
        self.low = float(low)
        self.high = float(high)
        self.min_: list[float] = []
        self.max_: list[float] = []
        self.fitted = False

    def fit(self, value: Any) -> "MinMaxScaler":
        matrix, shape = _as_matrix(value)
        if shape[0] == 0:
            raise ValueError("Không thể fit MinMaxScaler trên dữ liệu rỗng.")
        self.min_ = [min(row[j] for row in matrix) for j in range(shape[1])]
        self.max_ = [max(row[j] for row in matrix) for j in range(shape[1])]
        self.fitted = True
        return self

    def transform(self, value: Any) -> Tensor:
        if not self.fitted:
            raise RuntimeError("MinMaxScaler chưa được fit.")
        matrix, shape = _as_matrix(value)
        if not matrix:
            return Tensor([], shape=(0, len(self.min_)), dtype="float64")
        if shape[1] != len(self.min_):
            raise ShapeError("Số đặc trưng không khớp.")
        span = self.high - self.low
        result = []
        for row in matrix:
            converted = []
            for j in range(shape[1]):
                extent = self.max_[j] - self.min_[j]
                ratio = 0.0 if extent == 0 else (row[j] - self.min_[j]) / extent
                converted.append(self.low + ratio * span)
            result.append(converted)
        return _matrix_tensor(result)

    def fit_transform(self, value: Any) -> Tensor:
        return self.fit(value).transform(value)

    def inverse_transform(self, value: Any) -> Tensor:
        if not self.fitted:
            raise RuntimeError("MinMaxScaler chưa được fit.")
        matrix, shape = _as_matrix(value)
        if not matrix:
            return Tensor([], shape=(0, len(self.min_)), dtype="float64")
        if shape[1] != len(self.min_):
            raise ShapeError("Số đặc trưng không khớp.")
        span = self.high - self.low
        result = []
        for row in matrix:
            converted = []
            for j in range(shape[1]):
                extent = self.max_[j] - self.min_[j]
                ratio = 0.0 if span == 0 else (row[j] - self.low) / span
                converted.append(self.min_[j] + ratio * extent)
            result.append(converted)
        return _matrix_tensor(result)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "min": list(self.min_),
            "max": list(self.max_),
            "low": self.low,
            "high": self.high,
            "fitted": self.fitted,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.min_ = [float(v) for v in state.get("min", [])]
        self.max_ = [float(v) for v in state.get("max", [])]
        self.low = float(state.get("low", self.low))
        self.high = float(state.get("high", self.high))
        self.fitted = bool(state.get("fitted", bool(self.min_)))


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


class SimpleImputer:
    """Điền giá trị thiếu bằng mean/median/most_frequent/constant."""

    def __init__(self, strategy: str = "mean", fill_value: float | None = None) -> None:
        if strategy not in ("mean", "median", "most_frequent", "constant"):
            raise ValueError("strategy không hợp lệ.")
        self.strategy = strategy
        self.fill_value = fill_value
        self.statistics_: list[float] = []
        self.fitted = False

    def fit(self, value: Sequence[Sequence[float | None]]) -> "SimpleImputer":
        if hasattr(value, "tolist"):
            value = value.tolist()
        data = [list(row) for row in value]
        if not data:
            raise ValueError("Không thể fit SimpleImputer trên dữ liệu rỗng.")
        width = len(data[0])
        if width == 0:
            raise ValueError("SimpleImputer cần ít nhất một cột.")
        if any(len(row) != width for row in data):
            raise ValueError("SimpleImputer cần bảng chữ nhật.")
        statistics = []
        for column in range(width):
            present = [
                float(row[column])
                for row in data
                if column < len(row) and not _is_missing(row[column])
            ]
            if self.strategy == "constant":
                statistics.append(float(self.fill_value if self.fill_value is not None else 0.0))
            elif not present:
                statistics.append(0.0)
            elif self.strategy == "mean":
                statistics.append(sum(present) / len(present))
            elif self.strategy == "median":
                ordered = sorted(present)
                middle = len(ordered) // 2
                statistics.append(
                    ordered[middle]
                    if len(ordered) % 2
                    else (ordered[middle - 1] + ordered[middle]) / 2.0
                )
            else:
                counts: dict[float, int] = {}
                for item in present:
                    counts[item] = counts.get(item, 0) + 1
                statistics.append(max(counts, key=lambda key: counts[key]))
        self.statistics_ = statistics
        self.fitted = True
        return self

    def transform(self, value: Sequence[Sequence[float | None]]) -> Tensor:
        if not self.fitted:
            raise RuntimeError("SimpleImputer chưa được fit.")
        if hasattr(value, "tolist"):
            value = value.tolist()
        result = []
        rows = [list(row) for row in value]
        if not rows:
            return Tensor([], shape=(0, len(self.statistics_)), dtype="float64")
        for row in rows:
            if len(row) != len(self.statistics_):
                raise ValueError(
                    f"SimpleImputer cần {len(self.statistics_)} cột, nhận {len(row)}."
                )
            converted = []
            for column in range(len(self.statistics_)):
                item = row[column]
                converted.append(
                    self.statistics_[column] if _is_missing(item) else float(item)
                )
            result.append(converted)
        return _matrix_tensor(result)

    def fit_transform(self, value: Sequence[Sequence[float | None]]) -> Tensor:
        return self.fit(value).transform(value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "strategy": self.strategy,
            "fill_value": self.fill_value,
            "statistics": list(self.statistics_),
            "fitted": self.fitted,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.strategy = str(state.get("strategy", self.strategy))
        self.fill_value = state.get("fill_value", self.fill_value)
        self.statistics_ = [float(v) for v in state.get("statistics", [])]
        self.fitted = bool(state.get("fitted", bool(self.statistics_)))


class OneHotEncoder:
    def __init__(self, categories: Sequence[Sequence[Any]] | None = None) -> None:
        self.categories = [list(values) for values in categories] if categories else None
        self.fitted = categories is not None

    def fit(self, value: Sequence[Sequence[Any]]) -> "OneHotEncoder":
        data = [list(row) for row in value]
        if not data:
            raise ValueError("Không thể fit OneHotEncoder trên dữ liệu rỗng.")
        width = len(data[0])
        if width == 0:
            raise ValueError("OneHotEncoder cần ít nhất một cột.")
        if any(len(row) != width for row in data):
            raise ValueError("OneHotEncoder cần bảng chữ nhật.")
        categories = []
        for column in range(width):
            seen: list[Any] = []
            for row in data:
                item = row[column]
                if item not in seen:
                    seen.append(item)
            categories.append(sorted(seen, key=lambda v: (str(type(v)), str(v))))
        self.categories = categories
        self.fitted = True
        return self

    def transform(self, value: Sequence[Sequence[Any]]) -> Tensor:
        if not self.fitted or self.categories is None:
            raise RuntimeError("OneHotEncoder chưa được fit.")
        if hasattr(value, "tolist"):
            value = value.tolist()
        result = []
        rows = [list(row) for row in value]
        if not rows:
            return Tensor(
                [], shape=(0, sum(len(values) for values in self.categories)), dtype="float64"
            )
        for row in rows:
            if len(row) != len(self.categories):
                raise ValueError(
                    f"OneHotEncoder cần {len(self.categories)} cột, nhận {len(row)}."
                )
            encoded: list[float] = []
            for column, categories in enumerate(self.categories):
                item = row[column]
                if item not in categories:
                    raise ValueError(
                        f"Giá trị {item!r} chưa thấy ở cột {column} khi fit."
                    )
                encoded.extend(1.0 if item == category else 0.0 for category in categories)
            result.append(encoded)
        return _matrix_tensor(result)

    def fit_transform(self, value: Sequence[Sequence[Any]]) -> Tensor:
        return self.fit(value).transform(value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "categories": [list(values) for values in (self.categories or [])],
            "fitted": self.fitted,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.categories = [list(values) for values in state.get("categories", [])]
        self.fitted = bool(state.get("fitted", bool(self.categories)))


class LabelEncoder:
    def __init__(self) -> None:
        self.classes_: list[Any] = []
        self.fitted = False

    def fit(self, values: Sequence[Any]) -> "LabelEncoder":
        if hasattr(values, "tolist"):
            values = values.tolist()
        if not values:
            raise ValueError("LabelEncoder cần ít nhất một nhãn.")
        self.classes_ = sorted(set(values), key=lambda v: str(v))
        self.fitted = True
        return self

    def transform(self, values: Sequence[Any]) -> Tensor:
        if not self.fitted:
            raise RuntimeError("LabelEncoder chưa được fit.")
        if hasattr(values, "tolist"):
            values = values.tolist()
        mapping = {value: index for index, value in enumerate(self.classes_)}
        result = []
        for value in values:
            if value not in mapping:
                raise ValueError(f"Nhãn {value!r} chưa thấy khi fit.")
            result.append(float(mapping[value]))
        return Tensor(result, shape=(len(result),), dtype="int64")

    def fit_transform(self, values: Sequence[Any]) -> Tensor:
        return self.fit(values).transform(values)

    def inverse_transform(self, values: Sequence[int]) -> list[Any]:
        if not self.fitted or not self.classes_:
            raise RuntimeError("LabelEncoder chưa được fit.")
        if hasattr(values, "tolist"):
            values = values.tolist()
        output = []
        for value in values:
            index = int(value)
            if index < 0 or index >= len(self.classes_):
                raise IndexError(f"Mã nhãn {index} nằm ngoài phạm vi 0..{len(self.classes_) - 1}.")
            output.append(self.classes_[index])
        return output

    def state_dict(self) -> dict[str, Any]:
        return {"kind": type(self).__name__, "classes": list(self.classes_), "fitted": self.fitted}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.classes_ = list(state.get("classes", []))
        self.fitted = bool(state.get("fitted", bool(self.classes_)))


class Pipeline:
    """Chuỗi bước tiền xử lý có fit/transform và state_dict."""

    def __init__(self, steps: Sequence[tuple[str, Any]]) -> None:
        if not steps:
            raise ValueError("Pipeline cần ít nhất một bước.")
        self.steps = list(steps)

    def fit(self, value: Any, y: Any = None) -> "Pipeline":
        """Huấn luyện tuần tự; bước cuối có ``predict`` nhận thêm nhãn ``y``."""
        current = value
        for index, (_, transformer) in enumerate(self.steps):
            is_last = index == len(self.steps) - 1
            if is_last and hasattr(transformer, "predict"):
                if y is None:
                    transformer.fit(current)
                else:
                    transformer.fit(current, y)
                return self
            if hasattr(transformer, "fit_transform"):
                current = transformer.fit_transform(current)
            else:
                transformer.fit(current)
                current = transformer.transform(current)
        return self

    def transform(self, value: Any) -> Any:
        """Biến đổi qua mọi bước (kể cả bước cuối nếu có ``transform``)."""
        current = value
        for _, transformer in self.steps:
            if not hasattr(transformer, "transform"):
                raise TypeError(
                    f"Bước '{type(transformer).__name__}' không có transform; "
                    "hãy dùng predict cho pipeline có estimator cuối."
                )
            current = transformer.transform(current)
        return current

    def predict(self, value: Any) -> Any:
        if not hasattr(self.steps[-1][1], "predict"):
            raise TypeError("Bước cuối của Pipeline không có predict.")
        current = value
        for _, transformer in self.steps[:-1]:
            current = transformer.transform(current)
        return self.steps[-1][1].predict(current)

    def score(self, value: Any, y: Any) -> float:
        estimator = self.steps[-1][1]
        if not hasattr(estimator, "score"):
            raise TypeError("Bước cuối của Pipeline không có score.")
        current = value
        for _, transformer in self.steps[:-1]:
            current = transformer.transform(current)
        return float(estimator.score(current, y))

    def fit_transform(self, value: Any, y: Any = None) -> Any:
        self.fit(value, y)
        return self.transform(value)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": type(self).__name__,
            "steps": [
                {"name": name, "state": transformer.state_dict()}
                for name, transformer in self.steps
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        saved = state.get("steps", [])
        if len(saved) != len(self.steps):
            raise ValueError("Số bước Pipeline không khớp checkpoint.")
        for (_, transformer), item in zip(self.steps, saved):
            transformer.load_state_dict(item["state"])


# ─────────────────────────────────────────────────────────────────────────────
# Tích hợp DataFrame
# ─────────────────────────────────────────────────────────────────────────────


def to_tensor(
    data: Any,
    columns: Sequence[str] | None = None,
    dtype: str = "float64",
) -> Tensor:
    """Chuyển DataFrame / list bản ghi / bảng số thành Tensor 2 chiều."""
    if isinstance(data, Tensor):
        return data.astype(dtype) if data.dtype != dtype else data
    if hasattr(data, "các_cột") and hasattr(data, "lấy_cột"):
        selected = list(columns) if columns is not None else list(data.các_cột)
        rows = []
        for index in range(data.số_hàng):
            rows.append([data.lấy_cột(name)[index] for name in selected])
        return Tensor(rows, dtype=dtype)
    if isinstance(data, dict):
        if columns is None:
            columns = list(data)
        length = len(next(iter(data.values()))) if data else 0
        rows = [[data[name][i] for name in columns] for i in range(length)]
        return Tensor(rows, dtype=dtype)
    return Tensor(data, dtype=dtype)


def from_tensor(
    value: Tensor,
    columns: Sequence[str] | None = None,
) -> Any:
    """Chuyển Tensor 2 chiều thành list bản ghi (hoặc dict cột nếu không có tên)."""
    if value.ndim != 2:
        raise ShapeError("from_tensor cần tensor 2 chiều.")
    rows = value.tolist()
    if columns is None:
        return rows
    if len(columns) != value.shape[1]:
        raise ShapeError("Số tên cột không khớp số đặc trưng.")
    return [dict(zip(columns, row)) for row in rows]


def normalize(value: Tensor, axis: int = -1, eps: float = 1e-12) -> Tensor:
    """Chuẩn hóa L2 theo trục."""
    norm = (value * value).sum(axis=axis, keepdims=True).sqrt()
    return value / (norm + eps)


def standardize(value: Tensor, axis: int = 0, eps: float = 1e-12) -> Tensor:
    mean = value.mean(axis=axis, keepdims=True)
    std = ((value - mean) ** 2).mean(axis=axis, keepdims=True).sqrt()
    return (value - mean) / (std + eps)
