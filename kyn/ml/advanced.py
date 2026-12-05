"""Tính năng nâng cao: registry, experiment tracking, HPO, ensemble,
quantization, pruning, distillation và inference engine.

Các thành phần ở đây có hành vi thực, có kiểm thử; không tuyên bố tăng tốc
GPU hay định dạng ONNX khi chưa triển khai.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from .classical import BaseEstimator, _as_rows
from .data import DataLoader
from .losses import cross_entropy
from .nn import Module
from .random import Generator, default_generator
from .serialization import (
    build_model,
    load_checkpoint,
    model_spec,
    save_checkpoint,
)
from .tensor import Tensor, no_grad, softmax, tensor

__all__ = [
    "ModelRegistry",
    "ExperimentTracker",
    "HyperparameterSearch",
    "VotingClassifier",
    "VotingRegressor",
    "AveragingRegressor",
    "quantize_tensor",
    "dequantize_tensor",
    "quantize_state_dict",
    "dequantize_state_dict",
    "quantization_report",
    "prune_model",
    "pruning_report",
    "distill",
    "InferenceEngine",
    "export_model",
    "import_model",
]


def _atomic_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:  # noqa: E002  (cleanup file tam roi raise lai)
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _safe_component(value: str, label: str) -> str:
    """Chặn tên/phiên bản chứa đường dẫn để không ghi ra ngoài thư mục registry."""
    text = str(value)
    if not text or text in (".", "..") or "/" in text or "\\" in text or ":" in text:
        raise ValueError(f"{label} không hợp lệ: {value!r}.")
    return text


class ModelRegistry:
    """Quản lý phiên bản model trên đĩa, index JSON nguyên tử."""

    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        self._index: dict[str, Any] = {"models": {}}
        if self.index_path.exists():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("models"), dict):
                self._index = data

    def _flush(self) -> None:
        _atomic_json(self.index_path, self._index)

    def register(
        self,
        name: str,
        model: Module,
        *,
        version: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        name = _safe_component(name, "Tên model")
        chosen = version or f"v{len(self._index['models'].get(name, {}).get('versions', {})) + 1}"
        chosen = _safe_component(chosen, "Phiên bản")
        entry = self._index["models"].setdefault(name, {"versions": {}})
        if chosen in entry["versions"] and not overwrite:
            raise ValueError(f"Phiên bản '{chosen}' đã tồn tại cho model '{name}'.")
        filename = f"{name}__{chosen}.ckpt"
        save_checkpoint(
            self.root / filename,
            model,
            metadata={"name": name, "version": chosen, **dict(metadata or {})},
        )
        entry["versions"][chosen] = {
            "file": filename,
            "metadata": dict(metadata or {}),
            "created_at": time.time(),
            "spec": model_spec(model),
        }
        entry["latest"] = chosen
        self._flush()
        result = dict(entry["versions"][chosen])
        result["name"] = name
        result["version"] = chosen
        return result

    def list(self, name: str | None = None) -> Any:
        if name is None:
            return {key: sorted(value["versions"]) for key, value in self._index["models"].items()}
        if name not in self._index["models"]:
            raise KeyError(f"Không có model '{name}' trong registry.")
        return sorted(self._index["models"][name]["versions"])

    def latest(self, name: str) -> str:
        if name not in self._index["models"]:
            raise KeyError(f"Không có model '{name}' trong registry.")
        return self._index["models"][name]["latest"]

    def get(self, name: str, version: str | None = None) -> tuple[Module, dict[str, Any]]:
        if name not in self._index["models"]:
            raise KeyError(f"Không có model '{name}' trong registry.")
        entry = self._index["models"][name]
        chosen = version or entry["latest"]
        if chosen not in entry["versions"]:
            raise KeyError(f"Không có phiên bản '{chosen}' cho model '{name}'.")
        info = entry["versions"][chosen]
        model = build_model(info["spec"])
        data = load_checkpoint(self.root / info["file"], model=model)
        return model, {"version": chosen, "metadata": data.get("metadata", {}), "info": info}

    def delete(self, name: str, version: str) -> None:
        if name not in self._index["models"]:
            raise KeyError(f"Không có model '{name}'.")
        entry = self._index["models"][name]
        if version not in entry["versions"]:
            raise KeyError(f"Không có phiên bản '{version}'.")
        path = self.root / entry["versions"][version]["file"]
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        del entry["versions"][version]
        if entry["latest"] == version:
            entry["latest"] = sorted(entry["versions"])[-1] if entry["versions"] else None
        self._flush()


class ExperimentTracker:
    """Theo dõi run huấn luyện trong thư mục, metrics ghi JSONL."""

    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.current: dict[str, Any] | None = None

    def start_run(self, name: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}-{safe}"
        suffix = 1
        while (self.root / run_id).exists():
            suffix += 1
            run_id = f"{stamp}-{safe}-{suffix}"
        directory = self.root / run_id
        directory.mkdir(parents=True)
        self.current = {
            "id": run_id,
            "name": name,
            "directory": directory,
            "start": time.time(),
            "params": dict(params or {}),
        }
        _atomic_json(directory / "run.json", {
            "id": run_id,
            "name": name,
            "params": dict(params or {}),
            "start": self.current["start"],
        })
        return self.current

    def log(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        if self.current is None:
            raise RuntimeError("Chưa start_run().")
        row = {"time": time.time(), **dict(metrics)}
        if step is not None:
            row["step"] = int(step)
        with (self.current["directory"] / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def end(self, status: str = "completed") -> pathlib.Path:
        if self.current is None:
            raise RuntimeError("Chưa start_run().")
        payload = {
            "id": self.current["id"],
            "status": status,
            "end": time.time(),
        }
        _atomic_json(self.current["directory"] / "end.json", payload)
        directory = self.current["directory"]
        self.current = None
        return directory

    def list_runs(self) -> list[dict[str, Any]]:
        result = []
        for directory in sorted(self.root.iterdir()):
            run_file = directory / "run.json"
            if run_file.is_file():
                result.append(json.loads(run_file.read_text(encoding="utf-8")))
        return result

    def load_run(self, run_id: str) -> dict[str, Any]:
        run_id = _safe_component(run_id, "run_id")
        directory = self.root / run_id
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        metrics = []
        metric_file = directory / "metrics.jsonl"
        if metric_file.exists():
            metrics = [
                json.loads(line)
                for line in metric_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        run["metrics"] = metrics
        end_file = directory / "end.json"
        run["end"] = (
            json.loads(end_file.read_text(encoding="utf-8")) if end_file.exists() else None
        )
        return run

    def best(self, metric: str, mode: str = "min") -> dict[str, Any] | None:
        best_record = None
        best_value = math.inf if mode == "min" else -math.inf
        for run in self.list_runs():
            try:
                data = self.load_run(run["id"])
            except (OSError, ValueError, KeyError):
                continue
            for row in data.get("metrics", []):
                value = row.get(metric)
                if value is None:
                    continue
                if (mode == "min" and value < best_value) or (
                    mode == "max" and value > best_value
                ):
                    best_value = value
                    best_record = {"run": data, "metric": metric, "value": value, "row": row}
        return best_record


class HyperparameterSearch:
    def __init__(self, mode: str = "random", seed: int | None = None) -> None:
        if mode not in ("random", "grid"):
            raise ValueError("mode phải là random hoặc grid.")
        self.mode = mode
        self.generator = Generator(seed)

    def _combinations(self, space: Mapping[str, Sequence[Any]]) -> Iterable[dict[str, Any]]:
        if not space:
            yield {}
            return
        keys = list(space)
        if any(not values for values in space.values()):
            raise ValueError("Mỗi chiều không gian HPO cần ít nhất một giá trị.")
        def visit(index: int, current: dict[str, Any]):
            if index == len(keys):
                yield dict(current)
                return
            key = keys[index]
            for value in space[key]:
                current[key] = value
                yield from visit(index + 1, current)
        yield from visit(0, {})

    def run(
        self,
        space: Mapping[str, Sequence[Any]],
        train: Callable[[dict[str, Any]], float],
        *,
        max_trials: int | None = None,
        mode: str = "min",
    ) -> dict[str, Any]:
        if mode not in ("min", "max"):
            raise ValueError("mode phải là min hoặc max.")
        if max_trials is not None and max_trials <= 0:
            raise ValueError("max_trials phải dương.")
        candidates = list(self._combinations(space))
        if not candidates:
            raise ValueError("Không có tổ hợp hyperparameter nào để chạy.")
        if self.mode == "random":
            self.generator.shuffle(candidates)
        if max_trials is not None:
            candidates = candidates[:max_trials]
        results = []
        best = None
        best_score = math.inf if mode == "min" else -math.inf
        for params in candidates:
            score = float(train(dict(params)))
            if not math.isfinite(score):
                raise ValueError(f"HPO nhận điểm không hữu hạn: {score}.")
            results.append({"params": params, "score": score})
            if (mode == "min" and score < best_score) or (mode == "max" and score > best_score):
                best_score = score
                best = params
        return {"best_params": best, "best_score": best_score, "results": results}


# ─────────────────────────────────────────────────────────────────────────────
# Ensemble
# ─────────────────────────────────────────────────────────────────────────────


class VotingClassifier(BaseEstimator):
    def __init__(self, estimators: Sequence[Any], voting: str = "hard", weights: Sequence[float] | None = None) -> None:
        if voting not in ("hard", "soft"):
            raise ValueError("voting phải là hard hoặc soft.")
        if not estimators:
            raise ValueError("Cần ít nhất một estimator.")
        if weights is not None and len(weights) != len(estimators):
            raise ValueError("Số weights phải bằng số estimator.")
        chosen_weights = list(weights) if weights is not None else [1.0] * len(estimators)
        if any(weight < 0 for weight in chosen_weights) or sum(chosen_weights) <= 0:
            raise ValueError("weights phải không âm và có tổng dương.")
        self.estimators = list(estimators)
        self.voting = voting
        self.weights = chosen_weights

    def fit(self, X: Any, y: Any) -> "VotingClassifier":
        for estimator in self.estimators:
            estimator.fit(X, y)
        return self

    def predict(self, X: Any) -> list[Any]:
        rows = _as_rows(X)
        if self.voting == "hard":
            votes = [estimator.predict(X) for estimator in self.estimators]
            output = []
            for index in range(len(rows)):
                scores: dict[Any, float] = {}
                for weight, prediction in zip(self.weights, votes):
                    scores[prediction[index]] = scores.get(prediction[index], 0.0) + weight
                output.append(max(scores, key=lambda key: scores[key]))
            return output
        probabilities = self.predict_proba(X)
        classes = self.estimators[0].classes_
        return [classes[max(range(len(row)), key=lambda i: row[i])] for row in probabilities]

    def predict_proba(self, X: Any) -> list[list[float]]:
        rows = _as_rows(X)
        classes = list(self.estimators[0].classes_)
        total_weight = sum(self.weights)
        output = [[0.0] * len(classes) for _ in rows]
        for weight, estimator in zip(self.weights, self.estimators):
            probabilities = estimator.predict_proba(X)
            estimator_classes = list(estimator.classes_)
            mapping = [estimator_classes.index(label) for label in classes]
            for row_index, row in enumerate(probabilities):
                for position, source in enumerate(mapping):
                    output[row_index][position] += weight * row[source] / total_weight
        return output

    def state_dict(self) -> dict[str, Any]:
        return {
            "voting": self.voting,
            "weights": self.weights,
            "estimators": [
                {"type": type(item).__name__, "state": item.state_dict()}
                for item in self.estimators
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.voting = str(state["voting"])
        self.weights = [float(v) for v in state["weights"]]
        from .classical import _ESTIMATORS

        if len(state["estimators"]) != len(self.weights):
            raise ValueError("Số estimator trong state không khớp weights.")
        self.estimators = []
        for item in state["estimators"]:
            cls = _ESTIMATORS.get(item.get("type"))
            if cls is None:
                raise ValueError(f"Estimator không hỗ trợ: {item.get('type')!r}.")
            estimator = cls()
            estimator.load_state_dict(item["state"])
            self.estimators.append(estimator)


class VotingRegressor(VotingClassifier):
    def predict(self, X: Any) -> list[float]:
        rows = _as_rows(X)
        predictions = [estimator.predict(X) for estimator in self.estimators]
        total = sum(self.weights)
        return [
            sum(weight * values[index] for weight, values in zip(self.weights, predictions)) / total
            for index in range(len(rows))
        ]

    def predict_proba(self, X: Any) -> list[list[float]]:
        raise NotImplementedError("VotingRegressor không có predict_proba.")


class AveragingRegressor(VotingRegressor):
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Quantization
# ─────────────────────────────────────────────────────────────────────────────


def quantize_tensor(value: Tensor, bits: int = 8) -> dict[str, Any]:
    """Lượng tử hóa đối xứng theo tensor; trả về mã, scale và metadata."""
    if bits not in (4, 8):
        raise ValueError("Chỉ hỗ trợ quantization 4 hoặc 8 bit.")
    data = value._contiguous_data()
    if not data:
        return {"bits": bits, "scale": 1.0, "codes": [], "shape": list(value.shape), "dtype": value.dtype}
    limit = (1 << (bits - 1)) - 1
    maximum = max(abs(v) for v in data)
    scale = maximum / limit if maximum else 1.0
    codes = [max(-limit - 1, min(limit, round(v / scale))) for v in data]
    return {
        "bits": bits,
        "scale": float(scale),
        "codes": [int(v) for v in codes],
        "shape": list(value.shape),
        "dtype": value.dtype,
    }


def dequantize_tensor(quantized: Mapping[str, Any]) -> Tensor:
    scale = float(quantized["scale"])
    codes = quantized["codes"]
    return Tensor(
        [float(code) * scale for code in codes],
        shape=tuple(int(v) for v in quantized["shape"]),
        dtype=str(quantized.get("dtype", "float64")),
    )


def quantize_state_dict(state: Mapping[str, Any], bits: int = 8) -> dict[str, Any]:
    result = {"bits": bits, "tensors": {}, "passthrough": {}}
    for name, payload in state.items():
        if not isinstance(payload, dict) or "data" not in payload:
            raise ValueError(f"state_dict['{name}'] không hợp lệ.")
        original = tensor(payload["data"], shape=payload["shape"], dtype=payload.get("dtype", "float64"))
        if original.dtype not in ("float32", "float64"):
            result["passthrough"][name] = payload
            continue
        result["tensors"][name] = quantize_tensor(original, bits)
    return result


def dequantize_state_dict(quantized: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, payload in quantized.get("passthrough", {}).items():
        result[name] = payload
    for name, payload in quantized.get("tensors", {}).items():
        value = dequantize_tensor(payload)
        result[name] = {
            "shape": list(value.shape),
            "dtype": value.dtype,
            "data": value.tolist(),
        }
    return result


def quantization_report(original: Mapping[str, Any], quantized: Mapping[str, Any]) -> dict[str, Any]:
    """Sai số lượng tử và tỉ lệ kích thước biểu diễn (không phải tốc độ)."""
    total = 0
    absolute_error = 0.0
    maximum_error = 0.0
    original_bytes = 0
    quantized_bytes = 0
    for name, payload in original.items():
        if name not in quantized.get("tensors", {}):
            continue
        value = tensor(payload["data"], shape=payload["shape"])
        restored = dequantize_tensor(quantized["tensors"][name])
        for a, b in zip(value._contiguous_data(), restored._contiguous_data()):
            absolute_error += abs(a - b)
            maximum_error = max(maximum_error, abs(a - b))
            total += 1
        bytes_per_value = 4 if value.dtype == "float32" else 8
        original_bytes += value.numel * bytes_per_value
        quantized_bytes += value.numel * quantized["bits"] / 8
    return {
        "elements": total,
        "mean_absolute_error": absolute_error / total if total else 0.0,
        "max_absolute_error": maximum_error,
        "original_bytes_estimate": int(original_bytes),
        "quantized_bytes_estimate": int(math.ceil(quantized_bytes)),
        "compression_ratio": (original_bytes / quantized_bytes) if quantized_bytes else 1.0,
        "bits": quantized.get("bits"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pruning
# ─────────────────────────────────────────────────────────────────────────────


def prune_model(
    model: Module,
    amount: float = 0.5,
    *,
    method: str = "magnitude",
    generator: Generator | None = None,
) -> dict[str, Tensor]:
    """Đặt một tỉ lệ trọng số nhỏ nhất (hoặc ngẫu nhiên) về 0; trả về mask."""
    if not 0.0 <= amount < 1.0:
        raise ValueError("amount phải trong [0, 1).")
    if method not in ("magnitude", "random"):
        raise ValueError("method phải là magnitude hoặc random.")
    rng = generator or default_generator()
    masks: dict[str, Tensor] = {}
    with no_grad():
        for name, parameter in model.named_parameters():
            values = parameter._contiguous_data()
            count = int(len(values) * amount)
            if count <= 0:
                masks[name] = Tensor([1.0] * len(values), shape=parameter.shape)
                continue
            if method == "magnitude":
                order = sorted(range(len(values)), key=lambda index: abs(values[index]))
                chosen = set(order[:count])
            else:
                indices = list(range(len(values)))
                rng.shuffle(indices)
                chosen = set(indices[:count])
            mask = [0.0 if index in chosen else 1.0 for index in range(len(values))]
            parameter._data = [v * m for v, m in zip(values, mask)]
            masks[name] = Tensor(mask, shape=parameter.shape)
    return masks


def pruning_report(model: Module, masks: Mapping[str, Tensor]) -> dict[str, Any]:
    total = sum(parameter.numel for parameter in model.parameters())
    removed = sum(
        int(sum(1 for value in mask._contiguous_data() if value == 0.0))
        for mask in masks.values()
    )
    return {
        "parameters": total,
        "pruned": removed,
        "sparsity": removed / total if total else 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Knowledge distillation
# ─────────────────────────────────────────────────────────────────────────────


def distill(
    teacher: Module,
    student: Module,
    train_data: Any,
    epochs: int = 10,
    *,
    temperature: float = 2.0,
    alpha: float = 0.5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    optimizer: Any | None = None,
    seed: int | None = None,
) -> list[dict[str, float]]:
    """Chưng cất kiến thức với soft targets; trả về lịch sử loss."""
    from .data import TensorDataset
    from .optim import Adam
    from .tensor import log_softmax

    if temperature <= 0:
        raise ValueError("temperature phải dương.")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha phải trong [0, 1].")
    if epochs <= 0:
        raise ValueError("epochs phải dương.")
    generator = Generator(seed) if seed is not None else default_generator()
    if isinstance(train_data, DataLoader):
        loader = train_data
    elif isinstance(train_data, (tuple, list)) and train_data and all(
        isinstance(item, Tensor) for item in train_data
    ):
        loader = DataLoader(
            TensorDataset(*train_data), batch_size, True, False, generator
        )
    else:
        loader = DataLoader(train_data, batch_size, True, False, generator)
    optimizer = optimizer or Adam(student.parameters(), lr=learning_rate)
    teacher.eval()
    history = []
    for epoch in range(epochs):
        student.train()
        total = 0.0
        count = 0
        for batch in loader:
            if isinstance(batch, (tuple, list)) and len(batch) >= 2:
                inputs, labels = batch[0], batch[1]
            else:
                raise ValueError("Distillation cần batch (đầu vào, nhãn).")
            with no_grad():
                teacher_logits = teacher(inputs)
                if isinstance(teacher_logits, tuple):
                    teacher_logits = teacher_logits[0]
            student_logits = student(inputs)
            soft_teacher = softmax(teacher_logits / temperature, axis=-1)
            soft_student = log_softmax(student_logits / temperature, axis=-1)
            soft_loss = -(soft_teacher * soft_student).sum(axis=-1).mean() * (temperature * temperature)
            hard_loss = cross_entropy(student_logits, labels)
            loss = alpha * soft_loss + (1.0 - alpha) * hard_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            size = labels.shape[0] if isinstance(labels, Tensor) and labels.ndim else 1
            total += float(loss.item()) * size
            count += size
        history.append({"epoch": float(epoch + 1), "loss": total / count if count else 0.0})
    return history


# ─────────────────────────────────────────────────────────────────────────────
# Inference engine & export
# ─────────────────────────────────────────────────────────────────────────────


class InferenceEngine:
    """Bọc model ở chế độ eval, đo latency thực và hỗ trợ batch."""

    def __init__(self, model: Module, batch_size: int = 64) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size phải dương.")
        self.model = model
        self.model.eval()
        self.batch_size = int(batch_size)
        self.last_latency_ms: float | None = None

    def predict(self, inputs: Tensor | Any) -> Tensor:
        value = inputs if isinstance(inputs, Tensor) else tensor(inputs)
        if value.ndim == 0 or value.shape[0] == 0:
            raise ValueError("InferenceEngine.predict cần ít nhất một mẫu.")
        start = time.perf_counter()
        outputs = []
        with no_grad():
            for offset in range(0, value.shape[0], self.batch_size):
                chunk = value[offset : offset + self.batch_size]
                result = self.model(chunk)
                if isinstance(result, tuple):
                    result = result[0]
                outputs.append(result)
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        from .tensor import cat

        return cat(outputs, axis=0) if len(outputs) > 1 else outputs[0]

    def warmup(self, sample: Tensor, iterations: int = 3) -> None:
        if iterations <= 0:
            raise ValueError("iterations phải dương.")
        with no_grad():
            for _ in range(iterations):
                self.model(sample)

    def benchmark(self, sample: Tensor, iterations: int = 50) -> dict[str, float]:
        if iterations <= 0:
            raise ValueError("iterations phải dương.")
        self.warmup(sample)
        start = time.perf_counter()
        with no_grad():
            for _ in range(iterations):
                self.model(sample)
        elapsed = time.perf_counter() - start
        return {
            "iterations": iterations,
            "total_ms": elapsed * 1000.0,
            "mean_ms": elapsed * 1000.0 / iterations,
            "throughput_samples_per_second": sample.shape[0] * iterations / elapsed
            if elapsed
            else 0.0,
        }


def export_model(path: str | pathlib.Path, model: Module, metadata: Mapping[str, Any] | None = None) -> pathlib.Path:
    """Xuất checkpoint trao đổi (JSON + spec + state)."""
    return save_checkpoint(path, model, metadata=metadata)


def import_model(path: str | pathlib.Path, model: Module | None = None) -> Module:
    data = load_checkpoint(path)
    if data.get("legacy"):
        raise ValueError("Checkpoint cũ; hãy migrate bằng serialization.migrate_legacy_model.")
    if model is None:
        spec = (data.get("model") or {}).get("spec")
        if not spec:
            raise ValueError("Checkpoint thiếu spec để dựng model.")
        model = build_model(spec)
    payload = data.get("model")
    if not isinstance(payload, dict) or "state" not in payload:
        raise ValueError("Checkpoint thiếu trạng thái model.")
    model.load_state_dict(payload["state"])
    return model
