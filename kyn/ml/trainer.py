"""Training Engine: mini-batch, validation, early stopping, checkpoint, callback."""

from __future__ import annotations

import copy
import math
import pathlib
from typing import Any, Callable, Mapping, Sequence

from .data import DataLoader, Dataset, TensorDataset, random_split, train_test_split
from .losses import mse_loss
from .nn import Module
from .optim import Optimizer, build_optimizer
from .random import Generator, default_generator, manual_seed
from .serialization import load_checkpoint, save_checkpoint
from .tensor import Tensor, no_grad, tensor

__all__ = [
    "History",
    "Callback",
    "EarlyStopping",
    "ModelCheckpoint",
    "LRSchedulerCallback",
    "Trainer",
    "seed_everything",
]


def seed_everything(seed: int) -> Generator:
    """Đặt seed cho generator mặc định của framework."""
    return manual_seed(int(seed))


class History:
    """Lịch sử huấn luyện theo epoch, dễ serialize."""

    def __init__(self) -> None:
        self.epochs: list[dict[str, Any]] = []
        self._columns: set[str] = {"epoch"}

    def record(self, epoch: int, values: Mapping[str, float]) -> None:
        row: dict[str, Any] = {"epoch": int(epoch)}
        for key, value in values.items():
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"Metric '{key}' không hữu hạn: {number}.")
            row[key] = number
            self._columns.add(key)
        self.epochs.append(row)

    @property
    def columns(self) -> list[str]:
        return sorted(self._columns)

    def __len__(self) -> int:
        return len(self.epochs)

    def __getitem__(self, key: str) -> list[float]:
        return [row[key] for row in self.epochs if key in row]

    def last(self, key: str | None = None) -> Any:
        if not self.epochs:
            return None
        return self.epochs[-1] if key is None else self.epochs[-1].get(key)

    def best(self, key: str, mode: str = "min") -> float | None:
        if mode not in ("min", "max"):
            raise ValueError("mode phải là 'min' hoặc 'max'.")
        values = self[key]
        if not values:
            return None
        return min(values) if mode == "min" else max(values)

    def to_dict(self) -> dict[str, Any]:
        return {"epochs": copy.deepcopy(self.epochs)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "History":
        history = cls()
        for row in data.get("epochs", []):
            history.record(int(row.get("epoch", len(history) + 1)), {
                key: value for key, value in row.items() if key != "epoch"
            })
        return history

    def __repr__(self) -> str:
        return f"History(epochs={len(self.epochs)}, columns={self.columns})"


class Callback:
    def on_train_begin(self, trainer: "Trainer") -> None: ...
    def on_train_end(self, trainer: "Trainer") -> None: ...
    def on_epoch_begin(self, trainer: "Trainer", epoch: int) -> None: ...
    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict[str, float]) -> None: ...


class EarlyStopping(Callback):
    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "min",
        restore_best_weights: bool = True,
    ) -> None:
        if patience < 0:
            raise ValueError("patience không được âm.")
        if mode not in ("min", "max"):
            raise ValueError("mode phải là 'min' hoặc 'max'.")
        self.monitor = monitor
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.restore_best_weights = bool(restore_best_weights)
        self.best: float | None = None
        self.best_state: dict[str, Any] | None = None
        self.wait = 0
        self.stopped_epoch = 0

    def _better(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def on_train_end(self, trainer: "Trainer") -> None:
        if self.restore_best_weights and self.best_state is not None:
            trainer.model.load_state_dict(self.best_state)

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict[str, float]) -> None:
        if self.monitor not in logs:
            raise KeyError(f"EarlyStopping không thấy metric '{self.monitor}'.")
        value = logs[self.monitor]
        if self._better(value):
            self.best = value
            self.wait = 0
            if self.restore_best_weights:
                self.best_state = copy.deepcopy(trainer.model.state_dict())
        else:
            self.wait += 1
            if self.wait >= self.patience:
                trainer.should_stop = True
                self.stopped_epoch = epoch
                if self.restore_best_weights and self.best_state is not None:
                    trainer.model.load_state_dict(self.best_state)


class ModelCheckpoint(Callback):
    def __init__(
        self,
        path: str | pathlib.Path,
        monitor: str = "val_loss",
        mode: str = "min",
        save_best_only: bool = True,
        min_delta: float = 0.0,
    ) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode phải là 'min' hoặc 'max'.")
        self.path = pathlib.Path(path)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = bool(save_best_only)
        self.min_delta = float(min_delta)
        self.best: float | None = None

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict[str, float]) -> None:
        value = logs.get(self.monitor)
        if value is None:
            return
        improved = (
            self.best is None
            or (value < self.best - self.min_delta if self.mode == "min" else value > self.best + self.min_delta)
        )
        if not self.save_best_only or improved:
            if improved:
                self.best = value
            trainer.save_checkpoint(
                self.path,
                metadata={"epoch": epoch, "metrics": dict(logs), "monitor": self.monitor},
            )


class LRSchedulerCallback(Callback):
    def __init__(self, scheduler: Any, monitor: str | None = None) -> None:
        self.scheduler = scheduler
        self.monitor = monitor

    def on_epoch_end(self, trainer: "Trainer", epoch: int, logs: dict[str, float]) -> None:
        if self.monitor is not None:
            if self.monitor not in logs:
                raise KeyError(f"Scheduler cần metric '{self.monitor}'.")
            self.scheduler.step(logs[self.monitor])
        else:
            self.scheduler.step()


class _SequenceDataset(Dataset):
    def __init__(self, items: Sequence[Any]) -> None:
        if not items:
            raise ValueError("Dataset rỗng.")
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Any:
        item = self.items[index]
        if isinstance(item, tuple):
            return tuple(value if isinstance(value, Tensor) else tensor(value) for value in item)
        return item if isinstance(item, Tensor) else tensor(item)


def _make_loader(
    data: Any,
    batch_size: int,
    shuffle: bool,
    generator: Generator | None,
    drop_last: bool = False,
) -> DataLoader:
    if isinstance(data, DataLoader):
        return data
    if isinstance(data, Dataset):
        return DataLoader(data, batch_size, shuffle, drop_last, generator)
    if isinstance(data, Tensor):
        return DataLoader(TensorDataset(data), batch_size, shuffle, drop_last, generator)
    if isinstance(data, Mapping) and all(isinstance(v, Tensor) for v in data.values()):
        return DataLoader(
            TensorDataset(*data.values()), batch_size, shuffle, drop_last, generator
        )
    if isinstance(data, (tuple, list)) and data and all(
        isinstance(item, (Tensor, list, tuple)) for item in data
    ):
        # Heuristic: danh sách tensor -> TensorDataset; danh sách mẫu -> SequenceDataset.
        if all(isinstance(item, Tensor) for item in data):
            return DataLoader(TensorDataset(*data), batch_size, shuffle, drop_last, generator)
    return DataLoader(_SequenceDataset(list(data)), batch_size, shuffle, drop_last, generator)


def _split_batch(batch: Any) -> tuple[Any, Any]:
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]
    if isinstance(batch, Mapping):
        inputs = batch.get("x", batch.get("input"))
        targets = batch.get("y", batch.get("target", batch.get("label")))
        if inputs is None or targets is None:
            raise ValueError("Batch dict cần khóa x/input và y/target/label.")
        return inputs, targets
    raise ValueError("Batch phải là (đầu vào, nhãn) hoặc dict có x/y.")


def _first_output(value: Any) -> Tensor:
    if isinstance(value, Tensor):
        return value
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], Tensor):
        return value[0]
    raise TypeError("Model phải trả về Tensor hoặc tuple có Tensor đầu tiên.")


class Trainer:
    """Vòng huấn luyện đầy đủ, không buộc người dùng tự viết cập nhật trọng số."""

    def __init__(
        self,
        model: Module,
        optimizer: Optimizer | None = None,
        loss_fn: Callable[[Tensor, Any], Tensor] | None = None,
        *,
        metrics: Mapping[str, Callable[[Any, Any], float]] | None = None,
        seed: int | None = None,
        gradient_accumulation: int = 1,
        max_grad_norm: float | None = None,
        callbacks: Sequence[Callback] | None = None,
        scheduler: Any | None = None,
        verbose: bool = True,
    ) -> None:
        if not isinstance(model, Module):
            raise TypeError("Trainer cần model là Module.")
        if gradient_accumulation <= 0:
            raise ValueError("gradient_accumulation phải dương.")
        self.model = model
        if seed is not None:
            manual_seed(seed)
            self.generator = Generator(seed)
        else:
            self.generator = default_generator()
        self.optimizer = optimizer or build_optimizer(
            "adam", model.parameters(), lr=1e-3
        )
        self.loss_fn = loss_fn or mse_loss
        self.metrics = dict(metrics or {})
        self.gradient_accumulation = int(gradient_accumulation)
        self.max_grad_norm = max_grad_norm
        self.callbacks = list(callbacks or [])
        self.scheduler = scheduler
        self.verbose = bool(verbose)
        self.history = History()
        self.should_stop = False
        self.current_epoch = 0

    # ── Đánh giá ────────────────────────────────────────────────────────

    def evaluate(self, data: Any, batch_size: int = 128) -> dict[str, float]:
        loader = _make_loader(data, batch_size, False, self.generator)
        if len(loader) == 0:
            raise ValueError("Tập đánh giá rỗng.")
        self.model.eval()
        total_loss = 0.0
        total = 0
        predictions: list[Any] = []
        targets: list[Any] = []
        with no_grad():
            for batch in loader:
                inputs, labels = _split_batch(batch)
                output = _first_output(self.model(inputs))
                loss = self.loss_fn(output, labels)
                batch_size_actual = _batch_length(labels)
                total_loss += float(loss.item()) * batch_size_actual
                total += batch_size_actual
                predictions.append(_detach_output(output))
                targets.append(_detach_output(labels))
        result = {"loss": total_loss / total if total else 0.0}
        for name, function in self.metrics.items():
            result[name] = float(function(_concat(predictions), _concat(targets)))
        return result

    def predict(self, data: Any, batch_size: int = 128) -> Tensor:
        loader = _make_loader(data, batch_size, False, self.generator)
        self.model.eval()
        outputs = []
        with no_grad():
            for batch in loader:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                outputs.append(_detach_output(_first_output(self.model(inputs))))
        return _concat(outputs) if outputs else Tensor([])

    def predict_proba(self, data: Any, batch_size: int = 128) -> Tensor:
        from .tensor import softmax

        output = self.predict(data, batch_size)
        if output.ndim != 2:
            raise ValueError("predict_proba cần đầu ra 2 chiều (mẫu, lớp).")
        return softmax(output, axis=-1)

    # ── Huấn luyện ─────────────────────────────────────────────────────

    def fit(
        self,
        train_data: Any,
        epochs: int = 50,
        *,
        batch_size: int = 32,
        validation_data: Any | None = None,
        validation_split: float = 0.0,
        shuffle: bool = True,
        drop_last: bool = False,
        callbacks: Sequence[Callback] | None = None,
        start_epoch: int = 0,
    ) -> History:
        if epochs <= 0:
            raise ValueError("epochs phải dương.")
        if start_epoch < 0:
            raise ValueError("start_epoch không được âm.")
        if validation_data is not None and validation_split:
            raise ValueError("Chỉ dùng một trong validation_data hoặc validation_split.")
        train_source = train_data
        val_source = validation_data
        if validation_split:
            if not 0.0 < validation_split < 1.0:
                raise ValueError("validation_split phải trong (0, 1).")
            if isinstance(train_data, (tuple, list)) and train_data and all(
                isinstance(item, Tensor) for item in train_data
            ):
                arrays = train_test_split(
                    *train_data,
                    test_size=validation_split,
                    shuffle=shuffle,
                    generator=self.generator,
                )
                count = len(train_data)
                train_source = tuple(arrays[:count])
                val_source = tuple(arrays[count:])
            elif isinstance(train_data, Dataset):
                if not hasattr(train_data, "__len__"):
                    raise TypeError("validation_split cần dataset có __len__.")
                val_size = max(1, int(round(len(train_data) * validation_split)))  # type: ignore[arg-type]
                train_size = len(train_data) - val_size  # type: ignore[arg-type]
                if train_size <= 0:
                    raise ValueError("validation_split quá lớn cho dataset.")
                parts = random_split(train_data, [train_size, val_size], self.generator)
                train_source, val_source = parts[0], parts[1]
            else:
                raise TypeError(
                    "validation_split chỉ hỗ trợ tuple tensor hoặc Dataset."
                )
        loader = _make_loader(train_source, batch_size, shuffle, self.generator, drop_last)
        if len(loader) == 0:
            raise ValueError("Tập huấn luyện rỗng hoặc drop_last loại bỏ toàn bộ mẫu.")
        val_loader = (
            _make_loader(val_source, batch_size, False, self.generator)
            if val_source is not None
            else None
        )
        active = list(self.callbacks) + list(callbacks or [])
        for callback in active:
            callback.on_train_begin(self)
        self.should_stop = False
        for epoch_index in range(start_epoch, start_epoch + epochs):
            self.current_epoch = epoch_index
            for callback in active:
                callback.on_epoch_begin(self, epoch_index)
            self.model.train()
            total_loss = 0.0
            total = 0
            self.optimizer.zero_grad()
            step_in_accumulation = 0
            train_predictions: list[Any] = []
            train_targets: list[Any] = []
            for batch in loader:
                inputs, labels = _split_batch(batch)
                output = _first_output(self.model(inputs))
                loss = self.loss_fn(output, labels)
                scaled = loss / self.gradient_accumulation
                scaled.backward()
                size = _batch_length(labels)
                total_loss += float(loss.item()) * size
                total += size
                step_in_accumulation += 1
                if step_in_accumulation >= self.gradient_accumulation:
                    if self.max_grad_norm is not None:
                        from .optim import clip_grad_norm_

                        clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    step_in_accumulation = 0
                for prediction, target in zip(_split_outputs(output), _split_outputs(labels)):
                    train_predictions.append(_detach_output(prediction))
                    train_targets.append(_detach_output(target))
            if step_in_accumulation and total:
                # Các batch cuối có thể ít hơn gradient_accumulation; chuẩn hóa
                # lại để bước cập nhật cuối vẫn là trung bình, không bị nhỏ hơn.
                if step_in_accumulation < self.gradient_accumulation:
                    adjustment = self.gradient_accumulation / step_in_accumulation
                    with no_grad():
                        for parameter in self.model.parameters():
                            if parameter.grad is not None:
                                parameter.grad._data = [
                                    value * adjustment
                                    for value in parameter.grad._contiguous_data()
                                ]
                if self.max_grad_norm is not None:
                    from .optim import clip_grad_norm_

                    clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.optimizer.zero_grad()
            logs: dict[str, float] = {
                "loss": total_loss / total if total else 0.0,
            }
            for name, function in self.metrics.items():
                logs[name] = float(
                    function(_concat(train_predictions), _concat(train_targets))
                )
            if val_loader is not None:
                validation = self.evaluate(val_loader, batch_size)
                logs["val_loss"] = validation.pop("loss")
                logs.update({f"val_{key}": value for key, value in validation.items()})
            for name, group in _group_parameter_lrs(self.optimizer).items():
                logs[name] = group
            if self.scheduler is not None:
                if any(isinstance(callback, LRSchedulerCallback) for callback in active):
                    pass
                else:
                    monitor = getattr(self.scheduler, "monitor", None)
                    if monitor:
                        if monitor not in logs:
                            raise KeyError(f"Scheduler cần metric '{monitor}'.")
                        self.scheduler.step(logs[monitor])
                    else:
                        self.scheduler.step()
            self.history.record(epoch_index + 1, logs)
            for callback in active:
                callback.on_epoch_end(self, epoch_index + 1, logs)
                if self.should_stop:
                    break
            if self.verbose:
                parts = [f"epoch {epoch_index + 1}"] + [
                    f"{key}={value:.6g}" for key, value in logs.items()
                ]
                print(" | ".join(parts))
            if self.should_stop:
                break
        for callback in active:
            callback.on_train_end(self)
        return self.history

    # ── Checkpoint ─────────────────────────────────────────────────────

    def save_checkpoint(
        self, path: str | pathlib.Path, metadata: Mapping[str, Any] | None = None
    ) -> pathlib.Path:
        payload = {
            "epoch": self.current_epoch,
            "history": self.history.to_dict(),
            "seed": getattr(self.generator, "seed_value", None),
        }
        if metadata:
            payload.update(metadata)
        return save_checkpoint(
            path, self.model, optimizer=self.optimizer, metadata=payload
        )

    def load_checkpoint(
        self, path: str | pathlib.Path, strict: bool = True
    ) -> dict[str, Any]:
        info = load_checkpoint(
            path, model=self.model, optimizer=self.optimizer, strict=strict
        )
        metadata = info.get("metadata") or {}
        if "history" in metadata:
            self.history = History.from_dict(metadata["history"])
        if "epoch" in metadata:
            self.current_epoch = int(metadata["epoch"])
        return info


def _batch_length(value: Any) -> int:
    if isinstance(value, Tensor):
        return value.shape[0] if value.ndim else 1
    if isinstance(value, (list, tuple)):
        return len(value)
    return 1


def _split_outputs(value: Any) -> list[Any]:
    if isinstance(value, Tensor):
        return [value]
    if isinstance(value, (tuple, list)):
        return list(value)
    return [value]


def _detach_output(value: Any) -> Tensor:
    if isinstance(value, Tensor):
        return value.detach().clone()
    return tensor(value)


def _concat(values: list[Any]) -> Any:
    if not values:
        return Tensor([])
    if all(isinstance(value, Tensor) for value in values):
        from .tensor import cat

        if len(values) == 1:
            return values[0]
        # Chỉ nối các tensor cùng ndim; tensor 0 chiều được stack.
        if values[0].ndim == 0:
            from .tensor import stack

            return stack(values, axis=0)
        return cat(values, axis=0)
    return values


def _group_parameter_lrs(optimizer: Optimizer) -> dict[str, float]:
    result = {"lr": float(optimizer.param_groups[0]["lr"])}
    if len(optimizer.param_groups) > 1:
        for index, group in enumerate(optimizer.param_groups[1:], start=1):
            result[f"lr_group_{index}"] = float(group["lr"])
    return result
