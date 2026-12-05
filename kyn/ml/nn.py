"""Neural Network framework của Kyn ML.

Mọi lớp kế thừa ``Module``, quản lý tham số/buffer, hỗ trợ ``train/eval``,
``state_dict`` và lan truyền ngược qua Autograd. Các lớp convolution, pooling,
RNN, LSTM, GRU và attention đều có forward thực thi đầy đủ; convolution và
pooling có backward viết tay, các lớp còn lại lắp ghép từ phép toán Tensor có
gradient giải tích.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Callable, Iterable, Iterator, Sequence

from .activations import get_activation
from .random import Generator, default_generator
from .tensor import (
    ShapeError,
    Tensor,
    full,
    gather_rows,
    no_grad,
    softmax,
    stack,
    tensor,
    where,
    zeros,
)

__all__ = [
    "Module",
    "Sequential",
    "ModuleList",
    "Linear",
    "Identity",
    "Activation",
    "Flatten",
    "Dropout",
    "BatchNorm1d",
    "BatchNorm2d",
    "Embedding",
    "Conv1d",
    "Conv2d",
    "MaxPool2d",
    "AvgPool2d",
    "RNNCell",
    "LSTMCell",
    "GRUCell",
    "RNN",
    "LSTM",
    "GRU",
    "ScaledDotProductAttention",
    "MultiheadAttention",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
    "uniform_",
    "normal_",
    "zeros_",
    "ones_",
    "calculate_gain",
]


# ─────────────────────────────────────────────────────────────────────────────
# Khởi tạo trọng số
# ─────────────────────────────────────────────────────────────────────────────


def calculate_gain(nonlinearity: str, param: float | None = None) -> float:
    name = str(nonlinearity).lower()
    if name in ("linear", "conv1d", "conv2d", "sigmoid"):
        return 1.0
    if name == "tanh":
        return 5.0 / 3.0
    if name == "relu":
        return math.sqrt(2.0)
    if name == "leaky_relu":
        slope = 0.01 if param is None else float(param)
        return math.sqrt(2.0 / (1.0 + slope * slope))
    if name == "selu":
        return 3.0 / 4.0
    raise ValueError(f"Không hỗ trợ tính gain cho '{nonlinearity}'.")


def _fan_in_out(value: Tensor) -> tuple[int, int]:
    if value.ndim < 2:
        raise ValueError("Khởi tạo trọng số cần tensor ít nhất 2 chiều.")
    receptive = 1
    for size in value.shape[2:]:
        receptive *= size
    fan_in = value.shape[1] * receptive
    fan_out = value.shape[0] * receptive
    return fan_in, fan_out


def uniform_(value: Tensor, low: float = 0.0, high: float = 1.0, generator: Generator | None = None) -> Tensor:
    rng = generator or default_generator()
    with no_grad():
        for offset in range(value.numel):
            value._data[value._offset + offset] = rng.uniform(low, high)
    return value


def normal_(value: Tensor, mean: float = 0.0, std: float = 1.0, generator: Generator | None = None) -> Tensor:
    rng = generator or default_generator()
    with no_grad():
        for offset in range(value.numel):
            value._data[value._offset + offset] = rng.normal(mean, std)
    return value


def zeros_(value: Tensor) -> Tensor:
    return value.zero_()


def ones_(value: Tensor) -> Tensor:
    return value.fill_(1.0)


def xavier_uniform_(value: Tensor, gain: float = 1.0, generator: Generator | None = None) -> Tensor:
    fan_in, fan_out = _fan_in_out(value)
    bound = gain * math.sqrt(6.0 / (fan_in + fan_out))
    return uniform_(value, -bound, bound, generator)


def xavier_normal_(value: Tensor, gain: float = 1.0, generator: Generator | None = None) -> Tensor:
    fan_in, fan_out = _fan_in_out(value)
    std = gain * math.sqrt(2.0 / (fan_in + fan_out))
    return normal_(value, 0.0, std, generator)


def kaiming_uniform_(value: Tensor, a: float = 0.0, mode: str = "fan_in", generator: Generator | None = None) -> Tensor:
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"mode không hợp lệ: {mode!r} (chỉ hỗ trợ 'fan_in' hoặc 'fan_out').")
    fan_in, fan_out = _fan_in_out(value)
    fan = fan_in if mode == "fan_in" else fan_out
    if fan <= 0:
        raise ValueError("fan phải dương để khởi tạo Kaiming.")
    bound = math.sqrt(3.0) * math.sqrt(2.0 / (1.0 + a * a) / fan)
    return uniform_(value, -bound, bound, generator)


def kaiming_normal_(value: Tensor, a: float = 0.0, mode: str = "fan_in", generator: Generator | None = None) -> Tensor:
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"mode không hợp lệ: {mode!r} (chỉ hỗ trợ 'fan_in' hoặc 'fan_out').")
    fan_in, fan_out = _fan_in_out(value)
    fan = fan_in if mode == "fan_in" else fan_out
    if fan <= 0:
        raise ValueError("fan phải dương để khởi tạo Kaiming.")
    std = math.sqrt(2.0 / (1.0 + a * a) / fan)
    return normal_(value, 0.0, std, generator)


# ─────────────────────────────────────────────────────────────────────────────
# Module
# ─────────────────────────────────────────────────────────────────────────────


class Module:
    """Lớp cơ sở cho mọi thành phần mạng nơ-ron."""

    training: bool

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        if isinstance(value, Tensor) and value.requires_grad:
            self._parameters[name] = value
            self._modules.pop(name, None)
            self._buffers.pop(name, None)
        elif isinstance(value, Module):
            self._modules[name] = value
            self._parameters.pop(name, None)
            self._buffers.pop(name, None)
        else:
            # Gán lại một thuộc tính không còn là tham số/module: dọn đăng ký cũ
            # để named_parameters()/state_dict() không còn bóng ma.
            self._parameters.pop(name, None)
            self._modules.pop(name, None)
            self._buffers.pop(name, None)
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        self._buffers.pop(name, None)
        object.__delattr__(self, name)

    def register_buffer(self, name: str, value: Tensor, persistent: bool = True) -> None:
        if not isinstance(value, Tensor):
            value = tensor(value)
        if value.requires_grad:
            value = value.detach()
        self._buffers[name] = value
        object.__setattr__(self, name, value)

    def register_parameter(self, name: str, value: Tensor) -> None:
        if not isinstance(value, Tensor):
            raise TypeError("Tham số phải là Tensor.")
        self._parameters[name] = value
        object.__setattr__(self, name, value)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__}.forward chưa được triển khai.")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def parameters(self, recurse: bool = True) -> Iterator[Tensor]:
        seen: set[int] = set()
        for value in self._parameters.values():
            if id(value) not in seen:
                seen.add(id(value))
                yield value
        if recurse:
            for module in self._modules.values():
                for value in module.parameters(True):
                    if id(value) not in seen:
                        seen.add(id(value))
                        yield value

    def num_parameters(self, only_trainable: bool = True) -> int:
        """Tổng số phần tử tham số (mặc định chỉ tham số cần gradient)."""
        total = 0
        for parameter in self.parameters():
            if only_trainable and not parameter.requires_grad:
                continue
            total += parameter.numel
        return total

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, Tensor]]:
        seen: set[int] = set()
        for name, value in self._parameters.items():
            if id(value) not in seen:
                seen.add(id(value))
                yield (f"{prefix}.{name}" if prefix else name), value
        if recurse:
            for name, module in self._modules.items():
                child = f"{prefix}.{name}" if prefix else name
                for item, value in module.named_parameters(child, True):
                    if id(value) not in seen:
                        seen.add(id(value))
                        yield item, value

    def buffers(self, recurse: bool = True) -> Iterator[Tensor]:
        for value in self._buffers.values():
            yield value
        if recurse:
            for module in self._modules.values():
                yield from module.buffers(True)

    def named_buffers(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, Tensor]]:
        for name, value in self._buffers.items():
            yield (f"{prefix}.{name}" if prefix else name), value
        if recurse:
            for name, module in self._modules.items():
                child = f"{prefix}.{name}" if prefix else name
                yield from module.named_buffers(child, True)

    def children(self) -> Iterator["Module"]:
        yield from self._modules.values()

    def named_children(self) -> Iterator[tuple[str, "Module"]]:
        yield from self._modules.items()

    def modules(self) -> Iterator["Module"]:
        yield self
        for module in self._modules.values():
            yield from module.modules()

    def named_modules(self, prefix: str = "") -> Iterator[tuple[str, "Module"]]:
        yield prefix, self
        for name, module in self._modules.items():
            child = f"{prefix}.{name}" if prefix else name
            yield from module.named_modules(child)

    def train(self, mode: bool = True) -> "Module":
        if not isinstance(mode, bool):
            raise TypeError("train(mode) cần bool.")
        self.training = mode
        for module in self._modules.values():
            module.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.parameters():
            parameter.zero_grad(set_to_none=set_to_none)

    def apply(self, function: Callable[["Module"], None]) -> "Module":
        for module in self.modules():
            function(module)
        return self

    def to(self, dtype: str) -> "Module":
        with no_grad():
            for name, value in list(self._parameters.items()):
                trainable = value.requires_grad
                converted = value.astype(dtype).requires_grad_(trainable)
                self._parameters[name] = converted
                object.__setattr__(self, name, converted)
            for name, value in list(self._buffers.items()):
                converted = value.astype(dtype)
                self._buffers[name] = converted
                object.__setattr__(self, name, converted)
        for module in self._modules.values():
            module.to(dtype)
        return self

    def state_dict(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for name, value in self.named_parameters():
            result[name] = {
                "shape": list(value.shape),
                "dtype": value.dtype,
                "data": value.tolist(),
            }
        for name, value in self.named_buffers():
            result[name] = {
                "shape": list(value.shape),
                "dtype": value.dtype,
                "data": value.tolist(),
            }
        return result

    def load_state_dict(
        self, state: dict[str, Any], strict: bool = True
    ) -> dict[str, list[str]]:
        if not isinstance(state, dict):
            raise TypeError("state_dict phải là dict.")
        current = dict(self.named_parameters())
        current.update(dict(self.named_buffers()))
        missing = [name for name in current if name not in state]
        unexpected = [name for name in state if name not in current]
        for name, payload in state.items():
            if name not in current:
                continue
            if not isinstance(payload, dict) or "data" not in payload:
                raise ValueError(f"state_dict['{name}'] thiếu trường 'data'.")
            target = current[name]
            shape = tuple(int(v) for v in payload.get("shape", target.shape))
            if shape != target.shape:
                raise ShapeError(
                    f"state_dict['{name}'] có shape {shape} khác {target.shape}."
                )
            dtype = str(payload.get("dtype", target.dtype))
            if dtype != target.dtype:
                raise TypeError(
                    f"state_dict['{name}'] có dtype {dtype} khác {target.dtype}."
                )
            incoming = tensor(payload["data"], shape=shape, dtype=dtype)
            with no_grad():
                target.copy_(incoming)
        if strict and (missing or unexpected):
            details = []
            if missing:
                details.append(f"thiếu: {', '.join(missing)}")
            if unexpected:
                details.append(f"thừa: {', '.join(unexpected)}")
            raise KeyError("load_state_dict không khớp (" + "; ".join(details) + ").")
        return {"missing_keys": missing, "unexpected_keys": unexpected}

    def extra_repr(self) -> str:
        return ""

    def __repr__(self) -> str:
        extra = self.extra_repr()
        lines = [f"{type(self).__name__}({extra})" if extra else f"{type(self).__name__}()"]
        for name, module in self._modules.items():
            child = repr(module).splitlines()
            lines.append(f"  ({name}): {child[0]}")
            lines.extend("  " + line for line in child[1:])
        return "\n".join(lines)


class Sequential(Module):
    """Ghép các module theo thứ tự."""

    def __init__(self, *modules: Module | OrderedDict[str, Module]) -> None:
        super().__init__()
        if len(modules) == 1 and isinstance(modules[0], OrderedDict):
            for name, module in modules[0].items():
                self.add_module(name, module)
        else:
            for index, module in enumerate(modules):
                self.add_module(str(index), module)

    def add_module(self, name: str, module: Module | None) -> None:
        if module is None:
            return
        if not isinstance(module, Module):
            raise TypeError("Sequential chỉ nhận Module.")
        self._modules[name] = module
        object.__setattr__(self, name, module)

    def __getitem__(self, index: int | slice | str) -> Any:
        if isinstance(index, str):
            return self._modules[index]
        items = list(self._modules.values())
        return items[index]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def forward(self, value: Any) -> Any:
        for module in self._modules.values():
            value = module(value)
        return value

    def append(self, module: Module) -> "Sequential":
        self.add_module(str(len(self._modules)), module)
        return self


class ModuleList(Module):
    """Danh sách module có đăng ký tham số."""

    def __init__(self, modules: Iterable[Module] | None = None) -> None:
        super().__init__()
        for module in modules or ():
            self.append(module)

    def append(self, module: Module) -> "ModuleList":
        if not isinstance(module, Module):
            raise TypeError("ModuleList chỉ nhận Module.")
        index = str(len(self._modules))
        self._modules[index] = module
        object.__setattr__(self, index, module)
        return self

    def __getitem__(self, index: int) -> Module:
        return list(self._modules.values())[index]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("ModuleList không có forward; hãy lặp qua các module.")


# ─────────────────────────────────────────────────────────────────────────────
# Lớp cơ bản
# ─────────────────────────────────────────────────────────────────────────────


class Linear(Module):
    """Lớp liên kết đầy đủ ``y = x @ W^T + b``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features và out_features phải dương.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = Tensor(
            [0.0] * (self.out_features * self.in_features),
            shape=(self.out_features, self.in_features),
            requires_grad=True,
        )
        self.bias = (
            Tensor([0.0] * self.out_features, shape=(self.out_features,), requires_grad=True)
            if bias
            else None
        )
        self.reset_parameters(generator)

    def reset_parameters(self, generator: Generator | None = None) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        uniform_(self.weight, -bound, bound, generator)
        if self.bias is not None:
            uniform_(self.bias, -bound, bound, generator)

    def forward(self, value: Tensor) -> Tensor:
        if value.shape[-1] != self.in_features:
            raise ShapeError(
                f"Linear cần đầu vào có {self.in_features} đặc trưng, nhận {value.shape[-1]} "
                f"(shape {value.shape})."
            )
        result = value @ self.weight.T
        if self.bias is not None:
            result = result + self.bias
        return result

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# Bí danh quen thuộc với tài liệu/người dùng Keras: Dense chính là Linear.
Dense = Linear


class Identity(Module):
    def forward(self, value: Tensor) -> Tensor:
        return value


class Activation(Module):
    """Bọc hàm kích hoạt như một module (hữu ích cho ``Sequential``/spec)."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = str(name)
        self.function = get_activation(name)

    def forward(self, value: Tensor) -> Tensor:
        return self.function(value)

    def extra_repr(self) -> str:
        return f"name={self.name!r}"


class Flatten(Module):
    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, value: Tensor) -> Tensor:
        return value.flatten(self.start_dim, self.end_dim)

    def extra_repr(self) -> str:
        return f"start_dim={self.start_dim}, end_dim={self.end_dim}"


class Dropout(Module):
    """Dropout ngẫu nhiên với scaling nghịch đảo."""

    def __init__(self, p: float = 0.5, generator: Generator | None = None) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError("Dropout p phải trong [0, 1].")
        self.p = float(p)
        self.generator = generator

    def forward(self, value: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return value
        rng = self.generator or default_generator()
        # Inverted dropout: chia cho (1-p) để kỳ vọng đầu ra không đổi.
        # p == 1.0 là trường hợp suy biến; trả toàn 0 thay vì chia 0.
        if self.p >= 1.0:
            return value * 0.0
        scale = 1.0 / (1.0 - self.p)
        mask = [
            scale if rng.random() >= self.p else 0.0 for _ in range(value.numel)
        ]
        mask_tensor = Tensor([], shape=value.shape, dtype=value.dtype, _flat=mask)
        return value * mask_tensor

    def extra_repr(self) -> str:
        return f"p={self.p}"


class _BatchNorm(Module):
    _ndim: int = 2

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features phải dương.")
        if eps < 0:
            raise ValueError("eps không được âm.")
        if momentum is not None and not 0.0 <= momentum <= 1.0:
            raise ValueError("momentum phải trong [0, 1] hoặc None.")
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = None if momentum is None else float(momentum)
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)
        if affine:
            self.weight = Tensor([1.0] * num_features, shape=(num_features,), requires_grad=True)
            self.bias = Tensor([0.0] * num_features, shape=(num_features,), requires_grad=True)
        else:
            self.weight = None
            self.bias = None
        if track_running_stats:
            self.register_buffer("running_mean", Tensor([0.0] * num_features, shape=(num_features,)))
            self.register_buffer("running_var", Tensor([1.0] * num_features, shape=(num_features,)))
            self.register_buffer("num_batches_tracked", Tensor([0.0], shape=(1,)))

    def _reshape_for_channel(self, value: Tensor) -> tuple[int, ...]:
        return (1, self.num_features) + (1,) * (value.ndim - 2)

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim != self._ndim:
            raise ShapeError(
                f"{type(self).__name__} cần tensor {self._ndim} chiều, nhận {value.ndim}."
            )
        if value.shape[1] != self.num_features:
            raise ShapeError(
                f"{type(self).__name__} cần {self.num_features} kênh, nhận {value.shape[1]}."
            )
        if self.training:
            axes = (0,) + tuple(range(2, value.ndim))
            mean = value.mean(axis=axes, keepdims=True)
            variance = ((value - mean) ** 2).mean(axis=axes, keepdims=True)
            if self.track_running_stats:
                count = value.numel // self.num_features
                if count <= 1:
                    raise ValueError(
                        f"{type(self).__name__} cần hơn 1 giá trị mỗi kênh khi huấn luyện."
                    )
                with no_grad():
                    self.num_batches_tracked._data[0] += 1.0
                    momentum = (
                        self.momentum
                        if self.momentum is not None
                        else 1.0 / float(self.num_batches_tracked._data[0])
                    )
                    self.running_mean.mul_(1.0 - momentum).add_(
                        mean.reshape(self.num_features) * momentum
                    )
                    unbiased = count / (count - 1)
                    self.running_var.mul_(1.0 - momentum).add_(
                        variance.reshape(self.num_features) * momentum * unbiased
                    )
        else:
            if self.track_running_stats:
                mean = self.running_mean.reshape(self._reshape_for_channel(value))
                variance = self.running_var.reshape(self._reshape_for_channel(value))
            else:
                mean = value.mean(axis=(0,) + tuple(range(2, value.ndim)), keepdims=True)
                variance = ((value - mean) ** 2).mean(axis=(0,) + tuple(range(2, value.ndim)), keepdims=True)
        normalized = (value - mean) / (variance + self.eps).sqrt()
        if self.affine:
            shape = self._reshape_for_channel(value)
            normalized = normalized * self.weight.reshape(shape) + self.bias.reshape(shape)
        return normalized

    def extra_repr(self) -> str:
        return (
            f"num_features={self.num_features}, eps={self.eps}, "
            f"momentum={self.momentum}, affine={self.affine}"
        )


class BatchNorm1d(_BatchNorm):
    _ndim = 2


class BatchNorm2d(_BatchNorm):
    _ndim = 4


class Embedding(Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError("num_embeddings và embedding_dim phải dương.")
        if padding_idx is not None:
            if padding_idx < 0:
                padding_idx += num_embeddings
            if padding_idx < 0 or padding_idx >= num_embeddings:
                raise IndexError("padding_idx nằm ngoài phạm vi.")
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = padding_idx
        self.weight = Tensor(
            [0.0] * (num_embeddings * embedding_dim),
            shape=(num_embeddings, embedding_dim),
            requires_grad=True,
        )
        normal_(self.weight, 0.0, 1.0, generator)
        if padding_idx is not None:
            with no_grad():
                start = padding_idx * embedding_dim
                for index in range(start, start + embedding_dim):
                    self.weight._data[index] = 0.0

    def forward(self, indices: Tensor | Sequence[int]) -> Tensor:
        indices_tensor = (
            indices if isinstance(indices, Tensor) else tensor(indices, dtype="int64")
        )
        if indices_tensor.dtype != "int64":
            raise TypeError("Embedding cần chỉ số int64.")
        result = gather_rows(self.weight, indices_tensor)
        if self.padding_idx is not None:
            # gather_rows đã tính gradient; zero hàng padding bằng mặt nạ.
            mask = Tensor(
                [
                    0.0 if int(v) == self.padding_idx else 1.0
                    for v in indices_tensor._contiguous_data()
                ],
                shape=indices_tensor.shape,
                dtype=result.dtype,
            )
            result = result * mask.unsqueeze(-1)
        return result

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"padding_idx={self.padding_idx}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Convolution & Pooling
# ─────────────────────────────────────────────────────────────────────────────


def _pair(value: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(value, int):
        return int(value), int(value)
    items = tuple(int(v) for v in value)
    if len(items) != 2:
        raise ValueError(f"{name} phải là int hoặc cặp int.")
    return items


class Conv2d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        bias: bool = True,
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Số kênh phải dương.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding")
        self.dilation = _pair(dilation, "dilation")
        if any(v <= 0 for v in self.kernel_size + self.stride + self.dilation):
            raise ValueError("kernel/stride/dilation phải dương.")
        if any(v < 0 for v in self.padding):
            raise ValueError("padding không được âm.")
        self.weight = Tensor(
            [0.0] * (out_channels * in_channels * self.kernel_size[0] * self.kernel_size[1]),
            shape=(out_channels, in_channels, *self.kernel_size),
            requires_grad=True,
        )
        self.bias = (
            Tensor([0.0] * out_channels, shape=(out_channels,), requires_grad=True)
            if bias
            else None
        )
        self.reset_parameters(generator)

    def reset_parameters(self, generator: Generator | None = None) -> None:
        kaiming_uniform_(self.weight, a=math.sqrt(5), generator=generator)
        if self.bias is not None:
            fan_in = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
            bound = 1.0 / math.sqrt(fan_in)
            uniform_(self.bias, -bound, bound, generator)

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim != 4:
            raise ShapeError(f"Conv2d cần đầu vào (N,C,H,W), nhận shape {value.shape}.")
        n, channels, height, width = value.shape
        if channels != self.in_channels:
            raise ShapeError(
                f"Conv2d cần {self.in_channels} kênh, nhận {channels}."
            )
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation
        out_h = (height + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        out_w = (width + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        if out_h <= 0 or out_w <= 0:
            raise ShapeError("Kích thước đầu ra convolution không dương.")
        x_data = value._contiguous_data()
        w_data = self.weight._contiguous_data()
        b_data = self.bias._contiguous_data() if self.bias is not None else None
        out = [0.0] * (n * self.out_channels * out_h * out_w)
        for batch in range(n):
            for co in range(self.out_channels):
                bias_value = b_data[co] if b_data is not None else 0.0
                for oh in range(out_h):
                    for ow in range(out_w):
                        total = bias_value
                        for ci in range(self.in_channels):
                            for r in range(kh):
                                ih = oh * sh - ph + r * dh
                                if ih < 0 or ih >= height:
                                    continue
                                for c in range(kw):
                                    iw = ow * sw - pw + c * dw
                                    if iw < 0 or iw >= width:
                                        continue
                                    x_index = ((batch * self.in_channels + ci) * height + ih) * width + iw
                                    w_index = ((co * self.in_channels + ci) * kh + r) * kw + c
                                    total += x_data[x_index] * w_data[w_index]
                        out[((batch * self.out_channels + co) * out_h + oh) * out_w + ow] = total
        requires = value.requires_grad or self.weight.requires_grad or (
            self.bias is not None and self.bias.requires_grad
        )
        parents = (value, self.weight) if self.bias is None else (value, self.weight, self.bias)

        def backward(grad: Tensor) -> tuple[Tensor | None, ...]:
            g_data = grad.reshape(n, self.out_channels, out_h, out_w)._contiguous_data()
            grad_x = [0.0] * len(x_data)
            grad_w = [0.0] * len(w_data)
            grad_b = [0.0] * self.out_channels if self.bias is not None else None
            for batch in range(n):
                for co in range(self.out_channels):
                    for oh in range(out_h):
                        for ow in range(out_w):
                            g = g_data[((batch * self.out_channels + co) * out_h + oh) * out_w + ow]
                            if g == 0.0:
                                continue
                            if grad_b is not None:
                                grad_b[co] += g
                            for ci in range(self.in_channels):
                                for r in range(kh):
                                    ih = oh * sh - ph + r * dh
                                    if ih < 0 or ih >= height:
                                        continue
                                    for c in range(kw):
                                        iw = ow * sw - pw + c * dw
                                        if iw < 0 or iw >= width:
                                            continue
                                        x_index = ((batch * self.in_channels + ci) * height + ih) * width + iw
                                        w_index = ((co * self.in_channels + ci) * kh + r) * kw + c
                                        grad_x[x_index] += g * w_data[w_index]
                                        grad_w[w_index] += g * x_data[x_index]
            outputs: list[Tensor | None] = [
                Tensor([], shape=value.shape, dtype=value.dtype, _flat=grad_x) if value.requires_grad else None,
                Tensor([], shape=self.weight.shape, dtype=self.weight.dtype, _flat=grad_w) if self.weight.requires_grad else None,
            ]
            if self.bias is not None:
                outputs.append(
                    Tensor([], shape=self.bias.shape, dtype=self.bias.dtype, _flat=grad_b)
                    if self.bias.requires_grad
                    else None
                )
            return tuple(outputs)

        return Tensor(
            [],
            shape=(n, self.out_channels, out_h, out_w),
            dtype="float32" if value.dtype == self.weight.dtype == "float32" else "float64",
            requires_grad=requires,
            _flat=out,
            _prev=parents if requires else (),
            _backward=backward if requires else None,
            _op="conv2d",
        )

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, dilation={self.dilation}, "
            f"bias={self.bias is not None}"
        )


class Conv1d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Số kênh phải dương.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)
        if min(self.kernel_size, self.stride, self.dilation) <= 0:
            raise ValueError("kernel/stride/dilation phải dương.")
        if self.padding < 0:
            raise ValueError("padding không được âm.")
        self.weight = Tensor(
            [0.0] * (out_channels * in_channels * self.kernel_size),
            shape=(out_channels, in_channels, self.kernel_size),
            requires_grad=True,
        )
        self.bias = (
            Tensor([0.0] * out_channels, shape=(out_channels,), requires_grad=True)
            if bias
            else None
        )
        self.reset_parameters(generator)

    def reset_parameters(self, generator: Generator | None = None) -> None:
        kaiming_uniform_(self.weight, a=math.sqrt(5), generator=generator)
        if self.bias is not None:
            fan_in = self.in_channels * self.kernel_size
            bound = 1.0 / math.sqrt(fan_in)
            uniform_(self.bias, -bound, bound, generator)

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim == 2:
            value = value.unsqueeze(0)
            unbatched = True
        elif value.ndim == 3:
            unbatched = False
        else:
            raise ShapeError(f"Conv1d cần (N,C,L) hoặc (C,L), nhận {value.shape}.")
        n, channels, length = value.shape
        if channels != self.in_channels:
            raise ShapeError(f"Conv1d cần {self.in_channels} kênh, nhận {channels}.")
        k, s, p, d = self.kernel_size, self.stride, self.padding, self.dilation
        out_length = (length + 2 * p - d * (k - 1) - 1) // s + 1
        if out_length <= 0:
            raise ShapeError("Kích thước đầu ra convolution không dương.")
        x_data = value._contiguous_data()
        w_data = self.weight._contiguous_data()
        out = [0.0] * (n * self.out_channels * out_length)
        for batch in range(n):
            for co in range(self.out_channels):
                bias_value = self.bias._data[self.bias._offset + co] if self.bias is not None else 0.0
                for position in range(out_length):
                    total = bias_value
                    for ci in range(self.in_channels):
                        for r in range(k):
                            source = position * s - p + r * d
                            if 0 <= source < length:
                                x_index = (batch * self.in_channels + ci) * length + source
                                w_index = (co * self.in_channels + ci) * k + r
                                total += x_data[x_index] * w_data[w_index]
                    out[(batch * self.out_channels + co) * out_length + position] = total
        requires = value.requires_grad or self.weight.requires_grad or (
            self.bias is not None and self.bias.requires_grad
        )
        parents = (value, self.weight) if self.bias is None else (value, self.weight, self.bias)

        def backward(grad: Tensor) -> tuple[Tensor | None, ...]:
            g_data = grad.reshape(n, self.out_channels, out_length)._contiguous_data()
            grad_x = [0.0] * len(x_data)
            grad_w = [0.0] * len(w_data)
            grad_b = [0.0] * self.out_channels if self.bias is not None else None
            for batch in range(n):
                for co in range(self.out_channels):
                    for position in range(out_length):
                        g = g_data[(batch * self.out_channels + co) * out_length + position]
                        if g == 0.0:
                            continue
                        if grad_b is not None:
                            grad_b[co] += g
                        for ci in range(self.in_channels):
                            for r in range(k):
                                source = position * s - p + r * d
                                if not (0 <= source < length):
                                    continue
                                x_index = (batch * self.in_channels + ci) * length + source
                                w_index = (co * self.in_channels + ci) * k + r
                                grad_x[x_index] += g * w_data[w_index]
                                grad_w[w_index] += g * x_data[x_index]
            outputs: list[Tensor | None] = [
                Tensor([], shape=value.shape, dtype=value.dtype, _flat=grad_x) if value.requires_grad else None,
                Tensor([], shape=self.weight.shape, dtype=self.weight.dtype, _flat=grad_w) if self.weight.requires_grad else None,
            ]
            if self.bias is not None:
                outputs.append(
                    Tensor([], shape=self.bias.shape, dtype=self.bias.dtype, _flat=grad_b)
                    if self.bias.requires_grad
                    else None
                )
            return tuple(outputs)

        result = Tensor(
            [],
            shape=(n, self.out_channels, out_length),
            dtype="float32" if value.dtype == self.weight.dtype == "float32" else "float64",
            requires_grad=requires,
            _flat=out,
            _prev=parents if requires else (),
            _backward=backward if requires else None,
            _op="conv1d",
        )
        return result.squeeze(0) if unbatched else result

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, dilation={self.dilation}, "
            f"bias={self.bias is not None}"
        )


class MaxPool2d(Module):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride if stride is not None else kernel_size, "stride")
        self.padding = _pair(padding, "padding")
        if any(v <= 0 for v in self.kernel_size + self.stride):
            raise ValueError("kernel/stride phải dương.")
        if any(v < 0 for v in self.padding):
            raise ValueError("padding không được âm.")

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim != 4:
            raise ShapeError(f"MaxPool2d cần (N,C,H,W), nhận {value.shape}.")
        n, c, height, width = value.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        if 2 * ph >= height + 2 * ph or 2 * pw >= width + 2 * pw:
            raise ShapeError("padding quá lớn cho MaxPool2d.")
        out_h = (height + 2 * ph - kh) // sh + 1
        out_w = (width + 2 * pw - kw) // sw + 1
        if out_h <= 0 or out_w <= 0:
            raise ShapeError("Kích thước đầu ra MaxPool2d không dương.")
        x_data = value._contiguous_data()
        out: list[float] = []
        indices: list[int] = []
        for batch in range(n):
            for channel in range(c):
                for oh in range(out_h):
                    for ow in range(out_w):
                        best = -math.inf
                        best_index = -1
                        for r in range(kh):
                            ih = oh * sh - ph + r
                            if ih < 0 or ih >= height:
                                continue
                            for col in range(kw):
                                iw = ow * sw - pw + col
                                if iw < 0 or iw >= width:
                                    continue
                                index = ((batch * c + channel) * height + ih) * width + iw
                                item = x_data[index]
                                if item > best:
                                    best = item
                                    best_index = index
                        out.append(best if best_index >= 0 else 0.0)
                        indices.append(best_index)
        requires = value.requires_grad

        def backward(grad: Tensor) -> tuple[Tensor]:
            grad_x = [0.0] * len(x_data)
            grad_data = grad.reshape(n, c, out_h, out_w)._contiguous_data()
            for position, index in enumerate(indices):
                if index >= 0:
                    grad_x[index] += grad_data[position]
            return (Tensor([], shape=value.shape, dtype=value.dtype, _flat=grad_x),)

        return Tensor(
            [],
            shape=(n, c, out_h, out_w),
            dtype=value.dtype if value.dtype in ("float32", "float64") else "float64",
            requires_grad=requires,
            _flat=out,
            _prev=(value,) if requires else (),
            _backward=backward if requires else None,
            _op="maxpool2d",
        )

    def extra_repr(self) -> str:
        return (
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"
        )


class AvgPool2d(Module):
    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        count_include_pad: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride if stride is not None else kernel_size, "stride")
        self.padding = _pair(padding, "padding")
        self.count_include_pad = bool(count_include_pad)
        if any(v <= 0 for v in self.kernel_size + self.stride):
            raise ValueError("kernel/stride phải dương.")
        if any(v < 0 for v in self.padding):
            raise ValueError("padding không được âm.")

    def forward(self, value: Tensor) -> Tensor:
        if value.ndim != 4:
            raise ShapeError(f"AvgPool2d cần (N,C,H,W), nhận {value.shape}.")
        n, c, height, width = value.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        out_h = (height + 2 * ph - kh) // sh + 1
        out_w = (width + 2 * pw - kw) // sw + 1
        if out_h <= 0 or out_w <= 0:
            raise ShapeError("Kích thước đầu ra pooling không dương.")
        x_data = value._contiguous_data()
        out: list[float] = []
        counts: list[int] = []
        for batch in range(n):
            for channel in range(c):
                for oh in range(out_h):
                    for ow in range(out_w):
                        total = 0.0
                        count = 0
                        for r in range(kh):
                            ih = oh * sh - ph + r
                            if ih < 0 or ih >= height:
                                continue
                            for col in range(kw):
                                iw = ow * sw - pw + col
                                if iw < 0 or iw >= width:
                                    continue
                                index = ((batch * c + channel) * height + ih) * width + iw
                                total += x_data[index]
                                count += 1
                        divisor = kh * kw if self.count_include_pad else max(count, 1)
                        out.append(total / divisor)
                        counts.append(count)
        requires = value.requires_grad

        def backward(grad: Tensor) -> tuple[Tensor]:
            grad_x = [0.0] * len(x_data)
            grad_data = grad.reshape(n, c, out_h, out_w)._contiguous_data()
            for position in range(len(out)):
                count = counts[position]
                divisor = kh * kw if self.count_include_pad else max(count, 1)
                contribution = grad_data[position] / divisor
                if contribution == 0.0:
                    continue
                batch = position // (c * out_h * out_w)
                remainder = position % (c * out_h * out_w)
                channel = remainder // (out_h * out_w)
                cell = remainder % (out_h * out_w)
                oh, ow = divmod(cell, out_w)
                for r in range(kh):
                    ih = oh * sh - ph + r
                    if ih < 0 or ih >= height:
                        continue
                    for col in range(kw):
                        iw = ow * sw - pw + col
                        if iw < 0 or iw >= width:
                            continue
                        index = ((batch * c + channel) * height + ih) * width + iw
                        grad_x[index] += contribution
            return (Tensor([], shape=value.shape, dtype=value.dtype, _flat=grad_x),)

        return Tensor(
            [],
            shape=(n, c, out_h, out_w),
            dtype=value.dtype if value.dtype in ("float32", "float64") else "float64",
            requires_grad=requires,
            _flat=out,
            _prev=(value,) if requires else (),
            _backward=backward if requires else None,
            _op="avgpool2d",
        )

    def extra_repr(self) -> str:
        return (
            f"kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, count_include_pad={self.count_include_pad}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# RNN / LSTM / GRU
# ─────────────────────────────────────────────────────────────────────────────


class RNNCell(Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        nonlinearity: str = "tanh",
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("input_size và hidden_size phải dương.")
        if nonlinearity not in ("tanh", "relu"):
            raise ValueError("RNNCell chỉ hỗ trợ tanh hoặc relu.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.nonlinearity = nonlinearity
        self.weight_ih = Tensor(
            [0.0] * (hidden_size * input_size), shape=(hidden_size, input_size), requires_grad=True
        )
        self.weight_hh = Tensor(
            [0.0] * (hidden_size * hidden_size), shape=(hidden_size, hidden_size), requires_grad=True
        )
        self.bias_ih = Tensor([0.0] * hidden_size, shape=(hidden_size,), requires_grad=True) if bias else None
        self.bias_hh = Tensor([0.0] * hidden_size, shape=(hidden_size,), requires_grad=True) if bias else None
        bound = 1.0 / math.sqrt(hidden_size)
        uniform_(self.weight_ih, -bound, bound, generator)
        uniform_(self.weight_hh, -bound, bound, generator)
        if self.bias_ih is not None:
            uniform_(self.bias_ih, -bound, bound, generator)
            uniform_(self.bias_hh, -bound, bound, generator)

    def forward(self, value: Tensor, hidden: Tensor | None = None) -> Tensor:
        if value.ndim != 2 or value.shape[-1] != self.input_size:
            raise ShapeError(
                f"RNNCell cần (batch, {self.input_size}), nhận {value.shape}."
            )
        if hidden is None:
            hidden = zeros((value.shape[0], self.hidden_size), dtype=value.dtype)
        elif hidden.shape != (value.shape[0], self.hidden_size):
            raise ShapeError(
                f"Hidden phải có shape {(value.shape[0], self.hidden_size)}, nhận {hidden.shape}."
            )
        combined = value @ self.weight_ih.T + hidden @ self.weight_hh.T
        if self.bias_ih is not None:
            combined = combined + self.bias_ih
        if self.bias_hh is not None:
            combined = combined + self.bias_hh
        return combined.tanh() if self.nonlinearity == "tanh" else combined.relu()


class LSTMCell(Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("input_size và hidden_size phải dương.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.weight_ih = Tensor(
            [0.0] * (4 * hidden_size * input_size),
            shape=(4 * hidden_size, input_size),
            requires_grad=True,
        )
        self.weight_hh = Tensor(
            [0.0] * (4 * hidden_size * hidden_size),
            shape=(4 * hidden_size, hidden_size),
            requires_grad=True,
        )
        self.bias_ih = Tensor([0.0] * (4 * hidden_size), shape=(4 * hidden_size,), requires_grad=True) if bias else None
        self.bias_hh = Tensor([0.0] * (4 * hidden_size), shape=(4 * hidden_size,), requires_grad=True) if bias else None
        bound = 1.0 / math.sqrt(hidden_size)
        for weight in (self.weight_ih, self.weight_hh):
            uniform_(weight, -bound, bound, generator)
        if self.bias_ih is not None:
            uniform_(self.bias_ih, -bound, bound, generator)
            uniform_(self.bias_hh, -bound, bound, generator)

    def forward(
        self, value: Tensor, state: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        if value.ndim != 2 or value.shape[-1] != self.input_size:
            raise ShapeError(f"LSTMCell cần (batch, {self.input_size}), nhận {value.shape}.")
        batch = value.shape[0]
        if state is None:
            hidden = zeros((batch, self.hidden_size), dtype=value.dtype)
            cell = zeros((batch, self.hidden_size), dtype=value.dtype)
        else:
            hidden, cell = state
            if hidden.shape != (batch, self.hidden_size) or cell.shape != (batch, self.hidden_size):
                raise ShapeError("Hidden/cell của LSTMCell sai shape.")
        gates = value @ self.weight_ih.T + hidden @ self.weight_hh.T
        if self.bias_ih is not None:
            gates = gates + self.bias_ih
        if self.bias_hh is not None:
            gates = gates + self.bias_hh
        h = self.hidden_size
        input_gate = gates[:, :h].sigmoid()
        forget_gate = gates[:, h : 2 * h].sigmoid()
        candidate = gates[:, 2 * h : 3 * h].tanh()
        output_gate = gates[:, 3 * h :].sigmoid()
        new_cell = forget_gate * cell + input_gate * candidate
        new_hidden = output_gate * new_cell.tanh()
        return new_hidden, new_cell


class GRUCell(Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0:
            raise ValueError("input_size và hidden_size phải dương.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.weight_ih = Tensor(
            [0.0] * (3 * hidden_size * input_size),
            shape=(3 * hidden_size, input_size),
            requires_grad=True,
        )
        self.weight_hh = Tensor(
            [0.0] * (3 * hidden_size * hidden_size),
            shape=(3 * hidden_size, hidden_size),
            requires_grad=True,
        )
        self.bias_ih = Tensor([0.0] * (3 * hidden_size), shape=(3 * hidden_size,), requires_grad=True) if bias else None
        self.bias_hh = Tensor([0.0] * (3 * hidden_size), shape=(3 * hidden_size,), requires_grad=True) if bias else None
        bound = 1.0 / math.sqrt(hidden_size)
        for weight in (self.weight_ih, self.weight_hh):
            uniform_(weight, -bound, bound, generator)
        if self.bias_ih is not None:
            uniform_(self.bias_ih, -bound, bound, generator)
            uniform_(self.bias_hh, -bound, bound, generator)

    def forward(self, value: Tensor, hidden: Tensor | None = None) -> Tensor:
        if value.ndim != 2 or value.shape[-1] != self.input_size:
            raise ShapeError(f"GRUCell cần (batch, {self.input_size}), nhận {value.shape}.")
        batch = value.shape[0]
        if hidden is None:
            hidden = zeros((batch, self.hidden_size), dtype=value.dtype)
        elif hidden.shape != (batch, self.hidden_size):
            raise ShapeError("Hidden của GRUCell sai shape.")
        h = self.hidden_size
        gi = value @ self.weight_ih.T
        gh = hidden @ self.weight_hh.T
        if self.bias_ih is not None:
            gi = gi + self.bias_ih
        if self.bias_hh is not None:
            gh = gh + self.bias_hh
        reset = (gi[:, :h] + gh[:, :h]).sigmoid()
        update = (gi[:, h : 2 * h] + gh[:, h : 2 * h]).sigmoid()
        candidate = (gi[:, 2 * h :] + reset * gh[:, 2 * h :]).tanh()
        return (1.0 - update) * hidden + update * candidate


class _Recurrent(Module):
    cell_class: type[Module]
    returns_cell: bool = False

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = True,
        dropout: float = 0.0,
        generator: Generator | None = None,
        **cell_kwargs: Any,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers phải dương.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout phải trong [0, 1].")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.bias = bool(bias)
        self.batch_first = bool(batch_first)
        self.dropout = float(dropout)
        self.nonlinearity = str(cell_kwargs.get("nonlinearity", "tanh"))
        cells = []
        for layer in range(num_layers):
            cell_input = input_size if layer == 0 else hidden_size
            cells.append(
                self.cell_class(
                    cell_input,
                    hidden_size,
                    bias=bias,
                    generator=generator,
                    **cell_kwargs,
                )
            )
        self.cells = ModuleList(cells)

    def forward(self, value: Tensor, state: Any = None) -> Any:
        if value.ndim == 2:
            value = value.unsqueeze(0)
            unbatched = True
            batch_first = True
        elif value.ndim == 3:
            unbatched = False
            batch_first = self.batch_first
        else:
            raise ShapeError(f"{type(self).__name__} cần (batch, seq, input) hoặc (seq, batch, input).")
        if batch_first:
            sequence = value.permute(1, 0, 2)
        else:
            sequence = value
        seq_len, batch, _ = sequence.shape
        if sequence.shape[-1] != self.input_size:
            raise ShapeError(
                f"{type(self).__name__} cần input_size={self.input_size}, nhận {sequence.shape[-1]}."
            )
        hidden_states = self._init_state(state, batch, sequence.dtype)
        current_input = sequence
        final_hidden = []
        final_cell = []
        for layer, cell in enumerate(self.cells):
            step_outputs = []
            hidden = hidden_states["hidden"][layer]
            cell_state = hidden_states["cell"][layer] if self.returns_cell else None
            for step in range(seq_len):
                if self.returns_cell:
                    hidden, cell_state = cell(current_input[step], (hidden, cell_state))
                else:
                    hidden = cell(current_input[step], hidden)
                step_outputs.append(hidden)
            layer_output = stack(step_outputs, axis=0)
            if self.dropout and layer < self.num_layers - 1 and self.training:
                if self.dropout >= 1.0:
                    layer_output = layer_output * 0.0
                else:
                    keep = 1.0 - self.dropout
                    rng = default_generator()
                    mask = Tensor(
                        [1.0 if rng.random() >= self.dropout else 0.0 for _ in range(layer_output.numel)],
                        shape=layer_output.shape,
                        dtype=layer_output.dtype,
                    )
                    layer_output = layer_output * mask / keep
            current_input = layer_output
            final_hidden.append(hidden)
            if self.returns_cell:
                final_cell.append(cell_state)
        output = current_input
        h_n = stack(final_hidden, axis=0)
        if unbatched:
            output = output.squeeze(1)
            h_n = h_n.squeeze(1)
        elif self.batch_first:
            # batch_first=True: chuỗi nội bộ là (seq, batch, hidden),
            # trả về đúng (batch, seq, hidden) như hợp đồng của lớp.
            output = output.permute(1, 0, 2)
        if self.returns_cell:
            c_n = stack(final_cell, axis=0)
            if unbatched:
                c_n = c_n.squeeze(1)
            return output, (h_n, c_n)
        return output, h_n

    def _init_state(self, state: Any, batch: int, dtype: str) -> dict[str, list[Tensor]]:
        if state is None:
            hidden = [
                zeros((batch, self.hidden_size), dtype=dtype)
                for _ in range(self.num_layers)
            ]
            cell = [
                zeros((batch, self.hidden_size), dtype=dtype)
                for _ in range(self.num_layers)
            ] if self.returns_cell else []
            return {"hidden": hidden, "cell": cell}
        if self.returns_cell:
            hidden, cell = state
            if hidden.ndim != 3 or hidden.shape[0] != self.num_layers or hidden.shape[1:] != (batch, self.hidden_size):
                raise ShapeError("h_n của LSTM sai shape.")
            if cell.shape != hidden.shape:
                raise ShapeError("c_n của LSTM sai shape.")
            return {"hidden": [hidden[i] for i in range(self.num_layers)], "cell": [cell[i] for i in range(self.num_layers)]}
        if state.ndim != 3 or state.shape[0] != self.num_layers or state.shape[1:] != (batch, self.hidden_size):
            raise ShapeError("h_n của RNN/GRU sai shape.")
        return {"hidden": [state[i] for i in range(self.num_layers)], "cell": []}


class RNN(_Recurrent):
    cell_class = RNNCell
    returns_cell = False


class LSTM(_Recurrent):
    cell_class = LSTMCell
    returns_cell = True


class GRU(_Recurrent):
    cell_class = GRUCell
    returns_cell = False


# ─────────────────────────────────────────────────────────────────────────────
# Attention
# ─────────────────────────────────────────────────────────────────────────────


def _apply_attention_mask(scores: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return scores
    if mask.dtype == "bool":
        if mask.ndim < scores.ndim:
            mask = mask.reshape((1,) * (scores.ndim - mask.ndim) + mask.shape)
        expanded = mask.broadcast_to(scores.shape) if mask.shape != scores.shape else mask
        # mask True = được phép chú ý, False = bị chặn
        return where(expanded, scores, full(scores.shape, -1e9, dtype=scores.dtype))
    if mask.ndim < scores.ndim:
        mask = mask.reshape((1,) * (scores.ndim - mask.ndim) + mask.shape)
    if mask.shape != scores.shape:
        mask = mask.broadcast_to(scores.shape)
    return scores + mask


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
    dropout: float = 0.0,
    is_causal: bool = False,
    training: bool = True,
    generator: Generator | None = None,
) -> Tensor:
    if query.ndim < 2 or key.ndim < 2 or value.ndim < 2:
        raise ShapeError("Attention cần tensor ít nhất 2 chiều.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout phải trong [0, 1).")
    if query.shape[-1] != key.shape[-1]:
        raise ShapeError("query và key phải cùng chiều đặc trưng.")
    if key.shape[-2] != value.shape[-2]:
        raise ShapeError("key và value phải cùng độ dài chuỗi.")
    scale = 1.0 / math.sqrt(query.shape[-1])
    scores = (query @ key.transpose(-2, -1)) * scale
    if is_causal:
        length_q, length_k = scores.shape[-2], scores.shape[-1]
        causal = Tensor(
            [
                1.0 if column <= row else 0.0
                for row in range(length_q)
                for column in range(length_k)
            ],
            shape=(length_q, length_k),
            dtype="bool",
        )
        scores = _apply_attention_mask(scores, causal)
    if mask is not None:
        scores = _apply_attention_mask(scores, mask)
    weights = softmax(scores, axis=-1)
    if dropout and training:
        rng = generator or default_generator()
        keep = 1.0 - dropout
        mask_values = [1.0 if rng.random() >= dropout else 0.0 for _ in range(weights.numel)]
        weights = weights * Tensor(
            mask_values, shape=weights.shape, dtype=weights.dtype
        ) / keep
    return weights @ value


class ScaledDotProductAttention(Module):
    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout phải trong [0, 1).")
        self.dropout = float(dropout)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        return scaled_dot_product_attention(
            query, key, value, mask=mask, dropout=self.dropout,
            is_causal=is_causal, training=self.training,
        )


class MultiheadAttention(Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = False,
        generator: Generator | None = None,
    ) -> None:
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError("embed_dim và num_heads phải dương.")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim phải chia hết cho num_heads.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout phải trong [0, 1).")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.dropout = float(dropout)
        self.bias = bool(bias)
        self.batch_first = bool(batch_first)
        self.q_proj = Linear(embed_dim, embed_dim, bias=bias, generator=generator)
        self.k_proj = Linear(embed_dim, embed_dim, bias=bias, generator=generator)
        self.v_proj = Linear(embed_dim, embed_dim, bias=bias, generator=generator)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias, generator=generator)

    def _split_heads(self, value: Tensor, batch: int) -> Tensor:
        length = value.shape[1]
        return value.reshape(batch, length, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor | None = None,
        need_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        unbatched = query.ndim == 2
        if unbatched:
            # Đưa input (L,E) về dạng batch-first nội bộ (1,L,E), không phụ
            # thuộc batch_first; đây là quy ước của PyTorch cho input không batch.
            query, key, value = query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
            effective_batch_first = True
        else:
            effective_batch_first = self.batch_first
        if query.ndim != 3:
            raise ShapeError("MultiheadAttention cần tensor 2D hoặc 3D.")
        if not effective_batch_first:
            query, key, value = query.permute(1, 0, 2), key.permute(1, 0, 2), value.permute(1, 0, 2)
        if not (query.shape[0] == key.shape[0] == value.shape[0]):
            raise ShapeError("MultiheadAttention cần batch của query/key/value bằng nhau.")
        if key.shape[1] != value.shape[1]:
            raise ShapeError("MultiheadAttention cần key và value cùng độ dài chuỗi.")
        batch = query.shape[0]
        q = self._split_heads(self.q_proj(query), query.shape[0])
        k = self._split_heads(self.k_proj(key), key.shape[0])
        v = self._split_heads(self.v_proj(value), value.shape[0])
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale
        if is_causal:
            length_q, length_k = scores.shape[-2], scores.shape[-1]
            causal = Tensor(
                [1.0 if column <= row else 0.0 for row in range(length_q) for column in range(length_k)],
                shape=(length_q, length_k),
                dtype="bool",
            )
            scores = _apply_attention_mask(scores, causal)
        if mask is not None:
            if mask.dtype == "bool" and mask.ndim == 2:
                mask = mask.reshape(1, 1, *mask.shape)
            scores = _apply_attention_mask(scores, mask)
        weights = softmax(scores, axis=-1)
        if self.dropout and self.training:
            rng = default_generator()
            keep = 1.0 - self.dropout
            drop_mask = [1.0 if rng.random() >= self.dropout else 0.0 for _ in range(weights.numel)]
            weights = weights * Tensor(
                drop_mask, shape=weights.shape, dtype=weights.dtype
            ) / keep
        attended = weights @ v
        attended = attended.permute(0, 2, 1, 3).reshape(batch, query.shape[1], self.embed_dim)
        attended = self.out_proj(attended)
        if not effective_batch_first:
            attended = attended.permute(1, 0, 2)
        if need_weights and weights.ndim == 4:
            weights = weights.mean(axis=1)
        if unbatched:
            attended = attended.squeeze(0)
            if need_weights and weights.ndim == 3:
                weights = weights.squeeze(0)
        if not need_weights:
            return attended, None
        return attended, weights

    def extra_repr(self) -> str:
        return (
            f"embed_dim={self.embed_dim}, num_heads={self.num_heads}, "
            f"dropout={self.dropout}, batch_first={self.batch_first}"
        )
