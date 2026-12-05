"""Lưu/nạp checkpoint an toàn, có phiên bản và kiểm tra toàn vẹn.

Định dạng là JSON thuần, không dùng ``pickle``/``eval`` — nạp một tệp không
đáng tin cậy không thể thực thi mã tùy ý. Ghi tệp theo kiểu atomic
(temp + ``os.replace``) để không làm hỏng checkpoint cũ khi lỗi giữa chừng.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any, Mapping

from .nn import (
    GRU,
    LSTM,
    RNN,
    Activation,
    AvgPool2d,
    BatchNorm1d,
    BatchNorm2d,
    Conv1d,
    Conv2d,
    Dropout,
    Embedding,
    Flatten,
    Identity,
    Linear,
    MaxPool2d,
    Module,
    MultiheadAttention,
    ScaledDotProductAttention,
    Sequential,
)

__all__ = [
    "CheckpointError",
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "save_checkpoint",
    "load_checkpoint",
    "save_model",
    "load_model",
    "model_spec",
    "build_model",
    "checkpoint_info",
    "migrate_legacy_model",
]

CHECKPOINT_FORMAT = "kyn-ml-checkpoint"
CHECKPOINT_VERSION = 2
LEGACY_FORMAT = "Kyn-NeuralNet-1.0"
_MAX_FILE_BYTES = 256 * 1024 * 1024


class CheckpointError(ValueError):
    """Checkpoint hỏng, sai định dạng hoặc không qua kiểm tra toàn vẹn."""


def _canonical(payload: Any) -> str:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _digest(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _atomic_write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:  # noqa: E002  (cleanup file tam roi raise lai)
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def save_checkpoint(
    path: str | pathlib.Path,
    model: Any | None = None,
    *,
    optimizer: Any | None = None,
    metadata: Mapping[str, Any] | None = None,
    include_spec: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> pathlib.Path:
    """Ghi checkpoint nguyên tử; trả về đường dẫn đã ghi."""
    target = pathlib.Path(path)
    payload: dict[str, Any] = {
        "model": None,
        "optimizer": None,
        "metadata": dict(metadata or {}),
    }
    if model is not None:
        if not hasattr(model, "state_dict"):
            raise TypeError("model phải có state_dict().")
        payload["model"] = {
            "kind": type(model).__name__,
            "spec": model_spec(model) if include_spec else None,
            "state": model.state_dict(),
        }
    if optimizer is not None:
        if not hasattr(optimizer, "state_dict"):
            raise TypeError("optimizer phải có state_dict().")
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload["extra"] = dict(extra)
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "payload": payload,
        "integrity": {"algorithm": "sha256", "digest": _digest(payload)},
    }
    _atomic_write(
        target,
        json.dumps(checkpoint, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return target


def _read_json(path: pathlib.Path) -> Any:
    try:
        size = path.stat().st_size
    except OSError as error:
        raise CheckpointError(f"Không đọc được checkpoint: {error}") from error
    if size > _MAX_FILE_BYTES:
        raise CheckpointError(
            f"Checkpoint quá lớn ({size} bytes > {_MAX_FILE_BYTES} bytes)."
        )
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise CheckpointError("Checkpoint không phải UTF-8 hợp lệ.") from error
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise CheckpointError(f"JSON checkpoint hỏng: {error}") from error


def load_checkpoint(
    path: str | pathlib.Path,
    *,
    model: Any | None = None,
    optimizer: Any | None = None,
    strict: bool = True,
    allow_legacy: bool = True,
) -> dict[str, Any]:
    """Đọc checkpoint, kiểm tra toàn vẹn và tùy chọn nạp vào model/optimizer."""
    target = pathlib.Path(path)
    data = _read_json(target)
    if not isinstance(data, dict):
        raise CheckpointError("Checkpoint phải là một đối tượng JSON.")
    if data.get("format") == LEGACY_FORMAT or data.get("dinh_dang") == LEGACY_FORMAT:
        if not allow_legacy:
            raise CheckpointError("Checkpoint định dạng cũ bị từ chối.")
        return {"legacy": True, "data": data, "metadata": {}}
    if data.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"Định dạng checkpoint không được hỗ trợ: {data.get('format')!r}."
        )
    try:
        version = int(data.get("format_version", 0))
    except (TypeError, ValueError) as error:
        raise CheckpointError("format_version của checkpoint không hợp lệ.") from error
    if version < 1 or version > CHECKPOINT_VERSION:
        raise CheckpointError(
            f"Phiên bản checkpoint {version} không được hỗ trợ "
            f"(tối đa {CHECKPOINT_VERSION})."
        )
    payload = data.get("payload")
    if not isinstance(payload, dict):
        raise CheckpointError("Checkpoint thiếu payload hợp lệ.")
    integrity = data.get("integrity")
    if not isinstance(integrity, dict) or integrity.get("algorithm") != "sha256":
        raise CheckpointError("Checkpoint thiếu thông tin toàn vẹn SHA-256.")
    expected = str(integrity.get("digest", ""))
    actual = _digest(payload)
    if expected != actual:
        raise CheckpointError(
            "Kiểm tra toàn vẹn thất bại: nội dung checkpoint đã bị thay đổi hoặc hỏng."
        )
    result: dict[str, Any] = {
        "legacy": False,
        "metadata": payload.get("metadata", {}),
        "format_version": version,
        "payload": payload,
        "model": payload.get("model"),
        "optimizer": payload.get("optimizer"),
    }
    if model is not None:
        model_payload = payload.get("model")
        if not isinstance(model_payload, dict) or "state" not in model_payload:
            raise CheckpointError("Checkpoint không chứa trạng thái model.")
        if "load_state_dict" not in dir(model):
            raise TypeError("model phải có load_state_dict().")
        try:
            model.load_state_dict(model_payload["state"], strict=strict)
        except Exception as error:
            raise CheckpointError(
                f"Không nạp được trạng thái model từ checkpoint: {error}"
            ) from error
    if optimizer is not None:
        optimizer_payload = payload.get("optimizer")
        if optimizer_payload is None:
            if strict:
                raise CheckpointError("Checkpoint không chứa trạng thái optimizer.")
        else:
            optimizer.load_state_dict(optimizer_payload)
    return result


def save_model(
    path: str | pathlib.Path,
    model: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> pathlib.Path:
    return save_checkpoint(path, model, metadata=metadata)


def load_model(
    path: str | pathlib.Path,
    model: Any | None = None,
    *,
    spec: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> Any:
    """Nạp model; nếu không truyền model, dựng từ spec trong checkpoint."""
    data = _read_json(pathlib.Path(path))
    if isinstance(data, dict) and (
        data.get("format") == CHECKPOINT_FORMAT or data.get("format") == LEGACY_FORMAT
    ):
        info = load_checkpoint(path, strict=strict)
        if info["legacy"]:
            raise CheckpointError(
                "Đây là checkpoint MLP cũ; hãy dùng MạngNơRon.nạp_mô_hình hoặc "
                "migrate_legacy_model()."
            )
        if model is None:
            model_payload = info.get("model") or {}
            chosen = spec or model_payload.get("spec")
            if not chosen:
                raise CheckpointError(
                    "Checkpoint không chứa spec kiến trúc; hãy truyền model hoặc spec."
                )
            model = build_model(chosen)
        if hasattr(model, "load_state_dict") and info.get("model"):
            try:
                model.load_state_dict(info["model"]["state"], strict=strict)
            except Exception as error:
                raise CheckpointError(
                    f"Không nạp được trạng thái model từ checkpoint: {error}"
                ) from error
        return model
    # Tệp state_dict trần (định dạng đơn giản, vẫn là JSON an toàn).
    if not isinstance(data, dict) or "state" not in data:
        raise CheckpointError("Tệp model không có cấu trúc hợp lệ.")
    if model is None:
        if not spec:
            raise CheckpointError("Cần spec để dựng model từ state_dict trần.")
        model = build_model(spec)
    try:
        model.load_state_dict(data["state"], strict=strict)
    except Exception as error:
        raise CheckpointError(
            f"Không nạp được state_dict: {error}"
        ) from error
    return model


def _layer_spec(module: Module) -> dict[str, Any] | None:
    if isinstance(module, Linear):
        return {
            "kind": "Linear",
            "in_features": module.in_features,
            "out_features": module.out_features,
            "bias": module.bias is not None,
        }
    if isinstance(module, Flatten):
        return {"kind": "Flatten", "start_dim": module.start_dim, "end_dim": module.end_dim}
    if isinstance(module, Dropout):
        return {"kind": "Dropout", "p": module.p}
    if isinstance(module, BatchNorm1d):
        return {
            "kind": "BatchNorm1d",
            "num_features": module.num_features,
            "eps": module.eps,
            "momentum": module.momentum,
            "affine": module.affine,
            "track_running_stats": module.track_running_stats,
        }
    if isinstance(module, BatchNorm2d):
        return {
            "kind": "BatchNorm2d",
            "num_features": module.num_features,
            "eps": module.eps,
            "momentum": module.momentum,
            "affine": module.affine,
            "track_running_stats": module.track_running_stats,
        }
    if isinstance(module, Embedding):
        return {
            "kind": "Embedding",
            "num_embeddings": module.num_embeddings,
            "embedding_dim": module.embedding_dim,
            "padding_idx": module.padding_idx,
        }
    if isinstance(module, Conv1d):
        return {
            "kind": "Conv1d",
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": module.kernel_size,
            "stride": module.stride,
            "padding": module.padding,
            "dilation": module.dilation,
            "bias": module.bias is not None,
        }
    if isinstance(module, Conv2d):
        return {
            "kind": "Conv2d",
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
            "dilation": list(module.dilation),
            "bias": module.bias is not None,
        }
    if isinstance(module, MaxPool2d):
        return {
            "kind": "MaxPool2d",
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
        }
    if isinstance(module, AvgPool2d):
        return {
            "kind": "AvgPool2d",
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
            "count_include_pad": module.count_include_pad,
        }
    if isinstance(module, RNN):
        return {
            "kind": "RNN",
            "input_size": module.input_size,
            "hidden_size": module.hidden_size,
            "num_layers": module.num_layers,
            "batch_first": module.batch_first,
            "dropout": module.dropout,
            "bias": module.bias,
            "nonlinearity": module.nonlinearity,
        }
    if isinstance(module, LSTM):
        return {
            "kind": "LSTM",
            "input_size": module.input_size,
            "hidden_size": module.hidden_size,
            "num_layers": module.num_layers,
            "batch_first": module.batch_first,
            "dropout": module.dropout,
            "bias": module.bias,
        }
    if isinstance(module, GRU):
        return {
            "kind": "GRU",
            "input_size": module.input_size,
            "hidden_size": module.hidden_size,
            "num_layers": module.num_layers,
            "batch_first": module.batch_first,
            "dropout": module.dropout,
            "bias": module.bias,
        }
    if isinstance(module, MultiheadAttention):
        return {
            "kind": "MultiheadAttention",
            "embed_dim": module.embed_dim,
            "num_heads": module.num_heads,
            "dropout": module.dropout,
            "bias": module.bias,
            "batch_first": module.batch_first,
        }
    if isinstance(module, ScaledDotProductAttention):
        return {"kind": "ScaledDotProductAttention", "dropout": module.dropout}
    if isinstance(module, Activation):
        return {"kind": "Activation", "name": module.name}
    if isinstance(module, Identity):
        return {"kind": "Identity"}
    return None


def model_spec(model: Any) -> dict[str, Any]:
    """Sinh spec JSON cho model; hỗ trợ Sequential và module đơn lẻ."""
    if isinstance(model, Sequential):
        modules = []
        for module in model:
            spec = _layer_spec(module)
            if spec is None:
                raise TypeError(
                    f"Không sinh được spec cho module {type(module).__name__}."
                )
            modules.append(spec)
        return {"kind": "Sequential", "modules": modules}
    spec = _layer_spec(model) if isinstance(model, Module) else None
    if spec is None:
        raise TypeError("model_spec chỉ hỗ trợ Module/Sequential đã biết.")
    return spec


_LAYERS = {
    "Linear": Linear,
    "Flatten": Flatten,
    "Dropout": Dropout,
    "BatchNorm1d": BatchNorm1d,
    "BatchNorm2d": BatchNorm2d,
    "Embedding": Embedding,
    "Conv1d": Conv1d,
    "Conv2d": Conv2d,
    "MaxPool2d": MaxPool2d,
    "AvgPool2d": AvgPool2d,
    "RNN": RNN,
    "LSTM": LSTM,
    "GRU": GRU,
    "MultiheadAttention": MultiheadAttention,
    "ScaledDotProductAttention": ScaledDotProductAttention,
    "Activation": Activation,
    "Identity": Identity,
}


def build_model(spec: Mapping[str, Any]) -> Module:
    """Dựng model từ spec JSON đã kiểm tra."""
    if not isinstance(spec, Mapping):
        raise CheckpointError("spec phải là dict.")
    kind = spec.get("kind")
    if kind == "Sequential":
        modules = spec.get("modules")
        if not isinstance(modules, list) or not modules:
            raise CheckpointError("Sequential spec cần danh sách modules không rỗng.")
        return Sequential(*[build_model(item) for item in modules])
    if kind not in _LAYERS:
        raise CheckpointError(f"Loại module không được hỗ trợ: {kind!r}.")
    options = {key: value for key, value in spec.items() if key != "kind"}
    _MAX_LAYER_DIM = 65_536
    _MAX_LAYER_PARAMS = 50_000_000
    for dim_key in (
        "in_features", "out_features", "num_embeddings", "embedding_dim",
        "in_channels", "out_channels", "input_size", "hidden_size",
        "embed_dim", "num_features",
    ):
        if dim_key in options:
            val = options[dim_key]
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0 or val > _MAX_LAYER_DIM:
                raise CheckpointError(f"Kích thước '{dim_key}' không hợp lệ hoặc vượt giới hạn an toàn: {val!r}.")
    if kind == "Linear" and int(options.get("in_features", 1)) * int(options.get("out_features", 1)) > _MAX_LAYER_PARAMS:
        raise CheckpointError("Số tham số Linear vượt giới hạn an toàn cho phép.")
    if kind == "Embedding" and int(options.get("num_embeddings", 1)) * int(options.get("embedding_dim", 1)) > _MAX_LAYER_PARAMS:
        raise CheckpointError("Số tham số Embedding vượt giới hạn an toàn cho phép.")
    for key in ("kernel_size", "stride", "padding", "dilation"):
        if isinstance(options.get(key), list) and len(options[key]) == 1:
            options[key] = options[key][0]
    try:
        return _LAYERS[kind](**options)
    except (TypeError, ValueError) as error:
        raise CheckpointError(
            f"Không dựng được {kind} từ spec: {error}"
        ) from error


def checkpoint_info(path: str | pathlib.Path) -> dict[str, Any]:
    """Đọc metadata/kiến trúc mà không nạp trọng số."""
    data = _read_json(pathlib.Path(path))
    if not isinstance(data, dict):
        raise CheckpointError("Checkpoint phải là đối tượng JSON.")
    if data.get("format") == LEGACY_FORMAT:
        return {
            "legacy": True,
            "format": LEGACY_FORMAT,
            "metadata": {"cau_truc": data.get("cau_truc")},
        }
    if data.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError("Không nhận diện được định dạng checkpoint.")
    payload = data.get("payload", {})
    return {
        "legacy": False,
        "format": CHECKPOINT_FORMAT,
        "format_version": data.get("format_version"),
        "created_at": data.get("created_at"),
        "metadata": payload.get("metadata", {}),
        "model_spec": (payload.get("model") or {}).get("spec"),
        "has_optimizer": payload.get("optimizer") is not None,
    }


def migrate_legacy_model(data: Mapping[str, Any]) -> tuple[Module, list[str]]:
    """
    Chuyển mô hình MLP ``Kyn-NeuralNet-1.0`` sang ``Sequential`` mới.

    Trả về ``(model, warnings)``. Hàm không sửa tệp gốc; người dùng tự lưu lại
    dưới định dạng checkpoint mới.
    """
    if data.get("dinh_dang") != LEGACY_FORMAT:
        raise CheckpointError("Không phải mô hình Kyn-NeuralNet-1.0.")
    structure = [int(v) for v in data.get("cau_truc", [])]
    layers = data.get("cac_lop", [])
    if len(structure) < 2 or len(layers) != len(structure) - 1:
        raise CheckpointError("Cấu trúc mô hình cũ không hợp lệ.")
    modules: list[Module] = []
    activations = data.get("kich_hoat_cac_lop") or ["sigmoid"] * (len(structure) - 1)
    if len(activations) != len(layers):
        raise CheckpointError("Số hàm kích hoạt không khớp số lớp.")
    from .tensor import Tensor

    for index, payload in enumerate(layers):
        width_in = int(payload["so_dau_vao"])
        width_out = int(payload["so_no_ron"])
        if width_in != structure[index] or width_out != structure[index + 1]:
            raise CheckpointError("Kích thước lớp cũ không khớp cấu trúc.")
        layer = Linear(width_in, width_out)
        weights = payload.get("trong_so", [])
        if len(weights) != width_in or any(len(row) != width_out for row in weights):
            raise CheckpointError("Trọng số lớp cũ không khớp cấu trúc.")
        # MLP cũ lưu W dạng (in, out); Linear mới dùng (out, in).
        transposed = [
            [float(weights[i][j]) for i in range(width_in)] for j in range(width_out)
        ]
        from .tensor import no_grad

        with no_grad():
            layer.weight.copy_(Tensor(transposed))
            layer.bias.copy_(Tensor([float(v) for v in payload.get("do_lech", [])]))
        modules.append(layer)
        name = str(activations[index])
        if name != "linear":
            modules.append(Activation(name))
    return Sequential(*modules), ["Đã chuyển trọng số từ định dạng MLP cũ."]
