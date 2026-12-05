"""
Lớp trừu tượng Backend tính toán số cho Kyn ML.

Backend chịu trách nhiệm cho các hạt nhân (kernel) nặng: nhân ma trận và
các phép phần tử. Mặc định là backend Python thuần, không phụ thuộc thư viện
ngoài. Nếu NumPy có mặt, nó có thể được chọn tường minh và chỉ dùng cho các
hạt nhân đủ lớn để bù chi phí chuyển đổi dữ liệu. Nếu có GPU (PyTorch CUDA/MPS
hoặc CuPy), người dùng có thể chọn backend ``"gpu"`` tường minh.

Nguyên tắc:
- Không tự động bật backend tăng tốc khi chưa được kiểm chứng.
- Backend không được thay đổi ngữ nghĩa số học của Tensor.
- Mọi backend phải trả về cùng một kết quả (sai khác dấu phẩy động cho phép).
"""

from __future__ import annotations

import importlib
import math
import os
from typing import Any, Sequence

__all__ = [
    "Backend",
    "PurePythonBackend",
    "NumPyBackend",
    "GPUBackend",
    "available_backends",
    "get_available_backends",
    "get_backend",
    "set_default_backend",
    "backend_from_environment",
    "is_gpu_available",
    "gpu_device_info",
]


class Backend:
    """Giao diện tối thiểu mà Tensor cần từ một backend."""

    name = "abstract"
    is_accelerated = False

    def matmul2d(
        self, a: Sequence[float], b: Sequence[float], m: int, k: int, n: int
    ) -> list[float]:
        raise NotImplementedError

    def elementwise_binary(
        self, a: Sequence[float], b: Sequence[float], op: str
    ) -> list[float]:
        raise NotImplementedError

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "accelerated": self.is_accelerated}


class PurePythonBackend(Backend):
    """Backend tham chiếu, chạy được trên mọi nền Python 3.10+."""

    name = "python"
    is_accelerated = False

    def matmul2d(
        self, a: Sequence[float], b: Sequence[float], m: int, k: int, n: int
    ) -> list[float]:
        if m < 0 or k < 0 or n < 0:
            raise ValueError("Kích thước nhân ma trận không được âm.")
        if len(a) < m * k or len(b) < k * n:
            raise ValueError("Dữ liệu đầu vào không đủ cho kích thước nhân ma trận.")
        # Không bỏ qua phần tử 0: 0 * NaN/Inf phải lan truyền NaN/Inf như IEEE754.
        out = [0.0] * (m * n)
        for i in range(m):
            a_row = i * k
            out_row = i * n
            for p in range(k):
                value = a[a_row + p]
                b_row = p * n
                for j in range(n):
                    out[out_row + j] += value * b[b_row + j]
        return out

    def elementwise_binary(
        self, a: Sequence[float], b: Sequence[float], op: str
    ) -> list[float]:
        if len(a) != len(b):
            raise ValueError("Hai chuỗi phần tử phải cùng độ dài.")
        if op == "add":
            return [x + y for x, y in zip(a, b)]
        if op == "sub":
            return [x - y for x, y in zip(a, b)]
        if op == "mul":
            return [x * y for x, y in zip(a, b)]
        if op == "div":
            return [_safe_div(x, y) for x, y in zip(a, b)]
        if op == "pow":
            return [_pow(x, y) for x, y in zip(a, b)]
        raise ValueError(f"Phép toán backend không được hỗ trợ: {op!r}")


def _safe_div(x: float, y: float) -> float:
    if y == 0.0:
        if x == 0.0:
            return math.nan
        return math.copysign(math.inf, x) * math.copysign(1.0, y)
    return x / y


def _pow(x: float, y: float) -> float:
    try:
        return float(math.pow(x, y))
    except OverflowError:
        # Dấu của tràn phụ thuộc cơ số âm và số mũ nguyên lẻ.
        negative = (
            x < 0.0
            and math.isfinite(y)
            and float(y).is_integer()
            and int(y) % 2 != 0
        )
        return -math.inf if negative else math.inf
    except ValueError:
        # 0**âm là vô cực; cơ số âm với số mũ không nguyên là NaN (không có complex).
        if x == 0.0 and y < 0.0:
            negative_zero = math.copysign(1.0, x) < 0.0
            odd_integer = (
                math.isfinite(y)
                and float(y).is_integer()
                and int(y) % 2 != 0
            )
            return -math.inf if negative_zero and odd_integer else math.inf
        return math.nan


class NumPyBackend(Backend):
    """Backend tùy chọn dùng NumPy cho các hạt nhân đủ lớn."""

    name = "numpy"
    is_accelerated = True

    def __init__(self, np_module=None) -> None:
        self._np = np_module if np_module is not None else importlib.import_module("numpy")

    def matmul2d(
        self, a: Sequence[float], b: Sequence[float], m: int, k: int, n: int
    ) -> list[float]:
        if m < 0 or k < 0 or n < 0:
            raise ValueError("Kích thước nhân ma trận không được âm.")
        if len(a) < m * k or len(b) < k * n:
            raise ValueError("Dữ liệu đầu vào không đủ cho kích thước nhân ma trận.")
        np = self._np
        left = np.asarray(a, dtype=np.float64).reshape(m, k)
        right = np.asarray(b, dtype=np.float64).reshape(k, n)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            return np.asarray(left @ right, dtype=np.float64).ravel().tolist()

    def elementwise_binary(
        self, a: Sequence[float], b: Sequence[float], op: str
    ) -> list[float]:
        if len(a) != len(b):
            raise ValueError("Hai chuỗi phần tử phải cùng độ dài.")
        np = self._np
        left = np.asarray(a, dtype=np.float64)
        right = np.asarray(b, dtype=np.float64)
        if op == "add":
            result = left + right
        elif op == "sub":
            result = left - right
        elif op == "mul":
            result = left * right
        elif op == "div":
            with np.errstate(divide="ignore", invalid="ignore"):
                result = np.divide(left, right)
        elif op == "pow":
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = np.power(left, right)
        else:
            raise ValueError(f"Phép toán backend không được hỗ trợ: {op!r}")
        return np.asarray(result, dtype=np.float64).ravel().tolist()


def gpu_device_info() -> dict[str, Any]:
    """Kiểm tra phần cứng và thư viện GPU (PyTorch CUDA/MPS hoặc CuPy)."""
    try:
        torch = importlib.import_module("torch")
    except Exception:
        torch = None

    if torch is not None:
        try:
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                try:
                    device_count = int(cuda.device_count())
                except Exception:
                    device_count = 1
                try:
                    device_name = str(cuda.get_device_name(0))
                except Exception:
                    device_name = "CUDA Device"
                return {
                    "available": True,
                    "provider": "torch-cuda",
                    "device_name": device_name,
                    "device_count": max(device_count, 1),
                }
        except Exception:
            pass

        try:
            backends = getattr(torch, "backends", None)
            mps = getattr(backends, "mps", None)
            if mps is not None and mps.is_available():
                return {
                    "available": True,
                    "provider": "torch-mps",
                    "device_name": "Apple MPS",
                    "device_count": 1,
                }
        except Exception:
            pass

    try:
        cupy = importlib.import_module("cupy")
    except Exception:
        cupy = None

    if cupy is not None:
        try:
            cuda = getattr(cupy, "cuda", None)
            if cuda is not None and cuda.is_available():
                device_count = 1
                device_name = "CuPy CUDA Device"
                try:
                    runtime = getattr(cuda, "runtime", None)
                    if runtime is not None:
                        device_count = max(int(runtime.getDeviceCount()), 1)
                        props = runtime.getDeviceProperties(0)
                        raw_name = props.get("name", device_name)
                        if isinstance(raw_name, bytes):
                            device_name = raw_name.decode("utf-8", errors="replace")
                        else:
                            device_name = str(raw_name)
                except Exception:
                    pass
                return {
                    "available": True,
                    "provider": "cupy",
                    "device_name": device_name,
                    "device_count": device_count,
                }
        except Exception:
            pass

    return {
        "available": False,
        "provider": None,
        "device_name": None,
        "device_count": 0,
    }


def is_gpu_available() -> bool:
    """Trả về True nếu có GPU và thư viện tăng tốc GPU khả dụng."""
    return bool(gpu_device_info().get("available", False))


class GPUBackend(Backend):
    """Backend tăng tốc GPU dùng PyTorch (CUDA/MPS) hoặc CuPy."""

    name = "gpu"
    is_accelerated = True

    def __init__(self) -> None:
        info = gpu_device_info()
        if not info.get("available"):
            raise RuntimeError(
                "Không tìm thấy GPU hoặc thư viện hỗ trợ GPU (PyTorch CUDA/MPS hoặc CuPy) khả dụng."
            )

        self._provider: str = str(info["provider"])
        self._device_name: str | None = info.get("device_name")
        self._device_count: int = int(info.get("device_count") or 1)
        self._torch = None
        self._torch_device = None
        self._torch_dtype = None
        self._cupy = None

        if self._provider in ("torch-cuda", "torch-mps"):
            torch = importlib.import_module("torch")
            self._torch = torch
            if self._provider == "torch-cuda":
                self._torch_device = torch.device("cuda")
                self._torch_dtype = torch.float64
            else:
                self._torch_device = torch.device("mps")
                self._torch_dtype = torch.float32
        elif self._provider == "cupy":
            self._cupy = importlib.import_module("cupy")
        else:
            raise RuntimeError(f"Nhà cung cấp GPU không được hỗ trợ: {self._provider!r}.")

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "accelerated": self.is_accelerated,
            "provider": self._provider,
            "device_name": self._device_name,
            "device_count": self._device_count,
        }

    def matmul2d(
        self, a: Sequence[float], b: Sequence[float], m: int, k: int, n: int
    ) -> list[float]:
        if m < 0 or k < 0 or n < 0:
            raise ValueError("Kích thước nhân ma trận không được âm.")
        if len(a) < m * k or len(b) < k * n:
            raise ValueError("Dữ liệu đầu vào không đủ cho kích thước nhân ma trận.")
        if m == 0 or n == 0:
            return []
        if k == 0:
            return [0.0] * (m * n)

        a_slice = list(a[: m * k])
        b_slice = list(b[: k * n])

        if self._torch is not None:
            torch = self._torch
            left = torch.tensor(
                a_slice, dtype=self._torch_dtype, device=self._torch_device
            ).reshape(m, k)
            right = torch.tensor(
                b_slice, dtype=self._torch_dtype, device=self._torch_device
            ).reshape(k, n)
            result = torch.matmul(left, right)
            return [float(x) for x in result.detach().cpu().reshape(-1).tolist()]

        cp = self._cupy
        left = cp.asarray(a_slice, dtype=cp.float64).reshape(m, k)
        right = cp.asarray(b_slice, dtype=cp.float64).reshape(k, n)
        result = left @ right
        return [float(x) for x in cp.asnumpy(result).ravel().tolist()]

    def elementwise_binary(
        self, a: Sequence[float], b: Sequence[float], op: str
    ) -> list[float]:
        if len(a) != len(b):
            raise ValueError("Hai chuỗi phần tử phải cùng độ dài.")
        if op not in ("add", "sub", "mul", "div", "pow"):
            raise ValueError(f"Phép toán backend không được hỗ trợ: {op!r}")
        if len(a) == 0:
            return []

        if self._torch is not None:
            torch = self._torch
            left = torch.tensor(
                list(a), dtype=self._torch_dtype, device=self._torch_device
            )
            right = torch.tensor(
                list(b), dtype=self._torch_dtype, device=self._torch_device
            )
            if op == "add":
                result = left + right
            elif op == "sub":
                result = left - right
            elif op == "mul":
                result = left * right
            elif op == "div":
                result = torch.div(left, right)
            else:
                result = torch.pow(left, right)
            return [float(x) for x in result.detach().cpu().reshape(-1).tolist()]

        cp = self._cupy
        left = cp.asarray(list(a), dtype=cp.float64)
        right = cp.asarray(list(b), dtype=cp.float64)
        if op == "add":
            result = left + right
        elif op == "sub":
            result = left - right
        elif op == "mul":
            result = left * right
        elif op == "div":
            result = cp.divide(left, right)
        else:
            result = cp.power(left, right)
        return [float(x) for x in cp.asnumpy(result).ravel().tolist()]


_BACKENDS: dict[str, Backend] = {
    "python": PurePythonBackend(),
}


def _register_default_backends() -> None:
    """Đăng ký NumPy và GPU nếu có, nhưng không bật mặc định."""
    if "numpy" not in _BACKENDS:
        try:
            module = importlib.import_module("numpy")
            _BACKENDS["numpy"] = NumPyBackend(module)
        except Exception:  # pragma: no cover - phụ thuộc môi trường
            pass

    if "gpu" not in _BACKENDS and is_gpu_available():
        try:
            _BACKENDS["gpu"] = GPUBackend()
        except Exception:  # pragma: no cover - phụ thuộc môi trường
            pass


_register_default_backends()

_DEFAULT_NAME = "python"


def available_backends() -> list[str]:
    """Trả về danh sách backend đã đăng ký."""
    return sorted(_BACKENDS)


def get_available_backends() -> list[str]:
    """Trả về danh sách backend khả dụng (python, numpy nếu có, gpu nếu có)."""
    backends = ["python"]
    if "numpy" in _BACKENDS:
        backends.append("numpy")
    if is_gpu_available():
        backends.append("gpu")
    return backends


def get_backend(name: str | None = None) -> Backend:
    """Lấy backend theo tên, biến môi trường hoặc backend mặc định."""
    if name is None:
        name = os.environ.get("KYN_ML_BACKEND", "").strip() or _DEFAULT_NAME
    key = str(name).strip().lower()
    if key == "gpu":
        if "gpu" in _BACKENDS:
            return _BACKENDS["gpu"]
        if is_gpu_available():
            backend = GPUBackend()
            _BACKENDS["gpu"] = backend
            return backend
        raise RuntimeError(
            "Không thể chọn backend 'gpu': không tìm thấy GPU hoặc thư viện GPU (PyTorch CUDA/MPS, CuPy) khả dụng."
        )
    if key not in _BACKENDS:
        raise ValueError(
            f"Backend '{name}' không khả dụng. Các backend hiện có: {', '.join(available_backends())}."
        )
    return _BACKENDS[key]


def set_default_backend(name: str) -> Backend:
    """Đặt backend mặc định; trả về đối tượng backend."""
    global _DEFAULT_NAME
    backend = get_backend(name)
    _DEFAULT_NAME = backend.name
    return backend


def backend_from_environment(default: str = "python") -> Backend:
    """Chọn backend từ biến môi trường ``KYN_ML_BACKEND``."""
    requested = os.environ.get("KYN_ML_BACKEND", "").strip().lower()
    if not requested:
        return get_backend(default)
    return get_backend(requested)


def register_backend(backend: Backend) -> None:
    """Đăng ký một backend plugin (dùng cho phần mở rộng)."""
    if not isinstance(backend, Backend):
        raise TypeError("Backend phải là thể hiện của lớp Backend.")
    key = str(getattr(backend, "name", "")).strip().lower()
    if not key:
        raise ValueError("Backend cần có tên không rỗng.")
    _BACKENDS[key] = backend


def backend_capabilities() -> dict[str, dict[str, object]]:
    """Mô tả các backend hiện có để chẩn đoán."""
    return {name: backend.describe() for name, backend in sorted(_BACKENDS.items())}
