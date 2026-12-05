"""Parity tests cho backend NumPy tùy chọn so với backend Python thuần."""

from __future__ import annotations

import math
import random

import pytest

np = pytest.importorskip("numpy")

from kyn.ml import matmul, set_default_backend, tensor  # noqa: E402
from kyn.ml.backend import (  # noqa: E402
    PurePythonBackend,
    available_backends,
    backend_capabilities,
    get_backend,
)


@pytest.fixture(autouse=True)
def restore_default_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KYN_ML_BACKEND", raising=False)
    set_default_backend("python")
    yield
    monkeypatch.delenv("KYN_ML_BACKEND", raising=False)
    set_default_backend("python")


def same_float(left: float, right: float, atol: float = 1e-12) -> bool:
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    if math.isinf(left) or math.isinf(right):
        return left == right
    if left == 0.0 and right == 0.0:
        return math.copysign(1.0, left) == math.copysign(1.0, right)
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=atol)


def assert_lists_match(left: list[float], right: list[float], atol: float = 1e-12) -> None:
    assert len(left) == len(right)
    for index, (a, b) in enumerate(zip(left, right)):
        assert same_float(a, b, atol=atol), (index, a, b)


def test_numpy_backend_is_registered_but_not_default() -> None:
    assert "numpy" in available_backends()
    assert get_backend().name == "python"
    capabilities = backend_capabilities()
    assert capabilities["numpy"]["accelerated"] is True
    assert capabilities["python"]["accelerated"] is False


def test_environment_can_select_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KYN_ML_BACKEND", "numpy")
    assert get_backend().name == "numpy"
    monkeypatch.setenv("KYN_ML_BACKEND", "missing")
    with pytest.raises(ValueError, match="không khả dụng"):
        get_backend()


@pytest.mark.parametrize(
    "shape", [(0, 0, 0), (0, 2, 3), (2, 0, 3), (1, 1, 1), (3, 4, 5), (16, 17, 19)]
)
def test_matmul_matches_python_backend(shape: tuple[int, int, int]) -> None:
    m, k, n = shape
    rng = random.Random(0xC0FFEE + m * 31 + k * 7 + n)
    left = [rng.uniform(-10, 10) for _ in range(m * k)]
    right = [rng.uniform(-10, 10) for _ in range(k * n)]
    python_backend = PurePythonBackend()
    numpy_backend = get_backend("numpy")
    expected = python_backend.matmul2d(left, right, m, k, n)
    actual = numpy_backend.matmul2d(left, right, m, k, n)
    assert_lists_match(expected, actual)


def test_matmul_special_values_and_validation() -> None:
    python_backend = PurePythonBackend()
    numpy_backend = get_backend("numpy")
    left = [float("inf"), float("-inf"), 0.0, -0.0]
    right = [1.0, -1.0, float("nan"), 2.0]
    assert_lists_match(
        python_backend.matmul2d(left, right, 2, 2, 2),
        numpy_backend.matmul2d(left, right, 2, 2, 2),
    )
    for backend in (python_backend, numpy_backend):
        with pytest.raises(ValueError):
            backend.matmul2d([1.0], [1.0], 1, 2, 1)


@pytest.mark.parametrize("op", ["add", "sub", "mul", "div", "pow"])
def test_elementwise_matches_python_backend(op: str) -> None:
    rng = random.Random(1234)
    left = [rng.uniform(-5, 5) for _ in range(200)]
    right = [rng.uniform(-5, 5) for _ in range(200)]
    python_backend = PurePythonBackend()
    numpy_backend = get_backend("numpy")
    assert_lists_match(
        python_backend.elementwise_binary(left, right, op),
        numpy_backend.elementwise_binary(left, right, op),
    )
    for backend in (python_backend, numpy_backend):
        with pytest.raises(ValueError):
            backend.elementwise_binary([1.0], [1.0, 2.0], op)


def test_elementwise_special_values_match_python_backend() -> None:
    python_backend = PurePythonBackend()
    numpy_backend = get_backend("numpy")
    values = [
        (0.0, 0.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (-0.0, -1.0),
        (float("inf"), 0.0),
        (float("-inf"), 0.0),
        (float("nan"), 1.0),
        (-2.0, 0.5),
        (2.0, 1024.0),
        (-2.0, 1023.0),
    ]
    for op in ("div", "pow"):
        for left, right in values:
            expected = python_backend.elementwise_binary([left], [right], op)
            actual = numpy_backend.elementwise_binary([left], [right], op)
            assert_lists_match(expected, actual)


def test_tensor_matmul_parity_and_float32_dtype() -> None:
    rng = random.Random(99)
    left = tensor(
        [[rng.uniform(-1, 1) for _ in range(20)] for _ in range(20)],
        dtype="float32",
    )
    right = tensor(
        [[rng.uniform(-1, 1) for _ in range(20)] for _ in range(20)],
        dtype="float32",
    )
    set_default_backend("python")
    expected = matmul(left, right)
    set_default_backend("numpy")
    actual = matmul(left, right)
    assert actual.dtype == "float32"
    assert_lists_match(expected.flatten().tolist(), actual.flatten().tolist(), atol=1e-5)


def test_float32_arithmetic_is_rounded_like_ieee754_binary32() -> None:
    import array
    import struct

    def rounded(value: float) -> float:
        return struct.unpack("<f", struct.pack("<f", value))[0]

    x = tensor([1.0 / 3.0], dtype="float32")
    assert isinstance(x._data, array.array)
    assert x._data.typecode == "f"
    assert x.numpy().dtype == np.float32
    for result in (x * x, x + x, x.mean(), x.reshape(1, 1) @ x.reshape(1, 1)):
        assert result.dtype == "float32"
        assert result.item() == rounded(result.item())
