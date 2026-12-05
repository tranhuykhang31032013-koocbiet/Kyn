"""Kiểm thử Tensor, broadcasting, matmul và autograd thật (sai phân hữu hạn)."""

from __future__ import annotations

import math

import pytest

from kyn.ml import (
    ShapeError,
    activations,
    arange,
    concatenate,
    gradcheck,
    losses,
    matmul,
    no_grad,
    ones,
    stack,
    tensor,
    where,
    zeros,
)


def test_shape_dtype_and_storage_metadata() -> None:
    t = tensor([[1, 2, 3], [4, 5, 6]], dtype="float32")
    assert t.shape == (2, 3)
    assert t.dtype == "float32"
    assert t.ndim == 2
    assert t.size == 6
    assert t.strides == (3, 1)
    assert t.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert t.item(0, 1) == 2.0


def test_ragged_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        tensor([[1, 2], [3]])


def test_reshape_transpose_and_views_do_not_alias_writes() -> None:
    base = arange(12).reshape(3, 4)
    transposed = base.transpose(0, 1)
    assert transposed.shape == (4, 3)
    assert transposed.tolist()[0] == [0.0, 4.0, 8.0]
    clone = transposed.clone()
    clone[0, 0] = 99
    assert base[0, 0] == 0.0
    assert transposed[0, 0] == 0.0


def test_indexing_slicing_none_and_ellipsis() -> None:
    t = arange(24).reshape(2, 3, 4)
    assert t[1, 2, 3].item() == 23
    assert t[..., 0].shape == (2, 3)
    assert t[0, None, :, :].shape == (1, 3, 4)
    assert t[:, 1:3, ::2].shape == (2, 2, 2)
    assert t[0, :, 1].tolist() == [1.0, 5.0, 9.0]


def test_broadcasting_and_shape_mismatch() -> None:
    a = tensor([[1.0], [2.0]])  # (2,1)
    b = tensor([10.0, 20.0, 30.0])  # (3,)
    c = a + b
    assert c.shape == (2, 3)
    assert c.tolist() == [[11.0, 21.0, 31.0], [12.0, 22.0, 32.0]]
    with pytest.raises(ShapeError):
        tensor([[1.0, 2.0], [3.0, 4.0]]) + tensor([1.0, 2.0, 3.0])


def test_reshape_and_flatten_validation() -> None:
    t = arange(6)
    assert t.reshape(2, 3).shape == (2, 3)
    assert t.reshape(-1, 3).shape == (2, 3)
    assert t.flatten().shape == (6,)
    with pytest.raises(ShapeError):
        t.reshape(4, 2)
    with pytest.raises(ShapeError):
        t.reshape(-1, -1)


def test_matmul_2d_batched_and_broadcast() -> None:
    a = tensor([[1.0, 2.0], [3.0, 4.0]])
    b = tensor([[5.0, 6.0], [7.0, 8.0]])
    assert matmul(a, b).tolist() == [[19.0, 22.0], [43.0, 50.0]]
    batch = arange(2 * 2 * 3).reshape(2, 2, 3)
    weight = ones(3, 2)
    out = matmul(batch, weight)
    assert out.shape == (2, 2, 2)
    assert out[0].tolist() == [[3.0, 3.0], [12.0, 12.0]]
    with pytest.raises(ShapeError):
        matmul(tensor([[1.0, 2.0]]), tensor([[1.0, 2.0]]))


def test_reductions_and_argmax() -> None:
    t = tensor([[1.0, 4.0, 2.0], [3.0, 0.0, 5.0]])
    assert t.sum().item() == 15.0
    assert t.mean().item() == 2.5
    assert t.sum(axis=0).tolist() == [4.0, 4.0, 7.0]
    assert t.max(axis=1).tolist() == [4.0, 5.0]
    assert t.argmax(axis=1).tolist() == [1, 2]
    assert t.prod(axis=0).tolist() == [3.0, 0.0, 10.0]


def test_softmax_and_log_softmax_are_numerically_stable() -> None:
    logits = tensor([1000.0, 1001.0, 999.0])
    probs = logits.softmax()
    assert abs(probs.sum().item() - 1.0) < 1e-12
    assert all(math.isfinite(v) for v in probs.tolist())
    logp = logits.log_softmax()
    assert all(math.isfinite(v) for v in logp.tolist())
    assert probs.allclose(logp.exp(), atol=1e-12)


def test_autograd_accumulates_and_detaches() -> None:
    x = tensor([2.0], requires_grad=True)
    y = (x * x) + (x * 3.0)
    y.backward()
    assert x.grad.tolist() == [7.0]
    (x * 2.0).backward()
    assert x.grad.tolist() == [9.0]  # cộng dồn, không ghi đè
    x.zero_grad()
    assert x.grad is None
    with no_grad():
        z = x * 4.0
        assert z.requires_grad is False
    assert (x.detach() * 4.0).requires_grad is False


def test_gradcheck_binary_and_reductions() -> None:
    a = tensor([[1.0, -2.0], [3.0, 0.5]], requires_grad=True)
    b = tensor([[0.5, 4.0], [-1.0, 2.0]], requires_grad=True)
    assert gradcheck(lambda x, y: ((x * y) + x / (y.abs() + 1.0)).mean(), (a, b))
    assert gradcheck(lambda x: x.pow(3).sum(), (a,))
    assert gradcheck(lambda x: x.max(axis=0).sum(), (a,))


def test_gradcheck_matmul_broadcast() -> None:
    a = tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
    b = tensor([[0.5, -1.0], [2.0, 1.0]], requires_grad=True)
    assert gradcheck(lambda x, y: matmul(x, y).sum(), (a, b))
    v = tensor([1.5, -0.5], requires_grad=True)
    m = tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    assert gradcheck(lambda vec, mat: matmul(vec, mat).sum(), (v, m))


def test_gradcheck_shape_ops_and_gather() -> None:
    a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    assert gradcheck(lambda x: x.transpose(0, 1).pow(2).sum(), (a,))
    assert gradcheck(lambda x: x[:, 1:].sum(), (a,))
    assert gradcheck(lambda x: x.reshape(3, 2).sum(), (a,))
    assert gradcheck(lambda x: stack([x, x * 2.0]).sum(), (a,))
    assert gradcheck(lambda x: concatenate([x, x], axis=0).sum(), (a,))


def test_gradcheck_where_and_clip() -> None:
    a = tensor([-2.0, -0.5, 0.5, 2.0], requires_grad=True)
    cond = tensor([0.0, 1.0, 0.0, 1.0], dtype="bool")
    assert gradcheck(lambda x: where(cond, x * x, x * 3.0).sum(), (a,))
    assert gradcheck(lambda x: x.clip(-1.0, 1.0).sum(), (a,))


def test_activations_forward_and_grad() -> None:
    x = tensor([-2.0, -0.2, 0.3, 2.0], requires_grad=True)
    for fn in (
        activations.sigmoid,
        activations.relu,
        activations.leaky_relu,
        activations.elu,
        activations.gelu,
        activations.silu,
        activations.tanh,
        activations.softmax,
        activations.log_softmax,
    ):
        y = fn(x)
        assert y.shape == x.shape
        assert all(math.isfinite(v) for v in y.tolist())
    assert gradcheck(lambda t: activations.sigmoid(t).sum(), (x,))
    assert gradcheck(lambda t: activations.tanh(t).sum(), (x,))
    assert gradcheck(lambda t: activations.gelu(t).sum(), (x,))
    assert gradcheck(lambda t: activations.softmax(t).pow(2).sum(), (x,))


def test_losses_are_stable_and_differentiable() -> None:
    logits = tensor([[1000.0, 999.0], [-1000.0, -999.0]], requires_grad=True)
    target = tensor([0, 1], dtype="int64")
    loss = losses.cross_entropy(logits, target)
    assert math.isfinite(loss.item())
    assert gradcheck(lambda z: losses.cross_entropy(z, target), (logits,))
    bce_logits = losses.binary_cross_entropy_with_logits(
        tensor([1000.0, -1000.0], requires_grad=True), tensor([1.0, 0.0])
    )
    assert math.isfinite(bce_logits.item())
    for reduction in ("none", "sum", "mean"):
        value = losses.mse_loss(tensor([1.0, 2.0]), tensor([0.0, 0.0]), reduction)
        assert value.shape == ((2,) if reduction == "none" else ())


def test_empty_tensor_and_empty_slice_semantics() -> None:
    empty = tensor([])
    assert empty.dtype == "float64"
    assert empty.sum().item() == 0.0
    assert empty.prod().item() == 1.0
    for operation in (empty.mean, empty.max, empty.min, empty.argmax, empty.softmax):
        with pytest.raises(ValueError):
            operation()
    assert tensor([0.0, 1.0, 2.0])[10:20].shape == (0,)
    assert tensor([0.0, 1.0, 2.0])[10:20].tolist() == []
    assert tensor([0.0, 1.0, 2.0])[5:6].shape == (0,)
    assert matmul(zeros(0, 3), zeros(3, 2)).shape == (0, 2)


def test_reductions_are_finite_for_extreme_values() -> None:
    huge = tensor([1e308, -1e308])
    assert huge.sum().item() == 0.0
    assert all(math.isfinite(v) for v in (huge * 0.5).tolist())
    # Chia 0 theo ngữ nghĩa IEEE-754 tạo ±Inf, nhưng phải phát hiện được.
    divided = tensor([1.0, 0.0]) / tensor([0.0, 0.0])
    assert divided.has_inf() or divided.has_nan()
    assert not divided.isfinite().all()
