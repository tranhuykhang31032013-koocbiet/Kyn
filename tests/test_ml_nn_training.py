"""Kiểm thử mạng nơ-ron, lan truyền ngược và vòng huấn luyện."""

from __future__ import annotations

import math

import pytest

from kyn.ml import (
    GRU,
    LSTM,
    RNN,
    SGD,
    Activation,
    Adam,
    AdamW,
    BatchNorm1d,
    Conv1d,
    Conv2d,
    CrossEntropyLoss,
    Dense,
    Dropout,
    EarlyStopping,
    Flatten,
    MaxPool2d,
    MultiheadAttention,
    Sequential,
    TensorDataset,
    Trainer,
    accuracy,
    clip_grad_norm_,
    gradcheck,
    mse_loss,
    randn,
    seed_everything,
    tensor,
    zeros,
)


def _flat(value):
    if isinstance(value, list):
        for item in value:
            yield from _flat(item)
    else:
        yield value


def _mlp(inputs: int = 2, outputs: int = 1) -> Sequential:
    return Sequential(
        Dense(inputs, 8),
        Activation("tanh"),
        Dense(8, outputs),
    )


def test_sequential_parameter_registry_and_state_dict() -> None:
    model = _mlp(3, 2)
    params = list(model.parameters())
    assert len(params) == 4
    assert model.num_parameters() == 3 * 8 + 8 + 8 * 2 + 2
    state = model.state_dict()
    clone = _mlp(3, 2)
    clone.load_state_dict(state)
    for name, value in model.state_dict().items():
        assert value["data"] == clone.state_dict()[name]["data"]


def test_linear_forward_and_backward_shapes() -> None:
    layer = Dense(4, 3)
    x = randn(5, 4)
    y = layer(x)
    assert y.shape == (5, 3)
    y.sum().backward()
    assert layer.weight.grad.shape == (3, 4)
    assert layer.bias.grad.shape == (3,)


def test_conv_pool_flatten_forward() -> None:
    model = Sequential(
        Conv2d(1, 2, 3, padding=1),
        Activation("relu"),
        MaxPool2d(2),
        Flatten(),
        Dense(2 * 4 * 4, 3),
    )
    out = model(randn(2, 1, 8, 8))
    assert out.shape == (2, 3)


def test_conv1d_and_recurrent_layers_shapes() -> None:
    conv = Conv1d(2, 3, 3, padding=1)
    assert conv(randn(2, 2, 10)).shape == (2, 3, 10)
    for cls in (RNN, LSTM, GRU):
        layer = cls(4, 5, num_layers=1)
        out, hidden = layer(randn(3, 7, 4))
        assert out.shape == (3, 7, 5)
        assert hidden is not None


def test_attention_output_and_causality() -> None:
    attn = MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
    x = randn(2, 5, 8)
    out, weights = attn(x, x, x, is_causal=True)
    assert out.shape == (2, 5, 8)
    assert weights.shape == (2, 5, 5)
    assert all(math.isfinite(v) for v in _flat(out.tolist()))


def test_gradcheck_conv_pool_and_batchnorm() -> None:
    x = randn(2, 1, 3, 3, generator=None)
    conv = Conv2d(1, 2, 2)
    assert gradcheck(lambda t: conv(t).pow(2).sum(), (x,))
    pool = MaxPool2d(2)
    assert gradcheck(lambda t: pool(t).sum(), (randn(2, 1, 4, 4),))
    bn = BatchNorm1d(3)
    bn.train()
    assert gradcheck(lambda t: bn(t).pow(2).sum(), (randn(4, 3),))


def test_dropout_is_identity_in_eval_mode_and_scaled_in_train() -> None:
    import kyn.ml.random as random_module

    model = Dropout(0.5)
    x = tensor([1.0] * 2000, requires_grad=True)
    model.train()
    random_module.manual_seed(3)
    out = model(x)
    assert out.shape == x.shape
    assert 0.9 < out.mean().item() < 1.1
    assert any(v == 0.0 for v in out.tolist())
    model.eval()
    assert model(x).tolist() == x.tolist()
    dead = Dropout(1.0)
    dead.train()
    assert dead(x).sum().item() == 0.0


def test_optimizers_update_and_roundtrip_state() -> None:
    for optimizer_cls in (SGD, Adam, AdamW):
        model = _mlp(2, 1)
        opt = optimizer_cls(model.parameters(), lr=0.01)
        before = model.state_dict()["0.weight"]["data"]
        loss = model(tensor([[0.0, 1.0]])).sum()
        loss.backward()
        opt.step()
        opt.zero_grad()
        after = model.state_dict()["0.weight"]["data"]
        assert before != after
        state = opt.state_dict()
        clone = optimizer_cls(model.parameters(), lr=0.01)
        clone.load_state_dict(state)
        assert clone.state_dict()["state"] == state["state"]
        assert clone.param_groups[0]["lr"] == state["param_groups"][0]["lr"]


def test_step_lr_scheduler_and_state_roundtrip() -> None:
    from kyn.ml import StepLR

    model = _mlp(2, 1)
    optimizer = SGD(model.parameters(), lr=0.2)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    state = scheduler.state_dict()
    restored = StepLR(optimizer, step_size=1, gamma=0.5)
    restored.load_state_dict(state)
    assert restored.last_epoch == state["last_epoch"]


def test_gradient_clipping_limits_norm() -> None:
    model = _mlp(2, 1)
    loss = (model(tensor([[10.0, 10.0]])) * 1000.0).sum()
    loss.backward()
    total = clip_grad_norm_(model.parameters(), 0.5)
    assert total > 0.5
    norm = math.sqrt(sum((p.grad * p.grad).sum().item() for p in model.parameters()))
    assert norm <= 0.5 + 1e-9


def test_xor_training_converges_and_is_deterministic() -> None:
    seed_everything(7)
    x = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = tensor([[0.0], [1.0], [1.0], [0.0]])

    def run() -> tuple[float, list[float]]:
        seed_everything(7)
        model = _mlp(2, 1)
        opt = Adam(model.parameters(), lr=0.05)
        trainer = Trainer(model, opt, mse_loss, verbose=False)
        history = trainer.fit(TensorDataset(x, y), epochs=150, batch_size=4)
        return history["loss"][-1], model(x).tolist()

    first_loss, first_predictions = run()
    second_loss, second_predictions = run()
    assert first_loss < 0.02
    assert first_predictions == second_predictions
    assert first_predictions[0][0] < 0.3
    assert first_predictions[1][0] > 0.7


def test_trainer_validation_split_and_early_stopping() -> None:
    seed_everything(11)
    x = randn(40, 2)
    y = (x.sum(axis=1, keepdims=True) > 0).to("float64")
    model = _mlp(2, 1)
    opt = Adam(model.parameters(), lr=0.01)
    trainer = Trainer(model, opt, mse_loss, verbose=False, seed=11)
    early = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    history = trainer.fit(
        TensorDataset(x, y),
        epochs=20,
        batch_size=8,
        validation_split=0.25,
        callbacks=[early],
    )
    assert "val_loss" in history.columns
    assert len(history["loss"]) <= 20
    assert trainer.evaluate(TensorDataset(x, y))["loss"] >= 0.0


def test_multiclass_training_and_accuracy() -> None:
    seed_everything(3)
    x = tensor(
        [[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]] * 5,
    )
    y = tensor([0, 1, 2, 3] * 5, dtype="int64")
    model = Sequential(Dense(2, 16), Activation("relu"), Dense(16, 4))
    opt = Adam(model.parameters(), lr=0.03)
    trainer = Trainer(
        model,
        opt,
        CrossEntropyLoss(),
        metrics={"accuracy": accuracy},
        verbose=False,
        seed=3,
    )
    trainer.fit(TensorDataset(x, y), epochs=120, batch_size=4)
    metrics = trainer.evaluate(TensorDataset(x, y))
    assert metrics["accuracy"] >= 0.95
    assert metrics["loss"] < 0.2


def test_ragged_last_batch_and_empty_dataset() -> None:
    x = randn(5, 2)
    y = zeros(5, 1)
    model = _mlp(2, 1)
    trainer = Trainer(model, Adam(model.parameters()), mse_loss, verbose=False)
    history = trainer.fit(TensorDataset(x, y), epochs=2, batch_size=2)
    assert len(history["loss"]) == 2
    with pytest.raises(ValueError):
        trainer.fit(TensorDataset(zeros(0, 2), zeros(0, 1)), epochs=1)


def test_gradient_accumulation_matches_larger_batch() -> None:
    seed_everything(5)
    x = randn(4, 2)
    y = randn(4, 1)

    def train(accum: int, batch_size: int) -> float:
        seed_everything(5)
        model = _mlp(2, 1)
        trainer = Trainer(
            model,
            SGD(model.parameters(), lr=0.01),
            mse_loss,
            verbose=False,
            gradient_accumulation=accum,
        )
        trainer.fit(
            TensorDataset(x, y), epochs=1, batch_size=batch_size, shuffle=False
        )
        return trainer.evaluate(TensorDataset(x, y))["loss"]

    assert abs(train(1, 4) - train(4, 1)) < 1e-9


def test_non_finite_inputs_are_detected() -> None:
    x = tensor([[math.nan, 1.0]])
    assert x.has_nan()
    assert not x.isfinite().all()
    out = _mlp(2, 1)(x)
    assert out.has_nan()
